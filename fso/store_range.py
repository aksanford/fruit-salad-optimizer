"""Store-level "normal range": how far a single store's price normally sits from the regional fair price.

The model's p10-p90 band answers "how sure are we about the *average* price in this region?". That band is
narrow (BLS averages thousands of price quotes), so on its own it calls a price 6% above average
"overpriced" even though stores routinely differ from each other by more than that. A shopper needs a
second ingredient: how much prices differ *between stores* in the same region and week.

Where the numbers come from (see docs/methodology.md for the long version):

1. Store spread, from USDA AMS advertised prices. For every region and week, AMS reports the lowest and the
   highest price any retailer advertised, and the average. Only rows with at least two different prices
   carry information about differences between stores, so rows with one price are skipped. For each row:
       down = log(average / lowest),   up = log(highest / average)
   The spread for a commodity is the median `down` and the median `up` over all its region-weeks
   (each region-week counts once). Median, so one odd week can't move it.

2. Uncertainty about the fair price itself: the model's calibrated p10 and p50 and p90.

3. The two add up as independent sources of variation (squares add):
       store_low  = p50 * exp(-sqrt(down^2 + log(p50/p10)^2))
       store_high = p50 * exp(+sqrt(up^2   + log(p90/p50)^2))

4. Check and calibrate against real shelf prices. When at least MIN_SHELF_FOR_CALIBRATION shelf prices
   exist (from `fso import-csv`), one factor k scales the store spread so that 80% of those prices land
   inside the range, and the coverage is reported. Until then k = 1 and the range is labelled "not yet
   verified against shelf prices".
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fso.features import advertised_rows

MIN_SHELF_FOR_CALIBRATION = 30
TARGET_COVERAGE = 0.8


@dataclass
class StoreSpread:
    by_commodity: dict = field(default_factory=dict)   # commodity_id -> (down, up), log units
    pooled: tuple = (0.0, 0.0)                           # used for commodities with no usable AMS ranges
    n_rows: dict = field(default_factory=dict)          # commodity_id -> region-weeks used
    scale: float = 1.0                                   # k, from shelf-price calibration
    calibration: dict = field(default_factory=dict)

    def get(self, commodity_id: int) -> tuple[float, float]:
        down, up = self.by_commodity.get(int(commodity_id), self.pooled)
        return down * self.scale, up * self.scale


def ad_spreads(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per AMS region-week with a real low-high range: commodity_id, obs_date, down, up."""
    a = advertised_rows(prices)
    if a.empty or "price_low" not in a:
        return pd.DataFrame(columns=["commodity_id", "obs_date", "down", "up"])
    a = a[a.region_code.str.startswith("AMS_") & a.price_low.notna() & a.price_high.notna()]
    a = a[(a.price_low < a.price_high) & (a.price_low <= a.price) & (a.price <= a.price_high) & (a.price_low > 0)]
    return a.assign(down=np.log(a.price / a.price_low), up=np.log(a.price_high / a.price))[
        ["commodity_id", "region_code", "obs_date", "down", "up"]]


def estimate(spreads: pd.DataFrame) -> StoreSpread:
    if spreads.empty:
        return StoreSpread()
    med = spreads.groupby("commodity_id")[["down", "up"]].median()
    return StoreSpread(
        by_commodity={int(c): (float(r.down), float(r.up)) for c, r in med.iterrows()},
        pooled=(float(spreads.down.median()), float(spreads.up.median())),
        n_rows={int(c): int(n) for c, n in spreads.groupby("commodity_id").size().items()},
    )


def holdout_check(spreads: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Estimate the spread on weeks before `cutoff`, then look at later weeks.

    If the spread is a stable property of the market, about half of the later weeks should have their cheapest
    ad below the estimated lower edge (it is a median), and likewise for the dearest ad. Far from 50% means
    the spread has drifted and needs a shorter estimation window.
    """
    train, test = spreads[spreads.obs_date <= cutoff], spreads[spreads.obs_date > cutoff]
    if train.empty or test.empty:
        return {"note": "not enough AMS range history for a holdout check"}
    est = estimate(train)
    d = np.array([est.get(c)[0] for c in test.commodity_id])
    u = np.array([est.get(c)[1] for c in test.commodity_id])
    return {"holdout_region_weeks": int(len(test)),
            "share_lowest_ad_below_edge": round(float(np.mean(test.down.to_numpy() > d)), 3),
            "share_highest_ad_above_edge": round(float(np.mean(test.up.to_numpy() > u)), 3),
            "median_down_train": round(float(train.down.median()), 4),
            "median_down_holdout": round(float(test.down.median()), 4),
            "median_up_train": round(float(train.up.median()), 4),
            "median_up_holdout": round(float(test.up.median()), 4)}


def band(p10, p50, p90, down: float, up: float) -> tuple:
    """Combine fair-price uncertainty and store spread (works on scalars or numpy arrays)."""
    m_down, m_up = np.log(p50 / p10), np.log(p90 / p50)
    return p50 * np.exp(-np.sqrt(down ** 2 + m_down ** 2)), p50 * np.exp(np.sqrt(up ** 2 + m_up ** 2))


def calibrate(shelf: pd.DataFrame, spread: StoreSpread) -> StoreSpread:
    """shelf: commodity_id, price, p10, p50, p90 (the model's prediction for that place and date).

    Finds the smallest k >= 0 such that TARGET_COVERAGE of shelf prices fall inside the range when the store
    spread is multiplied by k. k is allowed to go below 1 too: if stores agree more than the ads suggest,
    the range should shrink.
    """
    if len(shelf) < MIN_SHELF_FOR_CALIBRATION:
        spread.calibration = {"shelf_prices": int(len(shelf)), "verified": False,
                              "note": f"needs {MIN_SHELF_FOR_CALIBRATION}+ shelf prices (fso import-csv) to verify"}
        return spread

    def coverage(k: float) -> float:
        lo, hi = zip(*[band(r.p10, r.p50, r.p90, *(k * np.array(spread.by_commodity.get(int(r.commodity_id),
                                                                                    spread.pooled))))
                       for r in shelf.itertuples()])
        return float(np.mean((shelf.price.to_numpy() >= np.array(lo)) & (shelf.price.to_numpy() <= np.array(hi))))

    before = coverage(1.0)
    grid = np.round(np.arange(0.25, 4.01, 0.05), 2)
    k = next((float(g) for g in grid if coverage(g) >= TARGET_COVERAGE), float(grid[-1]))
    spread.scale = k
    spread.calibration = {"shelf_prices": int(len(shelf)), "verified": True, "coverage_before": round(before, 3),
                          "scale": k, "coverage_after": round(coverage(k), 3)}
    return spread
