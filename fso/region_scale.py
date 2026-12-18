"""Regional fair prices for items whose regional BLS series has ended, scaled from the national price with USDA ads.

BLS still publishes a national average price for all nine items, but for several (navel oranges, grapefruit,
strawberries, iceberg, romaine, and field tomatoes in the West) it stopped the regional series. Without this step
those regions get the national price as is.

USDA's weekly ad report is still regional for every item. So for a region R:

    regional fair price = national fair price x exp(k * median over the last W weeks of log(ad_R / ad_US))

ad_US is the mean of all regions' ads that week (features._rollup). Ads are sale prices, so their regional gap
need not equal the shelf-price gap. That is what k (shrinkage toward the national price) and the test are for.

**The test.** Items that still have regional BLS prices (bananas, lemons, potatoes, tomatoes in most regions, and
every item before BLS stopped its regional series) show the real regional gap, log(BLS_R / BLS_US), every month.
For each window W and shrinkage k we predict that gap from the ads of the weeks before the month, and score the mean
absolute error. The baseline is k = 0: use the national price, which is what the app did before. The best (W, k)
is kept only if it beats the baseline; otherwise scaling stays off. Its error is also added to the scaled
regions' bands, since a scaled price is less certain than a measured one.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fso import catalog
from fso import features as F

log = logging.getLogger("fso.region_scale")
WINDOWS_WEEKS = (4, 8, 13, 26, 52, 104)
SHRINKS = (0.1, 0.15, 0.25, 0.5, 0.75, 1.0)
CENSUS_REGIONS = [r for r in catalog.PREDICTION_REGIONS if r != "US"]
MIN_TEST_MONTHS = 24


@dataclass
class RegionScale:
    enabled: bool = False
    window_weeks: int = 13
    shrink: float = 1.0
    error: float | None = None             # mean |log error| of the scaled regional price, on the test
    baseline_error: float | None = None    # same, using the national price as is
    sigma: float = 0.0                     # sd of the scaled price's log error, added to the band
    report: dict = field(default_factory=dict)


def ad_gaps(prices: pd.DataFrame) -> pd.DataFrame:
    """Weekly log(ad price in a census region / national ad price) per item."""
    adv = F._rollup(prices, "retail_advertised")
    if adv.empty:
        return pd.DataFrame(columns=["commodity_id", "region_code", "obs_date", "gap"])
    nat = adv[adv.region_code == "US"][["commodity_id", "obs_date", "price"]].rename(columns={"price": "us"})
    reg = adv[adv.region_code.isin(CENSUS_REGIONS)].merge(nat, on=["commodity_id", "obs_date"])
    reg["gap"] = np.log(reg.price / reg.us)
    return reg[["commodity_id", "region_code", "obs_date", "gap"]].sort_values("obs_date")


def factors(gaps: pd.DataFrame, at: pd.DataFrame, window_weeks: int) -> pd.Series:
    """Median ad gap over the `window_weeks` weeks before each row of `at` (commodity_id, region_code, date)."""
    if gaps.empty or at.empty:
        return pd.Series(np.nan, index=at.index)
    roll = (gaps.set_index("obs_date").groupby(["commodity_id", "region_code"]).gap
            .rolling(f"{7 * window_weeks}D").median().rename("f").reset_index())
    left = at.reset_index().rename(columns={"index": "_i"}).assign(date=lambda d: d.date.astype("datetime64[ns]"))
    out = pd.merge_asof(left.sort_values("date"), roll.assign(obs_date=roll.obs_date.astype("datetime64[ns]"))
                        .sort_values("obs_date"), left_on="date", right_on="obs_date",
                        by=["commodity_id", "region_code"], direction="backward", allow_exact_matches=False,
                        tolerance=pd.Timedelta(days=21))
    return out.set_index("_i").f.reindex(at.index)


def fit(prices: pd.DataFrame) -> RegionScale:
    """Choose the window and shrinkage on every month that has both a regional and a national BLS price."""
    retail = F.retail_series(prices)
    nat = retail[retail.region_code == "US"][["commodity_id", "obs_date", "price"]].rename(columns={"price": "us"})
    reg = retail[retail.region_code.isin(CENSUS_REGIONS)].merge(nat, on=["commodity_id", "obs_date"])
    reg["actual"] = np.log(reg.price / reg.us)
    gaps = ad_gaps(prices)
    at = reg.rename(columns={"obs_date": "date"})[["commodity_id", "region_code", "date"]]
    f = pd.DataFrame({w: factors(gaps, at, w) for w in WINDOWS_WEEKS})
    ok = f.notna().all(axis=1)
    test = reg[ok]
    if test.obs_date.dt.to_period("M").nunique() < MIN_TEST_MONTHS:
        return RegionScale(report={"skipped": f"only {test.obs_date.dt.to_period('M').nunique()} test months"})
    actual = test.actual.to_numpy()
    baseline = float(np.mean(np.abs(actual)))
    grid = {(w, k): float(np.mean(np.abs(actual - k * f.loc[ok, w].to_numpy()))) for w in WINDOWS_WEEKS for k in SHRINKS}
    (w, k), err = min(grid.items(), key=lambda kv: kv[1])
    resid = actual - k * f.loc[ok, w].to_numpy()
    rs = RegionScale(enabled=err < baseline, window_weeks=w, shrink=k, error=round(err, 4),
                     baseline_error=round(baseline, 4), sigma=round(float(np.std(resid)), 4))
    rs.report = {"enabled": rs.enabled, "window_weeks": w, "shrink": k, "mean_abs_error": rs.error,
                 "national_as_is_error": rs.baseline_error, "test_rows": int(ok.sum()),
                 "test_months": int(test.obs_date.dt.to_period("M").nunique()),
                 "grid": {f"{w}w k={k}": round(v, 4) for (w, k), v in grid.items()}}
    log.info("region scaling: %s", {k: v for k, v in rs.report.items() if k != "grid"})
    return rs


def scale_rows(national: pd.DataFrame, have: set[tuple[int, str]], prices: pd.DataFrame,
               rs: RegionScale) -> pd.DataFrame:
    """Regional rows for every (item, census region) not in `have`, from that item's national row.

    national: one row per commodity_id with target_date, anchor_date, p10, p50, p90, store_low, store_high, usual,
    usual_sigma, usual_years. Returns the same columns plus region_code and region_factor; prices are scaled, and
    the band and store range widened by rs.sigma (added in quadrature, as for the store range)."""
    if not rs.enabled or national.empty:
        return pd.DataFrame()
    want = [(r, reg) for _, r in national.iterrows() for reg in CENSUS_REGIONS if (int(r.commodity_id), reg) not in have]
    if not want:
        return pd.DataFrame()
    out = pd.DataFrame([{**r.to_dict(), "region_code": reg} for r, reg in want])
    at = out.rename(columns={"target_date": "date"})[["commodity_id", "region_code", "date"]]
    out["region_factor"] = np.exp(rs.shrink * factors(ad_gaps(prices), at, rs.window_weeks))
    out = out[out.region_factor.notna()].copy()
    z = 1.2816 * rs.sigma
    for lo, hi in (("p10", "p90"), ("store_low", "store_high")):
        d_lo = np.log(out.p50 / out[lo])
        d_hi = np.log(out[hi] / out.p50)
        out[lo] = out.p50 * np.exp(-np.hypot(d_lo, z))
        out[hi] = out.p50 * np.exp(np.hypot(d_hi, z))
    for c in ("p10", "p50", "p90", "store_low", "store_high", "usual"):
        out[c] = out[c] * out.region_factor
    return out
