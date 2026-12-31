"""Store-level "normal range": how far a single store's price normally sits from the regional fair price.

The model's p10-p90 band answers "how sure are we about the *average* price in this region?". That band is
narrow (BLS averages thousands of price quotes), so on its own it calls a price 6% above average
"overpriced" even though stores routinely differ from each other by more than that. A shopper needs a
second ingredient: how much prices differ *between stores* in the same region and week.

Where the numbers come from (docs/methodology.md has the long version):

1. USDA AMS reports, for each region and week, the lowest and highest advertised price and how many stores
   advertised. The gap between cheapest and dearest is not itself an 80% range: the more stores advertise,
   the further apart the two extremes get, just by chance. So we model it. If one store's log price varies
   with standard deviation sigma, the expected gap between the cheapest and dearest of m independent
   prices is sigma * d2(m), where d2 is a textbook constant (the expected range of m standard normal draws).
   Stores of one chain share an ad, so m = stores / c, where c is "stores per independent price".
   For each commodity we pick the c and sigma that best explain the observed gaps across all region-weeks
   (with few and with many stores). sigma is then the store-to-store spread.

2. An 80% range for one store is +-1.2816 sigma (the 10th to 90th percentile of a normal distribution). Sales
   pull prices down more than they push them up, so the width is split below/above the average in the same
   proportion as the typical gap to the cheapest vs. the dearest ad.

3. Which years to learn from is chosen by a holdout test, not by hand: each candidate window (1, 2, 3 years,
   all) is fitted on data before the last year and scored on how well it predicts the gaps seen in the last year.

4. Items with few informative weeks borrow strength from the other items. A week where only one chain advertised
   (lowest = highest) says little about how far stores spread: for romaine lettuce that is 4 weeks in 5. So
   each item's sigma is pulled toward the all-items sigma, in proportion to how little it has to go on:
   sigma = (k * sigma_item + K * sigma_all) / (k + K), with k the item's weeks that show two or more prices.
   K (how many such weeks count as much as the other items' evidence) is chosen by the same holdout test as
   the window, from SHRINK_K. The smallest choice is 100, not 0: the holdout scores items with plenty of data, for
   which pooling hardly matters, so its pick moves on noise (400 on 2026-12-19, 0 on 2026-12-27) and a pick of 0
   leaves romaine with next to no spread.

5. This spread is combined with the model's fair-price uncertainty (squares add, see `band`), and checked and
   rescaled against real shelf prices once there are MIN_SHELF_FOR_CALIBRATION of them (`calibrate`).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from fso.features import advertised_rows

MIN_SHELF_FOR_CALIBRATION = 30
# Shelf-price sources that come from a single chain. A chain prices most stores alike (Kroger's 4 lb bag of navel
# oranges was $5.00 in 38 of 44 stores sampled), so its prices say where that chain sits in the range, not how
# widely all stores spread. They are reported by `chain_check` and never rescale the range.
SINGLE_CHAIN_SOURCES = ("kroger",)
TARGET_COVERAGE = 0.8
Z80 = 1.2816                                   # 90th percentile of the standard normal
WINDOWS_YEARS = (1, 2, 3, None)                # None = all history
SHRINK_K = (100, 200, 400, 1000)               # informative weeks worth as much as the all-items spread; never 0
MIN_ROWS = 50                                  # region-weeks needed to fit a commodity on its own
C_GRID = np.unique(np.round(np.exp(np.linspace(0, np.log(100), 25)), 1))  # stores per independent price, 1..100
_X = np.linspace(-8, 8, 1601)
_P = ndtr(_X)[None, :]


def d2(m) -> np.ndarray:
    """Expected range (max - min) of m independent standard normal draws; m may be fractional, m <= 1 -> 0."""
    m = np.maximum(np.atleast_1d(np.asarray(m, float)), 1.0)
    return np.trapezoid(1 - _P ** m[:, None] - (1 - _P) ** m[:, None], _X, axis=1)


@dataclass
class StoreSpread:
    by_commodity: dict = field(default_factory=dict)   # commodity_id -> (down, up) 80% half-widths, log units
    pooled: tuple = (0.0, 0.0)                           # for commodities with too few AMS rows
    fit: dict = field(default_factory=dict)             # commodity_id -> {sigma, c, rows}
    window_years: int | None = None
    shrink_k: int = 0                                    # pooling strength chosen by the holdout (see SHRINK_K)
    scale: float = 1.0                                   # k, from shelf-price calibration
    calibration: dict = field(default_factory=dict)
    chain_check: dict = field(default_factory=dict)       # Kroger prices against the range (no rescaling)

    def get(self, commodity_id: int) -> tuple[float, float]:
        down, up = self.by_commodity.get(int(commodity_id), self.pooled)
        return down * self.scale, up * self.scale


def ad_spreads(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per AMS region-week with a low, high and store count: commodity_id, obs_date, gap, n, down, up."""
    cols = ["commodity_id", "region_code", "obs_date", "gap", "n", "down", "up"]
    a = advertised_rows(prices)
    if a.empty or "price_low" not in a or "sample_n" not in a:
        return pd.DataFrame(columns=cols)
    a = a[a.region_code.str.startswith("AMS_") & a.price_low.notna() & a.price_high.notna() & a.sample_n.notna()]
    a = a[(a.price_low > 0) & (a.price_low <= a.price) & (a.price <= a.price_high)]
    return a.assign(gap=np.log(a.price_high / a.price_low), n=a.sample_n.astype(float),
                    down=np.log(a.price / a.price_low), up=np.log(a.price_high / a.price))[cols]


def fit_sigma(gap: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """(sigma, c) that best explain observed gaps: gap ~ sigma * d2(n / c). Least absolute error, so a few
    odd weeks don't dominate; for each c, sigma is the median of gap / d2."""
    best = None
    for c in C_GRID:
        dd = d2(n / c)
        ok = dd > 0
        if not ok.any():
            continue
        sigma = float(np.median(gap[ok] / dd[ok]))
        err = float(np.abs(gap - sigma * dd).sum())
        if best is None or err < best[0]:
            best = (err, sigma, float(c))
    return (best[1], best[2]) if best else (0.0, 1.0)


def _window(s: pd.DataFrame, end: pd.Timestamp, years: int | None) -> pd.DataFrame:
    s = s[s.obs_date <= end]
    return s if years is None else s[s.obs_date > end - pd.DateOffset(years=years)]


def _share_down(g: pd.DataFrame) -> float:
    md, mu = g.down.median(), g.up.median()
    return md / (md + mu) if md + mu > 0 else 0.5


def _fits(spreads: pd.DataFrame, years: int | None, end: pd.Timestamp | None) -> dict | None:
    """The slow part of `estimate`, which does not depend on the pooling strength: the all-items fit and each
    item's own fit, for one window."""
    if spreads.empty:
        return None
    end = end if end is not None else spreads.obs_date.max()
    s = _window(spreads, end, years)
    if len(s) < MIN_ROWS:
        return None
    items = {}
    for cid, g in s.groupby("commodity_id"):
        if len(g) >= MIN_ROWS:
            sigma, c = fit_sigma(g.gap.to_numpy(), g.n.to_numpy())
            items[int(cid)] = {"sigma": sigma, "c": c, "share": _share_down(g), "rows": int(len(g)),
                               "informative": int((g.gap > 0).sum())}   # weeks with at least two different prices
    return {"sigma": fit_sigma(s.gap.to_numpy(), s.n.to_numpy())[0], "share": _share_down(s), "items": items}


def _assemble(fits: dict | None, years: int | None, shrink_k: int) -> StoreSpread:
    out = StoreSpread(window_years=years, shrink_k=shrink_k)
    if fits is None:
        return out

    def halves(sigma: float, share: float) -> tuple[float, float]:
        width = 2 * Z80 * sigma
        return float(width * share), float(width * (1 - share))

    out.pooled = halves(fits["sigma"], fits["share"])
    for cid, f in fits["items"].items():
        k = f["informative"]
        w = k / (k + shrink_k) if k + shrink_k > 0 else 1.0
        sigma = w * f["sigma"] + (1 - w) * fits["sigma"]
        out.by_commodity[cid] = halves(sigma, w * f["share"] + (1 - w) * fits["share"])
        out.fit[cid] = {"sigma": round(sigma, 4), "sigma_own": round(f["sigma"], 4), "stores_per_price": f["c"],
                        "rows": f["rows"], "informative_rows": k, "own_weight": round(w, 3)}
    return out


def estimate(spreads: pd.DataFrame, years: int | None = None, end: pd.Timestamp | None = None,
             shrink_k: int = 0) -> StoreSpread:
    return _assemble(_fits(spreads, years, end), years, shrink_k)


def _score(est: StoreSpread, test: pd.DataFrame) -> dict:
    """How well a fitted spread predicts the gaps in `test`: median observed/predicted gap (1.0 is right)."""
    sig = np.array([est.fit.get(int(c), {}).get("sigma", np.nan) for c in test.commodity_id])
    cc = np.array([est.fit.get(int(c), {}).get("stores_per_price", np.nan) for c in test.commodity_id])
    ok = ~np.isnan(sig)
    pred = sig[ok] * d2(test.n.to_numpy()[ok] / cc[ok])
    obs = test.gap.to_numpy()[ok]
    good = pred > 0
    if not good.any():
        return {"rows": 0, "median_obs_over_pred": None, "error": np.inf}
    ratio = obs[good] / pred[good]
    return {"rows": int(good.sum()), "median_obs_over_pred": round(float(np.median(ratio)), 3),
            "share_obs_above_pred": round(float(np.mean(obs[good] > pred[good])), 3),
            "error": float(np.mean(np.abs(obs[good] - pred[good])))}


def choose_window(spreads: pd.DataFrame) -> tuple[int | None, int, dict]:
    """Fit each candidate window and pooling strength on data before the last year of AMS data, score it on the
    last year, keep the best. Returns (window_years, shrink_k, report). If the market's spread were stable,
    every window would score about the same."""
    if spreads.empty:
        return None, SHRINK_K[0], {"note": "no AMS ranges yet"}
    cutoff = spreads.obs_date.max() - pd.DateOffset(years=1)
    test = spreads[spreads.obs_date > cutoff]
    if spreads.obs_date.min() > cutoff - pd.DateOffset(years=1) or test.empty:
        return None, SHRINK_K[0], {"note": "need 2+ years of AMS ranges for a holdout check"}
    scores = {}
    for y in WINDOWS_YEARS:
        fits = _fits(spreads, y, cutoff)                 # fitted once, reused for every pooling strength
        for k in SHRINK_K:
            sc = _score(_assemble(fits, y, k), test)
            scores[("all" if y is None else f"{y}y", k)] = sc
    (best_w, best_k) = min(scores, key=lambda key: scores[key]["error"])
    plain = lambda v: {kk: vv for kk, vv in v.items() if kk != "error"}
    report = {"holdout_from": str(cutoff.date()), "chosen_window": best_w, "chosen_shrink_k": best_k,
              **{w: plain(scores[(w, k)]) for w, k in scores if k == best_k},
              "by_shrink_k": {f"{w} K={k}": round(v["error"], 4) for (w, k), v in scores.items()}}
    return (None if best_w == "all" else int(best_w[:-1])), best_k, report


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


def chain_check(shelf: pd.DataFrame, spread: StoreSpread, names: dict | None = None) -> dict:
    """How one chain's shelf prices sit in the normal range: the share inside it, below and above it, and each
    price's percentile among stores. Overall and per item and pack. shelf: commodity_id, variant ('store|pack'),
    obs_date, price, p10, p50, p90."""
    if shelf.empty:
        return {"shelf_prices": 0, "note": "no Kroger prices yet (fso ingest --source kroger)"}
    names = names or {}
    lo, hi = band(shelf.p10.to_numpy(), shelf.p50.to_numpy(), shelf.p90.to_numpy(),
                  *np.array([spread.get(c) for c in shelf.commodity_id]).T)
    price = shelf.price.to_numpy()
    s_down = np.maximum(np.log(shelf.p50.to_numpy() / lo), 1e-9) / Z80
    s_up = np.maximum(np.log(hi / shelf.p50.to_numpy()), 1e-9) / Z80
    z = np.log(price / shelf.p50.to_numpy())
    pct = ndtr(np.where(z < 0, z / s_down, z / s_up)) * 100
    d = shelf.assign(inside=(price >= lo) & (price <= hi), below=price < lo, above=price > hi, pct=pct,
                     item=[names.get(c, c) for c in shelf.commodity_id], pack=shelf.variant.str.split("|").str[-1])

    def summary(g: pd.DataFrame) -> dict:
        return {"prices": int(len(g)), "inside": round(float(g.inside.mean()), 3),
                "below": round(float(g.below.mean()), 3), "above": round(float(g.above.mean()), 3),
                "median_percentile": round(float(g.pct.median()))}

    return {**summary(d), "stores": int(d.variant.str.split("|").str[0].nunique()), "days": int(d.obs_date.nunique()),
            "by_item": {f"{i} ({p})": summary(g) for (i, p), g in d.groupby(["item", "pack"])}}
