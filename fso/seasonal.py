"""Vs. usual": is this item cheap or pricey right now compared with what it normally costs at this time of year?

The store percentile (`fso.model.rate_price`) answers "is this store overcharging me?". This module answers the
other question a shopper has: "is this item expensive everywhere right now?". Strawberries in January cost more
than strawberries in May at every store, and that is normal. What matters is whether this January is dearer than
a typical January.

How the numbers are made (docs/methodology.md, section 5, has the long version):

1. **Take out general inflation.** Each past BLS price is divided by the food-at-home CPI of its month and
   region, giving a "real" price in today's money. Without this, every item would look pricier than usual simply
   because groceries cost more each year.
2. **Usual level.** For the target's calendar month, the median real price of the last K years that have a
   price for that month (BLS skips months when too few stores stock an item). The median, so one freak year (a
   freeze, a strike) does not move "usual".
3. **Year-to-year spread.** Replaying history: for every past BLS price, how far it landed from the usual level
   computed from the K years before it. 80% of those surprises fall within +-1.2816 x spread (so the 10th-90th
   percentile band is right by construction, not by assuming a bell curve). Per item and region when there are
   12+ surprises, else per item, else pooled across items.
4. **K is chosen by a holdout test.** For each candidate window, predict each BLS price of the last year from the
   K years before it, and keep the window with the smallest error. Short windows track drift; long ones average
   out noise. The data decides which matters more.
5. **Percentile.** `usual_percentile` = share of years at this time of year that were cheaper than today's fair
   price, treating log prices as a bell curve with the spread from step 3. Tiers use the same landmarks as the
   store verdict (10th, 25th, 75th, 90th percentiles).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

WINDOWS_YEARS = (3, 5, 7, None)     # None = all history
MIN_YEARS = 3                       # same-month observations needed for a usual level
MIN_DEVIATIONS = 12                 # surprises needed for an item/region's own spread (else pooled)
Z80 = 1.2816                        # 90th percentile of the standard normal
HOLDOUT_DAYS = 365

# Same percentile landmarks as the store verdict: 10/90 = edges of the normal range, 25/75 = quartiles.
USUAL_TIERS = ((10, "unusually cheap"), (25, "cheaper than usual"), (75, "usual"),
               (90, "pricier than usual"), (100, "unusually pricey"))


@dataclass
class Seasonal:
    window_years: int | None = 5
    pooled_sigma: float = 0.12
    report: dict = field(default_factory=dict)


def real_prices(retail: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """retail: commodity_id, region_code, obs_date, price (monthly BLS). Adds cpi and log_real = log(price / cpi).
    Rows whose month has no food-at-home CPI are dropped."""
    cpi = cov[cov.series_code == "CPI_FOOD_HOME"][["region_code", "obs_date", "value"]]
    cpi = cpi.assign(month=cpi.obs_date.dt.to_period("M")).rename(columns={"value": "cpi"})[["region_code", "month", "cpi"]]
    r = retail.assign(month=retail.obs_date.dt.to_period("M")).merge(cpi, on=["region_code", "month"])
    return r.assign(log_real=np.log(r.price / r.cpi), cal_month=r.obs_date.dt.month)


def _history(real: pd.DataFrame, commodity_id, region: str, month: int, before: pd.Timestamp,
             years: int | None) -> np.ndarray:
    h = real[(real.commodity_id == commodity_id) & (real.region_code == region) & (real.cal_month == month)
             & (real.obs_date < before)]
    v = h.sort_values("obs_date").log_real.to_numpy()
    return v if years is None else v[-years:]   # the last `years` observations of this calendar month


def forecast_errors(real: pd.DataFrame, years: int | None) -> pd.DataFrame:
    """For every BLS price with enough history before it: its log real price minus the usual level computed from
    the `years` same-month observations before it. These are the "surprises" a shopper would have seen: how far a
    year actually landed from what was usual at the time. Returns commodity_id, region_code, obs_date, dev."""
    out = []
    for (cid, reg, _), g in real.sort_values("obs_date").groupby(["commodity_id", "region_code", "cal_month"]):
        dates, v = g.obs_date.to_numpy(), g.log_real.to_numpy()  # one row per year, oldest first
        for i in range(len(v)):
            prior = v[:i] if years is None else v[max(i - years, 0):i]
            if len(prior) >= MIN_YEARS:
                out.append((cid, reg, dates[i], v[i] - np.median(prior)))
    return pd.DataFrame(out, columns=["commodity_id", "region_code", "obs_date", "dev"])


def spread80(x: np.ndarray) -> float:
    """Spread such that +-1.2816 x spread holds 80% of surprises: the 80th percentile of |surprise| / 1.2816. For a
    bell curve this equals the standard deviation; on real prices, with their occasional big shocks, it makes the
    10th-90th percentile band hold 80% by construction instead of by assumption."""
    return float(np.quantile(np.abs(x), 0.8) / Z80) if len(x) else float("nan")


def choose_window(real: pd.DataFrame) -> Seasonal:
    """Score each candidate window on the last year of BLS prices. Every window is scored on the same rows (those
    with enough history for all of them), by mean absolute error in log terms (about a percentage)."""
    if real.empty:
        return Seasonal(report={"note": "no BLS prices with CPI yet"})
    cutoff = real.obs_date.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    key = ["commodity_id", "region_code", "obs_date"]
    errs = {y: forecast_errors(real, y) for y in WINDOWS_YEARS}
    test = None
    label = lambda y: "all" if y is None else f"{y}y"
    for y, e in errs.items():
        e = e[e.obs_date > cutoff].rename(columns={"dev": label(y)})
        test = e if test is None else test.merge(e, on=key)
    if test is None or test.empty:
        return Seasonal(report={"note": f"need {MIN_YEARS}+ years of BLS history for a holdout check"})
    scores = {label(y): float(test[label(y)].abs().mean()) for y in WINDOWS_YEARS}
    best = min(scores, key=scores.get)
    years = None if best == "all" else int(best[:-1])
    pooled = spread80(errs[years].dev.to_numpy())
    report = {"holdout_from": str(cutoff.date()), "holdout_rows": int(len(test)), "chosen_window": best,
              "mean_abs_error_by_window": {k: round(v, 4) for k, v in scores.items()},
              "pooled_sigma": round(pooled, 4), **_check_spread(errs[years], cutoff)}
    return Seasonal(window_years=years, pooled_sigma=pooled if np.isfinite(pooled) else 0.12, report=report)


def spreads(errors: pd.DataFrame, default: float = float("nan")):
    """Spread of the surprises for each item/region, falling back to the item across regions, then to all items,
    when there are fewer than MIN_DEVIATIONS surprises. Returns a lookup (commodity_id, region) -> spread."""
    pooled = spread80(errors.dev.to_numpy()) if len(errors) else default
    item = {c: spread80(g.dev.to_numpy()) for c, g in errors.groupby("commodity_id") if len(g) >= MIN_DEVIATIONS}
    own = {k: spread80(g.dev.to_numpy()) for k, g in errors.groupby(["commodity_id", "region_code"])
           if len(g) >= MIN_DEVIATIONS}
    return lambda c, r: own.get((c, r), item.get(c, pooled))


def _check_spread(errors: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Honest check of the percentile: spreads measured only on years before the holdout, then the share of
    holdout prices that land between the 10th and 90th percentile (should be about 80%)."""
    train, test = errors[errors.obs_date <= cutoff], errors[errors.obs_date > cutoff]
    if test.empty or train.empty:
        return {}
    spread = spreads(train)
    sd = np.array([spread(c, r) for c, r in zip(test.commodity_id, test.region_code)])
    return {"coverage_10_90_unseen": round(float(np.mean(np.abs(test.dev.to_numpy()) <= Z80 * sd)), 3)}


def usual_levels(real: pd.DataFrame, rows: pd.DataFrame, seasonal: Seasonal,
                 cpi_by_month: pd.DataFrame | None = None) -> pd.DataFrame:
    """rows: commodity_id, region_code, target_date. Returns the same rows with usual (in today's money, at the
    latest CPI before the target date), usual_sigma and usual_years. usual is NaN with too little history.

    cpi_by_month (region_code, obs_date, cpi): where to look up that latest CPI. The default, the months in `real`,
    is fine when `real` holds many items; one item alone can have gaps of years, and its last CPI would be stale."""
    cpi_by_month = real if cpi_by_month is None else cpi_by_month
    spread = spreads(forecast_errors(real, seasonal.window_years), seasonal.pooled_sigma)
    out = []
    for r in rows.itertuples():
        h = _history(real, r.commodity_id, r.region_code, r.target_date.month, r.target_date, seasonal.window_years)
        cpi = cpi_by_month[(cpi_by_month.region_code == r.region_code)
                           & (cpi_by_month.obs_date < r.target_date)].sort_values("obs_date").cpi
        if len(h) < MIN_YEARS or cpi.empty:
            out.append((np.nan, np.nan, len(h)))
            continue
        out.append((float(np.exp(np.median(h)) * cpi.iloc[-1]),
                    spread(r.commodity_id, r.region_code), len(h)))
    return rows.assign(usual=[o[0] for o in out], usual_sigma=[o[1] for o in out], usual_years=[o[2] for o in out])


def rate_vs_usual(fair: float, usual: float, sigma: float) -> dict:
    """Where today's fair price sits among past years at this time of year."""
    pct = float(ndtr(np.log(fair / usual) / max(sigma, 1e-9))) * 100
    verdict = next(name for cut, name in USUAL_TIERS if round(pct, 1) <= cut)
    return {"usual_price": round(usual, 2), "vs_usual_pct": round((fair / usual - 1) * 100, 1),
            "usual_percentile": round(pct), "usual_verdict": verdict}
