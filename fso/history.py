"""Price history for one item: the last 24 months of BLS average prices, each next to the range that was usual for
that time of year, and today's fair price. This is what the chart on the web page draws.

The usual range is the same measure as the "vs. usual" verdict (fso/seasonal.py): the usual level for the calendar
month from the years before it, in that month's money, +-1.2816 x the item's year-to-year spread. So a price above
the shaded range is one the app would have called "unusually pricey", and today's point agrees with today's verdict.
It is not the "normal at stores" range, which says how much stores differ on one day.

Only one item's BLS prices and the food CPI are read (about a thousand short rows), because the hosted database
allows 5 GB of downloads a month.
"""
import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import best_buys as BB
from fso import catalog
from fso import features as F
from fso import seasonal as SE
from fso.db import tx

MONTHS = 24


def _load(slug: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    regions = {"regions": catalog.PREDICTION_REGIONS}
    with tx() as conn:
        prices = pd.read_sql(text("""
            SELECT po.source, po.price_type, po.commodity_id, po.region_code, po.obs_date, po.price::float AS price
            FROM price_observation po JOIN commodity c ON c.id = po.commodity_id
            WHERE c.slug = :slug AND po.price_type = 'retail_avg' AND po.region_code = ANY(:regions)"""),
            conn, params={"slug": slug, **regions}, parse_dates=["obs_date"])
        cov = pd.read_sql(text("""
            SELECT series_code, region_code, obs_date, value FROM covariate_observation
            WHERE series_code = 'CPI_FOOD_HOME' AND region_code = ANY(:regions)"""),
            conn, params=regions, parse_dates=["obs_date"])
        report = conn.execute(text("""SELECT metrics->'vs_usual' FROM model_run
                                      WHERE metrics->'vs_usual' IS NOT NULL ORDER BY id DESC LIMIT 1""")).scalar()
    return F.retail_series(prices), cov, report or {}


def _seasonal(report: dict) -> SE.Seasonal:
    """The window the newest model chose (kept in its metrics, so the model file isn't downloaded)."""
    chosen = report.get("chosen_window")
    if not chosen:
        return SE.Seasonal()
    return SE.Seasonal(window_years=None if chosen == "all" else int(chosen[:-1]),
                       pooled_sigma=report.get("pooled_sigma") or SE.Seasonal.pooled_sigma)


def _usual_range(usual, sigma) -> dict:
    if usual is None or sigma is None or pd.isna(usual) or pd.isna(sigma):
        return {"usual": None, "usual_low": None, "usual_high": None}
    k = float(np.exp(SE.Z80 * sigma))
    return {"usual": round(usual, 3), "usual_low": round(usual / k, 3), "usual_high": round(usual * k, 3)}


def history(slug: str, region: str, months: int = MONTHS) -> dict | None:
    """None when the item has no current prediction. `region` in the result is whose prices these are: the national
    ones when BLS has no current price of its own for the requested region."""
    row = BB.latest_rows(region).get(slug)
    if row and region != "US" and (row.get("scaled_from") or row.get("region_from")):
        region = "US"
        row = BB.latest_rows("US").get(slug)
    if not row:
        return None
    retail, cov, report = _load(slug)
    own = retail[retail.region_code == region]
    price = dict(zip(own.obs_date.dt.to_period("M"), own.price))
    this_month = pd.Period(row["target_date"], "M")
    # every calendar month, so the ones BLS skipped show as gaps; this month only once BLS has published it
    periods = [p for p in pd.period_range(this_month - months, this_month) if p < this_month or p in price]
    at = pd.DataFrame({"commodity_id": retail.commodity_id.iloc[0] if len(retail) else 0, "region_code": region,
                       "target_date": [p.to_timestamp() + pd.Timedelta(days=14) for p in periods]})
    # all regions' prices go in: an item with a short regional history borrows its spread from the others
    usual = SE.usual_levels(SE.real_prices(retail, cov), at, _seasonal(report), cov.rename(columns={"value": "cpi"}))
    points = [{"month": u.target_date.date(), "price": round(price[p], 3) if p in price else None,
               **_usual_range(u.usual, u.usual_sigma)} for p, u in zip(periods, usual.itertuples())]
    return {"commodity": slug, "name": row["commodity_name"], "unit": row["unit"], "region": region,
            "months": points,
            "today": {"date": row["target_date"], "fair_price": round(row["p50"], 3),
                      **_usual_range(row.get("usual"), row.get("usual_sigma"))}}
