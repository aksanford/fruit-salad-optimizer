"""Synthetic data so the whole pipeline can run before any API keys exist. Everything is tagged source='demo'
and wiped by `fso seed-demo --clear`. Never mix demo and real data for a model you trust."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso.db import commodity_ids, tx, upsert_covariates, upsert_prices

BASE = {"bananas": 0.62, "oranges_navel": 1.45, "lemons": 2.10, "grapefruit": 1.50, "strawberries": 3.40,
        "potatoes_white": 0.95, "lettuce_iceberg": 1.35, "lettuce_romaine": 2.60, "tomatoes_field": 1.95}
REGION_MULT = {"US": 1.0, "NE": 1.10, "MW": 0.95, "S": 0.94, "W": 1.05}


def clear() -> None:
    with tx() as conn:
        conn.execute(text("DELETE FROM prediction_score"))
        conn.execute(text("DELETE FROM prediction"))
        conn.execute(text("DELETE FROM model_run"))
        conn.execute(text("DELETE FROM price_observation WHERE source = 'demo'"))
        conn.execute(text("DELETE FROM covariate_observation WHERE source = 'demo'"))


def seed(years: int = 8, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    end = date.today() - timedelta(days=45)  # mimic BLS publication lag
    days = pd.date_range(end - timedelta(days=365 * years), date.today() - timedelta(days=2), freq="D")
    weeks = pd.date_range(days[0], days[-1], freq="W-FRI")

    # Weather per location, with occasional freezes / heat waves / floods that hit supply.
    wx_rows, shock = [], {}
    for loc in catalog.WEATHER_LOCATIONS:
        doy = days.day_of_year.to_numpy()
        tmax = 24 + 9 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, len(days))
        tmin = tmax - 12 + rng.normal(0, 2, len(days))
        precip = rng.gamma(0.3, 4, len(days))
        loc_shock = np.zeros(len(days))
        for start in rng.choice(len(days) - 20, size=years, replace=False):  # ~1 event a year
            kind = rng.integers(3)
            sl = slice(start, start + 7)
            if kind == 0:
                tmin[sl] -= 14
            elif kind == 1:
                tmax[sl] += 13
            else:
                precip[sl] += 40
            loc_shock[start:start + 60] += 0.15  # supply loss for ~2 months
        shock[loc] = pd.Series(loc_shock, index=days)
        for d, a, b, c in zip(days, tmax, tmin, precip):
            for code, v in (("WX_TMAX", a), ("WX_TMIN", b), ("WX_PRECIP", c)):
                wx_rows.append(dict(series_code=f"{code}:{loc}", region_code="US", obs_date=d.date(), value=round(float(v), 2), source="demo"))

    # Diesel and CPI.
    diesel = 3.2 + np.cumsum(rng.normal(0, 0.04, len(weeks)))
    cov_rows = list(wx_rows)
    for region, mult in REGION_MULT.items():
        cov_rows += [dict(series_code="DIESEL", region_code=region, obs_date=w.date(), value=round(float(v * mult), 3), source="demo")
                     for w, v in zip(weeks, diesel)]
    months = pd.date_range(days[0], days[-1], freq="MS") + pd.Timedelta(days=14)
    cpi = 250 * np.exp(np.cumsum(rng.normal(0.0025, 0.006, len(months))))
    for region in REGION_MULT:
        for code, scale in (("CPI_FV", 1.0), ("CPI_FOOD_HOME", 1.1)):
            cov_rows += [dict(series_code=code, region_code=region, obs_date=m.date(), value=round(float(v * scale), 3), source="demo")
                         for m, v in zip(months, cpi)]

    price_rows = []
    with tx() as conn:
        ids = commodity_ids(conn)
    fuel = pd.Series(np.log(diesel / diesel[0]), index=weeks)
    for c in catalog.COMMODITIES:
        sup = sum(shock[loc] for loc in c.growing_regions) / max(len(c.growing_regions), 1)
        sup_w = sup.resample("W-FRI").mean().reindex(weeks).fillna(0)
        season = 0.12 * np.sin(2 * np.pi * (weeks.day_of_year - rng.integers(365)) / 365)
        ar = np.zeros(len(weeks))
        for i in range(1, len(weeks)):
            ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.03)
        log_whl = np.log(BASE[c.slug] * 0.45) + season + ar + sup_w.to_numpy() + 0.3 * fuel.to_numpy()
        whl = pd.Series(np.exp(log_whl), index=weeks)
        # Retail follows wholesale with a ~4 week lag and a sticky markup.
        retail_w = (whl.shift(4).bfill().rolling(6, min_periods=1).mean() / 0.45) * np.exp(0.02 * np.arange(len(weeks)) / 52)  # ~2%/yr drift
        for region, mult in REGION_MULT.items():
            r = retail_w * mult * np.exp(rng.normal(0, 0.02, len(weeks)))
            monthly = r.resample("MS").mean()
            monthly.index = monthly.index + pd.Timedelta(days=14)
            price_rows += [dict(source="demo", price_type="retail_avg", commodity_id=ids[c.slug], region_code=region,
                                obs_date=d.date(), price=round(float(v), 4)) for d, v in monthly.items() if d.date() <= end]
            price_rows += [dict(source="demo", price_type="wholesale", commodity_id=ids[c.slug], region_code=region,
                                obs_date=d.date(), price=round(float(v * mult), 4)) for d, v in whl.items()]
        for code, name, level, parent in catalog.REGIONS:
            if level == "ams_region":
                adv = retail_w * REGION_MULT[parent] * 0.86 * np.exp(rng.normal(0, 0.05, len(weeks)))
                down, up = rng.uniform(0.05, 0.2, len(weeks)), rng.uniform(0.05, 0.25, len(weeks))
                price_rows += [dict(source="demo", price_type="retail_advertised", commodity_id=ids[c.slug], region_code=code,
                                    obs_date=d.date(), variant="conventional||lb", price=round(float(v), 4),
                                    price_low=round(float(v * np.exp(-a)), 4), price_high=round(float(v * np.exp(b)), 4),
                                    sample_n=int(rng.integers(500, 5000)))
                               for (d, v), a, b in zip(adv.items(), down, up)]
    with tx() as conn:
        p = upsert_prices(conn, price_rows)
        cv = upsert_covariates(conn, cov_rows)
    return {"price_rows": p, "covariate_rows": cv}
