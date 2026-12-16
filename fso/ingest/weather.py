"""Daily weather for producing regions from Open-Meteo's historical archive (free, no key)."""
from datetime import date, timedelta

import httpx
from sqlalchemy import text

from fso import catalog
from fso.config import settings
from fso.db import tx, upsert_covariates

VARS = {"temperature_2m_max": "WX_TMAX", "temperature_2m_min": "WX_TMIN", "precipitation_sum": "WX_PRECIP"}


def parse(payload: dict, location: str) -> list[dict]:
    daily = payload.get("daily", {})
    rows = []
    for i, day in enumerate(daily.get("time", [])):
        for var, code in VARS.items():
            v = daily.get(var, [None] * (i + 1))[i]
            if v is not None:
                rows.append(dict(series_code=f"{code}:{location}", region_code="US",
                                 obs_date=date.fromisoformat(day), value=float(v), source="open_meteo"))
    return rows


def _last_for(location: str) -> date | None:
    with tx() as conn:
        return conn.execute(text("""SELECT max(obs_date) FROM covariate_observation
                                    WHERE source = 'open_meteo' AND series_code LIKE :p"""),
                            {"p": f"%:{location}"}).scalar()


def ingest() -> tuple[int, int]:
    end = date.today() - timedelta(days=2)  # archive lags a couple of days
    total = changed = 0
    for loc, (lat, lon) in catalog.WEATHER_LOCATIONS.items():
        # per location, so a growing area just added to catalog.py gets its full history
        last = _last_for(loc)
        start = end - timedelta(days=365 * settings.history_years) if last is None else last - timedelta(days=7)
        r = httpx.get(settings.weather_url, timeout=settings.http_timeout, params=dict(
            latitude=lat, longitude=lon, start_date=start.isoformat(), end_date=end.isoformat(),
            daily=",".join(VARS), timezone="UTC"))
        r.raise_for_status()
        rows = parse(r.json(), loc)
        with tx() as conn:
            changed += upsert_covariates(conn, rows)
        total += len(rows)
    return total, changed
