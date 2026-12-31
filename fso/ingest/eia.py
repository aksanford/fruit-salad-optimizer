"""Weekly retail diesel price (a proxy for trucking cost), national and by PADD region."""
from datetime import date, timedelta

import httpx

from fso import catalog
from fso.config import settings
from fso.db import tx, upsert_covariates
from fso.ingest import fetch
from fso.ingest.base import SkipSource, last_obs_date


def parse(payload: dict) -> list[dict]:
    region_by_series = {s: r for r, s in catalog.EIA_DIESEL_SERIES.items()}
    rows = []
    for d in payload.get("response", {}).get("data", []):
        region = region_by_series.get(d.get("series"))
        if region and d.get("value") is not None:
            rows.append(dict(series_code="DIESEL", region_code=region, obs_date=date.fromisoformat(d["period"]),
                             value=float(d["value"]), source="eia"))
    return rows


def ingest() -> tuple[int, int]:
    if not settings.eia_api_key:
        raise SkipSource("EIA_API_KEY not set")
    last = last_obs_date("covariate_observation", "eia")
    start = date.today() - timedelta(days=365 * settings.history_years) if last is None else last - timedelta(days=28)
    params = [("api_key", settings.eia_api_key), ("frequency", "weekly"), ("data[0]", "value"),
              ("start", start.isoformat()), ("length", "5000")]
    params += [("facets[series][]", s) for s in catalog.EIA_DIESEL_SERIES.values()]
    with httpx.Client(timeout=fetch.timeout(settings.http_timeout)) as client:
        r = fetch.get(client, settings.eia_url, params=params)
    rows = parse(r.json())
    with tx() as conn:
        return len(rows), upsert_covariates(conn, rows)
