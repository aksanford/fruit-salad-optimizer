"""BLS Average Price (AP) retail prices + CPI indexes, monthly, national and by census region."""
from datetime import date

import httpx
from sqlalchemy import text

from fso import catalog
from fso.config import settings
from fso.db import commodity_ids, tx, upsert_covariates, upsert_prices
from fso.ingest.base import SkipSource, last_obs_date

MAX_SERIES_PER_CALL = 50
MAX_YEARS_PER_CALL = 20


def ap_series() -> dict[str, tuple[str, str]]:
    """series_id -> (commodity slug, region code)."""
    out = {}
    for c in catalog.COMMODITIES:
        if c.bls_item:
            for region, area in catalog.BLS_AREAS.items():
                out[f"APU{area}{c.bls_item}"] = (c.slug, region)
    return out


def cpi_series() -> dict[str, tuple[str, str]]:
    return {tmpl.format(area=area): (code, region)
            for code, tmpl in catalog.CPI_SERIES.items() for region, area in catalog.BLS_AREAS.items()}


def parse_series(payload: dict) -> dict[str, list[tuple[date, float]]]:
    """BLS v2 response -> {series_id: [(period date, value)]}. Skips annual averages and missing values."""
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS error: {payload.get('message')}")
    out: dict[str, list[tuple[date, float]]] = {}
    for s in payload.get("Results", {}).get("series", []):
        pts = []
        for d in s.get("data", []):
            period = d.get("period", "")
            if not period.startswith("M") or period == "M13":
                continue
            try:
                value = float(d["value"])
            except (ValueError, KeyError):
                continue  # BLS uses '-' for unavailable
            pts.append((date(int(d["year"]), int(period[1:]), 15), value))  # mid-month
        out[s["seriesID"]] = pts
    return out


def _fetch(series_ids: list[str], start_year: int, end_year: int) -> dict:
    payload = {"seriesid": series_ids, "startyear": str(start_year), "endyear": str(end_year),
               "registrationkey": settings.bls_api_key}
    r = httpx.post(settings.bls_url, json=payload, timeout=settings.http_timeout)
    r.raise_for_status()
    return r.json()


def _fetch_all(series_ids: list[str], start_year: int, end_year: int):
    for i in range(0, len(series_ids), MAX_SERIES_PER_CALL):
        chunk = series_ids[i:i + MAX_SERIES_PER_CALL]
        for y in range(start_year, end_year + 1, MAX_YEARS_PER_CALL):
            yield parse_series(_fetch(chunk, y, min(y + MAX_YEARS_PER_CALL - 1, end_year)))


def _year_window(source: str, table: str) -> tuple[int, int]:
    today = date.today()
    last = last_obs_date(table, source)
    # Re-pull the last 2 years each time: BLS revises recent months.
    start = today.year - settings.history_years if last is None else min(last.year, today.year) - 1
    return start, today.year


def _series_with_data() -> set[str]:
    with tx() as conn:
        return {r[0] for r in conn.execute(text(
            "SELECT DISTINCT raw->>'series' FROM price_observation WHERE source = 'bls_ap'")).all()}


def ingest_prices() -> tuple[int, int]:
    """Recent years for series we already have; full history for series we have never fetched (an item just
    added to catalog.py). Series BLS no longer publishes come back empty and cost one extra request a run."""
    if not settings.bls_api_key:
        raise SkipSource("BLS_API_KEY not set")
    start, end = _year_window("bls_ap", "price_observation")
    mapping = ap_series()
    have = _series_with_data()
    new = [s for s in mapping if s not in have]
    old = [s for s in mapping if s in have]
    rows = []
    with tx() as conn:
        ids = commodity_ids(conn)
    batches = [(old, start)] if old else []
    if new:
        batches.append((new, date.today().year - settings.history_years))
    parsed_all = (p for ids_, y0 in batches for p in _fetch_all(ids_, y0, end))
    for parsed in parsed_all:
        for sid, pts in parsed.items():
            slug, region = mapping[sid]
            factor = catalog.COMMODITY_BY_SLUG[slug].bls_factor
            rows += [dict(source="bls_ap", price_type="retail_avg", commodity_id=ids[slug], region_code=region,
                          obs_date=d, price=round(v * factor, 4), raw={"series": sid, "value": v}) for d, v in pts]
    with tx() as conn:
        return len(rows), upsert_prices(conn, rows)


def ingest_cpi() -> tuple[int, int]:
    if not settings.bls_api_key:
        raise SkipSource("BLS_API_KEY not set")
    start, end = _year_window("bls_cpi", "covariate_observation")
    mapping = cpi_series()
    rows = []
    for parsed in _fetch_all(list(mapping), start, end):
        for sid, pts in parsed.items():
            code, region = mapping[sid]
            rows += [dict(series_code=code, region_code=region, obs_date=d, value=v, source="bls_cpi") for d, v in pts]
    with tx() as conn:
        return len(rows), upsert_covariates(conn, rows)


def ppi_series() -> dict[str, list[str]]:
    """PPI series id -> commodity slugs (iceberg and romaine share BLS's one lettuce index)."""
    out: dict[str, list[str]] = {}
    for c in catalog.COMMODITIES:
        if c.ppi_series:
            out.setdefault(c.ppi_series, []).append(c.slug)
    return out


def ingest_ppi() -> tuple[int, int]:
    """Producer Price Index per item (what growers are paid), national, monthly. Stored as covariate
    'PPI:<slug>'. BLS revises a PPI month four months after first publishing it; we keep the latest value."""
    if not settings.bls_api_key:
        raise SkipSource("BLS_API_KEY not set")
    last = last_obs_date("covariate_observation", "bls_ppi")
    today = date.today()
    start = today.year - settings.history_years if last is None else min(last.year, today.year) - 1
    mapping = ppi_series()
    rows = []
    for parsed in _fetch_all(list(mapping), start, today.year):
        for sid, pts in parsed.items():
            for slug in mapping[sid]:
                rows += [dict(series_code=f"PPI:{slug}", region_code="US", obs_date=d, value=v, source="bls_ppi")
                         for d, v in pts]
    with tx() as conn:
        return len(rows), upsert_covariates(conn, rows)
