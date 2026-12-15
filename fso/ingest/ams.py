"""USDA AMS MyMarketNews (MARS API): weekly advertised retail prices, and optionally terminal-market wholesale.

Auth is HTTP basic with the API key as the username and an empty password.
Field names differ between reports, so rows are read through `_pick` with several candidate names.
Run `fso ams-sample 3324` once with a real key to confirm the field names for each report you add.
"""
from datetime import date, datetime, timedelta

import httpx

from fso import catalog
from fso.config import settings
from fso.db import commodity_ids, tx, upsert_prices
from fso.ingest.base import SkipSource, last_obs_date

DATE_FIELDS = ("report_date", "report_end_date", "published_date", "report_begin_date")
REGION_FIELDS = ("region", "region_name", "market_location_name", "market", "city_name")
COMMODITY_FIELDS = ("commodity", "commodity_name")
UNIT_FIELDS = ("unit", "package", "pkg", "unit_of_sale")
AVG_FIELDS = ("weighted_avg_price", "wtd_avg_price", "weighted_average", "avg_price", "price_avg", "mostly_avg")
LOW_FIELDS = ("price_min", "low_price", "price_low")
HIGH_FIELDS = ("price_max", "high_price", "price_high")
COUNT_FIELDS = ("store_count", "number_of_stores", "stores")


def _pick(row: dict, names: tuple[str, ...]):
    for n in names:
        v = row.get(n)
        if v not in (None, "", "N/A"):
            return v
    return None


def _num(v) -> float | None:
    try:
        return float(str(v).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def _date(v) -> date | None:
    if v is None:
        return None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(v)[:19], fmt).date()
        except ValueError:
            continue
    return None


def flatten(payload) -> list[dict]:
    """MARS returns {'results': [...]} or, with allSections, a list of sections each holding results."""
    if isinstance(payload, dict):
        return list(payload.get("results", []))
    rows = []
    for section in payload:
        rows += section.get("results", []) if isinstance(section, dict) else []
    return rows


def _match_commodity(name: str, unit: str) -> str | None:
    name, unit = name.upper().strip(), unit.upper().strip()
    for c in catalog.COMMODITIES:
        if name in c.ams_names and (not c.ams_units or any(u in unit for u in c.ams_units)):
            return c.slug
    return None


def parse_rows(rows: list[dict], price_type: str, slug: str) -> list[dict]:
    """Map raw MARS rows to price_observation dicts (without commodity_id). Unmapped rows are dropped."""
    out = []
    for r in rows:
        d = _date(_pick(r, DATE_FIELDS))
        region = catalog.AMS_REGION_NAMES.get(str(_pick(r, REGION_FIELDS) or "").upper().strip())
        commodity = _match_commodity(str(_pick(r, COMMODITY_FIELDS) or ""), str(_pick(r, UNIT_FIELDS) or ""))
        price = _num(_pick(r, AVG_FIELDS))
        if not (d and region and commodity and price):
            continue
        organic = str(r.get("organic", "")).upper() in ("Y", "YES", "TRUE", "ORGANIC")
        variant = "|".join(filter(None, ["organic" if organic else "conventional", str(r.get("variety") or "")]))
        count = _num(_pick(r, COUNT_FIELDS))
        out.append(dict(source=f"ams_{slug}", price_type=price_type, slug=commodity, region_code=region,
                        obs_date=d, variant=variant, price=price, price_low=_num(_pick(r, LOW_FIELDS)),
                        price_high=_num(_pick(r, HIGH_FIELDS)), sample_n=int(count) if count else None, raw=r))
    return out


def fetch_report(slug: str, start: date, end: date) -> list[dict]:
    q = f"report_begin_date={start:%m/%d/%Y}:{end:%m/%d/%Y}"
    r = httpx.get(f"{settings.ams_url}/{slug}", params={"q": q, "allSections": "true"},
                  auth=(settings.ams_api_key, ""), timeout=settings.http_timeout)
    r.raise_for_status()
    return flatten(r.json())


def list_reports() -> list[dict]:
    r = httpx.get(settings.ams_url, auth=(settings.ams_api_key, ""), timeout=settings.http_timeout)
    r.raise_for_status()
    return r.json()


def ingest() -> tuple[int, int]:
    if not settings.ams_api_key:
        raise SkipSource("AMS_API_KEY not set")
    today = date.today()
    total, changed = 0, 0
    with tx() as conn:
        ids = commodity_ids(conn)
    for slug, price_type in catalog.AMS_REPORTS:
        last = last_obs_date("price_observation", f"ams_{slug}")
        start = today - timedelta(days=365 * settings.history_years) if last is None else last - timedelta(days=14)
        # fetch in 1-year chunks to keep responses small
        chunk_start = start
        while chunk_start <= today:
            chunk_end = min(chunk_start + timedelta(days=365), today)
            parsed = parse_rows(fetch_report(slug, chunk_start, chunk_end), price_type, slug)
            for p in parsed:
                p["commodity_id"] = ids[p.pop("slug")]
            with tx() as conn:
                changed += upsert_prices(conn, parsed)
            total += len(parsed)
            chunk_start = chunk_end + timedelta(days=1)
    return total, changed
