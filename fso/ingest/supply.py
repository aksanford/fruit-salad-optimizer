"""USDA AMS supply-side reports: shipping-point (grower/packer) prices, shipment volumes and truck rates.

All three come from the same MyMarketNews API as the retail and wholesale reports, with the same free key.
They are stored as covariates (one value per series and week, region 'US'), because they describe national
supply, not a retail price in a region:

* Shipping-point prices (`SP:<item>:<series key>`): what packing sheds and importers charge buyers, F.O.B.,
  from the daily reports of each USDA field office (catalog.SHIPPING_POINT_REPORTS). One weekly mean per series
  key (office | variety | package | size | district). Like wholesale prices they are only used as changes of the
  same key over time (features.chained_index), so packages never need converting.
* Shipment volumes (`MOVE_DOM:<item>`, `MOVE_IMP:<item>`): weekly sum of what was shipped from US growing
  districts and what was imported, in millions of pounds, from the daily movement reports (imports from the
  national report, domestic shipments from each field office's: catalog.MOVEMENT_IMPORT_REPORT and
  MOVEMENT_DOMESTIC_REPORTS).
* Truck rates (`TRUCK:<item>:<district>|<destination>`): weekly mean $ per load from a growing district to a
  city, from the national truck rate report (catalog.TRUCK_RATE_REPORT).
"""
import logging
import re
import time
from collections import defaultdict
from datetime import date, timedelta

import httpx

from fso import catalog
from fso.config import settings
from fso.db import tx, upsert_covariates
from fso.ingest.ams import _date, _num, flatten
from fso.ingest.base import SkipSource, last_obs_date

log = logging.getLogger("fso.ingest.supply")


def _week_end(d: date) -> date:
    return d + timedelta(days=6 - d.weekday())


def _get(r: dict, *names: str):
    """First non-empty value among `names`, compared case-insensitively (MARS mixes report_Date and report_date)."""
    lower = {k.lower(): v for k, v in r.items()}
    for n in names:
        v = lower.get(n.lower())
        if v not in (None, "", "N/A"):
            return v
    return None


def _clean(v) -> str:
    v = "" if v is None else str(v).strip().lower()
    return "" if v in ("n/a", "none") else re.sub(r"\s+", " ", v)


def match(commodity: str, variety: str | None) -> str | None:
    """Item slug for a supply-report row. Uses catalog.SUPPLY_MATCH (commodity name, accepted varieties); a row
    with no variety counts when the item accepts any variety or lists '' among its varieties."""
    name, var = (commodity or "").upper().strip(), (variety or "").upper().strip()
    var = "" if var in ("N/A", "NONE") else var
    for slug, matches in catalog.SUPPLY_MATCH.items():
        for m in matches:
            if name == m.commodity and (not m.varieties or var in m.varieties):
                return slug
    return None


def _excluded(r: dict) -> bool:
    if str(_get(r, "organic") or "").upper() in ("Y", "YES", "ORGANIC"):
        return True
    env = str(_get(r, "environment", "env") or "").upper()
    return any(w in env for w in ("GREENHOUSE", "HYDROPONIC", "HOTHOUSE", "SHADE"))


def _query_names() -> str:
    names = sorted({m.commodity.title() for ms in catalog.SUPPLY_MATCH.values() for m in ms})
    return ",".join(f'"{n}"' if "," in n else n for n in names)


def fetch(slug: str, start: date, end: date, attempts: int = 4) -> list[dict]:
    q = f"report_begin_date={start:%m/%d/%Y}:{end:%m/%d/%Y};commodity={_query_names()}"
    for attempt in range(attempts):
        try:
            r = httpx.get(f"{settings.ams_url}/{slug}", params={"q": q, "allSections": "true"},
                          auth=(settings.ams_api_key, ""), timeout=max(settings.http_timeout, 240.0))
            if r.status_code < 500:
                r.raise_for_status()
                return [x for x in flatten(r.json()) if x.get("_section") in (None, "", "Report Details")]
            err: Exception = httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            err = e
        if attempt == attempts - 1:
            raise err
        time.sleep(5 * 2 ** attempt)
    return []


def _row_date(r: dict) -> date | None:
    return _date(_get(r, "report_begin_date", "report_date"))


def _mid_price(r: dict) -> float | None:
    for lo_k, hi_k in (("mostly_low_price", "mostly_high_price"), ("low_price", "high_price")):
        lo, hi = _num(_get(r, lo_k)), _num(_get(r, hi_k))
        if lo and hi:
            return (lo + hi) / 2
        if lo or hi:
            return lo or hi
    return None


# ---- parsers: MARS rows -> covariate rows (pure, tested in tests/test_supply.py) -------------------------------

def parse_shipping_point(rows: list[dict], office: str, reasons: dict | None = None) -> list[dict]:
    def drop(why):
        if reasons is not None:
            reasons[why] = reasons.get(why, 0) + 1
    acc = defaultdict(list)
    for r in rows:
        d = _row_date(r)
        variety = _get(r, "variety", "var")
        slug = match(str(_get(r, "commodity") or ""), variety)
        if not d or not slug:
            drop("not_matched")
            continue
        if _excluded(r):
            drop("organic_or_greenhouse")
            continue
        p = _mid_price(r)
        if not p:
            drop("no_price")
            continue
        key = "|".join([office] + [_clean(_get(r, *k)) for k in
                                   (("variety", "var"), ("package", "pkg"), ("item_size",), ("district", "origin"))])
        acc[(slug, _week_end(d), key)].append(p)
        drop("kept")
    return [dict(series_code=f"SP:{slug}:{key}", region_code="US", obs_date=wk, value=round(sum(v) / len(v), 4),
                 source="ams_shipping_point") for (slug, wk, key), v in acc.items()]


def parse_movement(rows: list[dict], keep: str, reasons: dict | None = None) -> list[dict]:
    """keep: 'IMP' (imports) or 'DOM' (domestic shipments); other rows are dropped."""
    def drop(why):
        if reasons is not None:
            reasons[why] = reasons.get(why, 0) + 1
    acc = defaultdict(float)
    for r in rows:
        d = _row_date(r)
        slug = match(str(_get(r, "commodity") or ""), _get(r, "variety", "var"))
        if not d or not slug:
            drop("not_matched")
            continue
        if _excluded(r):
            drop("organic_or_greenhouse")
            continue
        lbs = _num(_get(r, "1 lb units"))
        if lbs is None:
            ttd = _num(_get(r, "ttd 10000 lb units"))
            lbs = ttd * 10000 if ttd is not None else None
        if lbs is None:
            drop("no_volume")
            continue
        flow = str(_get(r, "import/export") or "D").upper()[:1]
        kind = {"I": "IMP", "D": "DOM"}.get(flow)
        if kind != keep:
            drop("other_flow")
            continue
        acc[(slug, kind, _week_end(d))] += lbs / 1e6
        drop("kept")
    return [dict(series_code=f"MOVE_{kind}:{slug}", region_code="US", obs_date=wk, value=round(v, 4),
                 source="ams_movement") for (slug, kind, wk), v in acc.items()]


def parse_truck(rows: list[dict], reasons: dict | None = None) -> list[dict]:
    def drop(why):
        if reasons is not None:
            reasons[why] = reasons.get(why, 0) + 1
    acc = defaultdict(list)
    for r in rows:
        d = _row_date(r)
        slug = match(str(_get(r, "commodity") or ""), _get(r, "variety", "var"))
        if not d or not slug:
            drop("not_matched")
            continue
        p = _mid_price(r)
        if not p:
            drop("no_price")
            continue
        key = f"{_clean(_get(r, 'district'))}|{_clean(_get(r, 'destination_city'))}"
        acc[(slug, _week_end(d), key)].append(p)
        drop("kept")
    return [dict(series_code=f"TRUCK:{slug}:{key}", region_code="US", obs_date=wk, value=round(sum(v) / len(v), 2),
                 source="ams_truck") for (slug, wk, key), v in acc.items()]


# ---- ingesters -----------------------------------------------------------------------------------------------

def _run(source: str, jobs: list[tuple[str, callable]], chunk_weeks: int, full: bool, since: date | None):
    """Fetch every (slug, parser) job from the last stored week (minus 3 weeks for corrections), or the whole
    history window, in chunks that start on a Monday; each chunk is saved before the next is fetched."""
    if not settings.ams_api_key:
        raise SkipSource("AMS_API_KEY not set")
    today = date.today()
    last = last_obs_date("covariate_observation", source)
    start = since or (today - timedelta(days=365 * settings.history_years) if full or last is None
                      else last - timedelta(days=21))
    start -= timedelta(days=start.weekday())
    total = changed = 0
    for slug, parse in jobs:
        chunk = start
        while chunk <= today:
            end = chunk + timedelta(weeks=chunk_weeks, days=-1)
            rows = parse(fetch(slug, chunk, min(end, today)))
            with tx() as conn:
                changed += upsert_covariates(conn, rows)
            total += len(rows)
            log.info("%s %s: %s to %s, %d weekly rows", source, slug, chunk, end, len(rows))
            chunk = end + timedelta(days=1)
    return total, changed


def ingest_shipping_point(full: bool = False, since: date | None = None) -> tuple[int, int]:
    jobs = [(slug, lambda rows, o=office: parse_shipping_point(rows, o))
            for office, slugs in catalog.SHIPPING_POINT_REPORTS.items() for slug in slugs]
    return _run("ams_shipping_point", jobs, 26, full, since)


def ingest_movement(full: bool = False, since: date | None = None) -> tuple[int, int]:
    jobs = [(catalog.MOVEMENT_IMPORT_REPORT, lambda rows: parse_movement(rows, "IMP"))]
    jobs += [(slug, lambda rows: parse_movement(rows, "DOM")) for slug in catalog.MOVEMENT_DOMESTIC_REPORTS]
    return _run("ams_movement", jobs, 8, full, since)


def ingest_truck(full: bool = False, since: date | None = None) -> tuple[int, int]:
    return _run("ams_truck", [(catalog.TRUCK_RATE_REPORT, parse_truck)], 26, full, since)
