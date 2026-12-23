"""USDA AMS MyMarketNews (MARS API): weekly advertised retail prices, and optionally terminal-market wholesale.

Auth is HTTP basic with the API key as the username and an empty password.
Field names differ between reports, so rows are read through `_pick` with several candidate names.
Run `fso ams-sample 3324` once with a real key to confirm the field names for each report you add.
"""
import logging
import re
import time
from datetime import date, datetime, timedelta

import httpx
from sqlalchemy import text

from fso import catalog
from fso.config import settings
from fso.db import commodity_ids, tx, upsert_prices
from fso.ingest.base import SkipSource, last_obs_date

log = logging.getLogger("fso.ingest.ams")

DATE_FIELDS = ("report_date", "report_end_date", "published_date", "report_begin_date")
REGION_FIELDS = ("region", "region_name", "market_location_name", "market", "city_name")
COMMODITY_FIELDS = ("commodity", "commodity_name")
VARIETY_FIELDS = ("variety", "var", "variety_name")
UNIT_FIELDS = ("size", "unit", "package", "pkg", "unit_of_sale", "item_size")
AVG_FIELDS = ("weighted_avg_price", "wtd_avg_price", "weighted_average", "avg_price", "price_avg", "mostly_avg")
LOW_FIELDS = ("price_min", "low_price", "price_low", "low_price_min")
HIGH_FIELDS = ("price_max", "high_price", "price_high", "high_price_max")
COUNT_FIELDS = ("stores_with_ads", "store_count", "number_of_stores", "stores", "number_of_ads", "num_ads", "ad_count")
RANGE_FIELDS = ("price_range",)          # "0.59 - 0.69", or "3.99" when every ad had one price
ORGANIC_FIELDS = ("organic", "organic_conventional", "production_method", "type")


# Field names as seen in the MARS API for report 3324 (December 2026): size, wtd_Avg_Price, price_Range,
# stores_with_Ads, organic. Names are compared case-insensitively. If none of the candidates is present, a field
# whose name contains one of these words (split on "_") is used; `fso ams-audit` prints what it picked.
FUZZY = {
    UNIT_FIELDS: ("unit", "package", "pkg", "size"),
    AVG_FIELDS: ("avg", "average"),
    COUNT_FIELDS: ("stores", "store", "ads"),
    VARIETY_FIELDS: ("variety",),
    REGION_FIELDS: ("region",),
    COMMODITY_FIELDS: ("commodity",),
    RANGE_FIELDS: ("range",),
}


def resolve_field(row: dict, names: tuple[str, ...]) -> str | None:
    """Which key of `row` holds this kind of value: an exact candidate first, then a whole-word match."""
    lower = {k.lower(): k for k in row if not k.startswith("_")}
    for n in names:
        if n in lower:
            return lower[n]
    for word in FUZZY.get(names, ()):
        for lk, k in lower.items():
            if word in lk.split("_"):
                return k
    return None


def _pick(row: dict, names: tuple[str, ...]):
    k = resolve_field(row, names)
    v = row.get(k) if k else None
    return None if v in (None, "", "N/A") else v


def parse_range(v) -> tuple[float | None, float | None]:
    """'0.59 - 0.69' -> (0.59, 0.69); '3.99' -> (3.99, 3.99)."""
    if v is None:
        return None, None
    parts = [_num(x) for x in re.split(r"\s*-\s*", str(v).strip()) if x.strip()]
    parts = [x for x in parts if x is not None]
    if not parts:
        return None, None
    return min(parts), max(parts)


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
    """MARS returns {'results': [...]} or, with allSections, a list of sections each holding results.
    The section name is kept on each row as `_section` (it can say whether the rows are organic)."""
    if isinstance(payload, dict):
        return list(payload.get("results", []))
    rows = []
    for section in payload:
        if isinstance(section, dict):
            name = section.get("reportSection") or section.get("section") or ""
            rows += [{**r, "_section": name} for r in section.get("results", []) if isinstance(r, dict)]
    return rows


_WEIGHT = re.compile(r"^(?:(\d+(?:\.\d+)?)\s*)?(LB|LBS|POUND|POUNDS|OZ|OUNCE|OUNCES)\b")


def parse_pack(unit: str) -> tuple[str, float | None] | None:
    """AMS unit text -> (pack label, pounds per pack). 'each' has no weight. Unknown packs -> None.

    'per lb' -> ('lb', 1.0); '3 lb bag' -> ('3lb', 3.0); '16 oz package' -> ('16oz', 1.0); 'each' -> ('each', None).
    Packs given by volume or count ('1 pint (11-12 oz cntr)', '3 count filmbag') are rejected: their weight is not exact.
    """
    u = unit.upper().strip()
    if u in ("EACH", "PER EACH", "EA"):
        return ("each", None)
    u = re.sub(r"^PER\s+", "", u)
    m = _WEIGHT.match(u)
    if not m:
        return None
    qty = float(m.group(1)) if m.group(1) else 1.0
    is_oz = m.group(2).startswith("O")
    lbs = qty / 16 if is_oz else qty
    if qty == 1 and not is_oz and not m.group(1):
        label = "lb"
    else:
        label = f"{m.group(1) or '1'}{'oz' if is_oz else 'lb'}"
    return (label, lbs)


def match_commodity(name: str, variety: str) -> str | None:
    name, variety = name.upper().strip(), variety.upper().strip()
    for c in catalog.COMMODITIES:
        for m in c.ams:
            if name == m.commodity and (not m.varieties or variety in m.varieties):
                return c.slug
    return None


def _is_organic(r: dict) -> bool:
    if "ORGANIC" in str(r.get("_section", "")).upper():
        return True
    v = str(_pick(r, ORGANIC_FIELDS) or "").upper()
    return v in ("Y", "YES", "TRUE", "ORGANIC")


def parse_rows(rows: list[dict], price_type: str, slug: str, reasons: dict | None = None) -> list[dict]:
    """Map raw MARS rows to price_observation dicts (without commodity_id). Unmapped rows are dropped;
    pass a dict as `reasons` to count why (used by `fso ams-audit`).

    Prices are converted to the commodity's canonical unit when the pack has a known weight
    (e.g. a 5 lb bag of russets at $3.49 is stored as $0.698/lb). The pack stays in `variant`, because
    bagged produce is cheaper per pound than loose, so different packs are never averaged together.
    """
    out = []

    def drop(why: str, key=None):
        if reasons is not None:
            bucket = reasons.setdefault(why, {})
            bucket[key] = bucket.get(key, 0) + 1

    for r in rows:
        d = _date(_pick(r, DATE_FIELDS))
        if not d:
            drop("no_date")
            continue
        region_raw = str(_pick(r, REGION_FIELDS) or "").upper().strip()
        region = catalog.AMS_REGION_NAMES.get(region_raw)
        if not region:
            drop("region_not_mapped", region_raw)
            continue
        if str(r.get("_section", "")).upper() == "REPORT HEADER":
            drop("report_header")
            continue
        if str(r.get("_section", "")).upper() == "REPORT DETAILS" and region != "US":
            drop("regional_row_in_details_section")  # the same row, with its price range, is in "Report by Region"
            continue
        name = str(_pick(r, COMMODITY_FIELDS) or "")
        variety = str(_pick(r, VARIETY_FIELDS) or "")
        commodity = match_commodity(name, variety)
        if not commodity:
            drop("commodity_not_in_catalog", f"{name.upper()} | {variety.upper()}")
            continue
        unit = str(_pick(r, UNIT_FIELDS) or "")
        pack = parse_pack(unit)
        if not pack:
            drop("pack_not_understood", f"{commodity} | {unit}")
            continue
        price = _num(_pick(r, AVG_FIELDS))
        if not price:
            drop("no_price", commodity)
            continue
        label, lbs = pack
        c = catalog.COMMODITY_BY_SLUG[commodity]
        factor = c.unit_lb / lbs if lbs else 1.0   # 'each' stays per item
        low, high = _num(_pick(r, LOW_FIELDS)), _num(_pick(r, HIGH_FIELDS))
        if low is None and high is None:
            low, high = parse_range(_pick(r, RANGE_FIELDS))
        variety = "" if variety.upper() == "N/A" else variety
        variant = "|".join(["organic" if _is_organic(r) else "conventional", variety.lower(), label])
        count = _num(_pick(r, COUNT_FIELDS))
        out.append(dict(source=f"ams_{slug}", price_type=price_type, slug=commodity, region_code=region,
                        obs_date=d, variant=variant, price=round(price * factor, 4),
                        price_low=round(low * factor, 4) if low else None,
                        price_high=round(high * factor, 4) if high else None,
                        sample_n=int(count) if count else None, raw=r))
        drop("kept", f"{commodity} | {variant}")
    return out


def merge_duplicates(rows: list[dict]) -> list[dict]:
    """One row per natural key. Some weeks a report lists the same item, pack and region twice with different
    prices (vine ripe tomatoes, week of 2026-12-11). Saved one after the other, the last one would win and both
    would count as changed on every run. They are averaged instead, weighted by stores with ads. National rows
    come in two sections of the report with the same price and store count; those repeats are counted once."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["source"], r["price_type"], r["slug"], r["region_code"], r["obs_date"], r["variant"]),
                          []).append(r)
    out = []
    for key, same in groups.items():
        quotes: dict[tuple, dict] = {}
        for r in same:
            seen = quotes.setdefault((r["price"], r["sample_n"]), dict(r))
            for k in ("price_low", "price_high"):       # only one of the two sections has the price range
                seen[k] = seen[k] if seen[k] is not None else r[k]
        quotes_ = list(quotes.values())
        if len(quotes_) == 1:
            out.append(quotes_[0])
            continue
        log.info("AMS: %d different prices for %s, averaged: %s", len(quotes_), " ".join(map(str, key[2:])),
                 ", ".join(f"{q['price']} ({q['sample_n']} stores)" for q in quotes_))
        n = [q["sample_n"] or 1 for q in quotes_]
        lows = [q["price_low"] for q in quotes_ if q["price_low"] is not None]
        highs = [q["price_high"] for q in quotes_ if q["price_high"] is not None]
        stores = sum(q["sample_n"] or 0 for q in quotes_)
        out.append({**quotes_[0], "price": round(sum(q["price"] * w for q, w in zip(quotes_, n)) / sum(n), 4),
                    "price_low": min(lows, default=None), "price_high": max(highs, default=None),
                    "sample_n": stores or None, "raw": {"merged": [q["raw"] for q in quotes_]}})
    return out


def fetch_report(slug: str, start: date, end: date, attempts: int = 4) -> list[dict]:
    """One date range of a report. MARS is slow on big ranges, so time-outs and 5xx errors are retried with
    a growing pause (5, 10, 20 s) before giving up."""
    q = f"report_begin_date={start:%m/%d/%Y}:{end:%m/%d/%Y}"
    for attempt in range(attempts):
        try:
            r = httpx.get(f"{settings.ams_url}/{slug}", params={"q": q, "allSections": "true"},
                          auth=(settings.ams_api_key, ""), timeout=max(settings.http_timeout, 180.0))
            if r.status_code < 500:
                r.raise_for_status()
                return flatten(r.json())
            err: Exception = httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            err = e
        if attempt == attempts - 1:
            raise err
        time.sleep(5 * 2 ** attempt)
    return []


def list_reports() -> list[dict]:
    r = httpx.get(settings.ams_url, auth=(settings.ams_api_key, ""), timeout=settings.http_timeout)
    r.raise_for_status()
    return r.json()


def ingest(full: bool = False, since: date | None = None) -> tuple[int, int]:
    """Weekly AMS ads since the last report we have. After adding an item to catalog.py, run once with
    `full=True` (from the start of the history window): the report holds every item, so resuming from the newest
    row never fetches a new item's older weeks. Each 3-month chunk is saved and logged as it completes; if a full
    run is interrupted, resume it with `since` set to the last chunk logged."""
    if not settings.ams_api_key:
        raise SkipSource("AMS_API_KEY not set")
    today = date.today()
    total, changed = 0, 0
    with tx() as conn:
        ids = commodity_ids(conn)
        # Rows written by v0.1 had no pack in `variant` and treated bag prices as per-lb prices.
        # Drop them once so the next fetch re-downloads the full history with the corrected parser.
        conn.execute(text("DELETE FROM price_observation WHERE source LIKE 'ams_%' AND variant NOT LIKE '%|%|%'"))
    for slug, price_type in catalog.AMS_REPORTS:
        last = last_obs_date("price_observation", f"ams_{slug}")
        if since:
            start = since
        elif full or last is None:
            start = today - timedelta(days=365 * settings.history_years)
        else:
            start = last - timedelta(days=14)
        # fetch in 3-month chunks: a year at once can time out. Each chunk is saved before the next one is
        # fetched, so an interrupted backfill resumes from where it stopped on the next run.
        chunk_start = start
        while chunk_start <= today:
            chunk_end = min(chunk_start + timedelta(days=91), today)
            parsed = merge_duplicates(parse_rows(fetch_report(slug, chunk_start, chunk_end), price_type, slug))
            for p in parsed:
                p["commodity_id"] = ids[p.pop("slug")]
            with tx() as conn:
                changed += upsert_prices(conn, parsed)
            total += len(parsed)
            log.info("AMS %s: saved %s to %s (%d rows)", slug, chunk_start, chunk_end, len(parsed))
            chunk_start = chunk_end + timedelta(days=1)
    return total, changed
