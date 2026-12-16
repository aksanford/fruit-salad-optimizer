"""USDA AMS terminal-market (wholesale) prices: what wholesalers in 11 big-city produce markets charge grocers
and restaurants, reported daily per item, variety, package, size and origin.

Each market publishes three daily reports (fruit; vegetables; onions and potatoes), listed in
catalog.TERMINAL_MARKETS. We ask MARS only for our commodities (`commodity="..."` in the query), keep
conventional, non-greenhouse rows of the varieties BLS prices, and store one row per market, week and
"series key" (variety | package | size | origin) with the mean of that week's daily prices.

Prices stay per shipping package (a 40 lb carton of bananas, a carton of 24 heads of iceberg). They are only
used as *changes* of the same key over time (see features.wholesale_index), so the package never has to be
converted to a retail unit, and a change in which origins or sizes happen to be quoted can't fake a price move.
"""
import logging
import re
import time
from collections import defaultdict
from datetime import date, timedelta

import httpx

from fso import catalog
from fso.config import settings
from fso.db import commodity_ids, tx, upsert_prices
from fso.ingest.ams import _date, _num, flatten
from fso.ingest.base import SkipSource, last_obs_date

log = logging.getLogger("fso.ingest.terminal")
SOURCE = "ams_terminal"
CHUNK_WEEKS = 26          # half a year per request: about 1-3 MB of JSON per market and report


def _week_end(d: date) -> date:
    """Sunday that ends d's Monday-Sunday week (the same weeks pandas' period 'W' uses in features.py)."""
    return d + timedelta(days=6 - d.weekday())


def _clean(v) -> str:
    v = "" if v is None else str(v).strip()
    return "" if v.upper() in ("N/A", "NONE") else v


def match(commodity: str, variety: str) -> str | None:
    name, var = commodity.upper().strip(), (variety or "N/A").upper().strip()
    for c in catalog.COMMODITIES:
        for m in c.terminal:
            if name == m.commodity and (not m.varieties or var in m.varieties):
                return c.slug
    return None


def row_price(r: dict) -> float | None:
    """Midpoint of the 'mostly' range when reported (the price most sales were at), else of the full range."""
    for lo_k, hi_k in (("mostly_low_price", "mostly_high_price"), ("low_price", "high_price")):
        lo, hi = _num(r.get(lo_k)), _num(r.get(hi_k))
        if lo and hi:
            return (lo + hi) / 2
        if lo or hi:
            return lo or hi
    return None


def parse_rows(rows: list[dict], market: str, reasons: dict | None = None) -> list[dict]:
    """Daily MARS rows of one market -> weekly price_observation dicts (without commodity_id)."""
    def drop(why: str):
        if reasons is not None:
            reasons[why] = reasons.get(why, 0) + 1

    acc: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r.get("_section") not in (None, "Report Details"):
            continue
        d = _date(r.get("report_date") or r.get("report_begin_date"))
        if not d:
            drop("no_date")
            continue
        slug = match(str(r.get("commodity") or ""), str(r.get("variety") or ""))
        if not slug:
            drop("commodity_or_variety_not_matched")
            continue
        if str(r.get("organic") or "").upper() in ("Y", "YES", "ORGANIC"):
            drop("organic")
            continue
        env = str(r.get("environment") or "").upper()
        if "GREENHOUSE" in env or "HYDROPONIC" in env or "HOTHOUSE" in env:
            drop("greenhouse")
            continue
        price = row_price(r)
        if not price:
            drop("no_price")
            continue
        lo, hi = _num(r.get("low_price")), _num(r.get("high_price"))
        key = "|".join(_clean(r.get(k)).lower() for k in ("variety", "package", "item_size", "origin"))
        acc[(slug, _week_end(d), re.sub(r"\s+", " ", key))].append((price, lo, hi))
        drop("kept")
    out = []
    for (slug, week, key), v in acc.items():
        prices = [p for p, _, _ in v]
        los = [lo for _, lo, _ in v if lo]
        his = [hi for _, _, hi in v if hi]
        out.append(dict(source=SOURCE, price_type="wholesale", slug=slug, region_code=market, obs_date=week,
                        variant=key, price=round(sum(prices) / len(prices), 4),
                        price_low=min(los) if los else None, price_high=max(his) if his else None,
                        sample_n=len(v), raw=None))
    return out


def _query_names(report: int) -> str:
    """MARS filter for the commodities in one report. Names with a comma must be quoted; commas separate names."""
    names = sorted({m.commodity.title() for c in catalog.COMMODITIES if c.terminal_report == report for m in c.terminal})
    return ",".join(f'"{n}"' if "," in n else n for n in names)


def fetch(slug: str, report: int, start: date, end: date, attempts: int = 4) -> list[dict]:
    q = f"report_begin_date={start:%m/%d/%Y}:{end:%m/%d/%Y};commodity={_query_names(report)}"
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


def ingest(full: bool = False, since: date | None = None, markets: list[str] | None = None) -> tuple[int, int]:
    """Weekly wholesale prices for every market since the newest week we have (minus two weeks, as reports are
    sometimes corrected). The first run, or `full`, backfills the whole history window in half-year chunks; each
    chunk is saved before the next is fetched, so an interrupted backfill resumes with `since`."""
    if not settings.ams_api_key:
        raise SkipSource("AMS_API_KEY not set")
    today = date.today()
    last = last_obs_date("price_observation", SOURCE)
    if since:
        start = since
    elif full or last is None:
        start = today - timedelta(days=365 * settings.history_years)
    else:
        start = last - timedelta(days=21)
    start -= timedelta(days=start.weekday())       # chunks start on a Monday and end on a Sunday, so no week is
    total = changed = 0                            # ever split between two requests (its mean would be partial)
    with tx() as conn:
        ids = commodity_ids(conn)
    for market, (_, _, slugs) in catalog.TERMINAL_MARKETS.items():
        if markets and market not in markets:
            continue
        chunk = start
        while chunk <= today:
            end = chunk + timedelta(weeks=CHUNK_WEEKS, days=-1)
            parsed = []
            for report, slug in enumerate(slugs):
                parsed += parse_rows(fetch(slug, report, chunk, min(end, today)), market)
            for p in parsed:
                p["commodity_id"] = ids[p.pop("slug")]
            with tx() as conn:
                changed += upsert_prices(conn, parsed)
            total += len(parsed)
            log.info("terminal %s: saved %s to %s (%d weekly rows)", market, chunk, end, len(parsed))
            chunk = end + timedelta(days=1)
    return total, changed
