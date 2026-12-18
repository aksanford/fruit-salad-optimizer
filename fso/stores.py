"""Stores whose shelf prices we already have, so the web page can fill in a store's prices with one click.

Shelf prices come from two places, both stored as price_type 'store_shelf':

- Kroger's API (source 'kroger', variant '<location id>|<pack>'), with the city and state in `raw`.
- `fso import-csv` (source 'store_csv', variant = the free-text store name from the CSV).

Prices shoppers type into the web page (source 'user') are unconfirmed and are kept out of this list; see
fso/reports.py.

A store's id is '<source>:<key>', e.g. 'kroger:01400376' or 'store_csv:Safeway Main St'. Only prices from the
last MAX_AGE_DAYS count: an older shelf price says little about today's shelf.
"""
from sqlalchemy import text

from fso.db import tx

MAX_AGE_DAYS = 14

# Newest price per store and item. For Kroger the store key is the part of variant before '|'.
_LATEST = """
SELECT DISTINCT ON (o.source, store_key, c.slug)
       o.source, store_key, o.region_code, c.slug AS commodity, o.price, o.obs_date, o.raw
FROM (SELECT *, CASE WHEN source = 'kroger' THEN split_part(variant, '|', 1) ELSE variant END AS store_key
      FROM price_observation
      WHERE price_type = 'store_shelf' AND source <> 'user' AND obs_date >= current_date - :days) o
JOIN commodity c ON c.id = o.commodity_id AND c.active
WHERE store_key <> '' {where}
ORDER BY o.source, store_key, c.slug, o.obs_date DESC
"""


def _label(source: str, key: str, raw: dict | None) -> str:
    raw = raw or {}
    if source == "kroger":
        place = ", ".join(p for p in (raw.get("city"), raw.get("state")) if p)
        name = raw.get("store_name") or f"{(raw.get('chain') or 'Kroger').title()} #{key}"
        return name + (f" ({place})" if place else "")
    return key


def _rows(where: str = "", params: dict | None = None) -> list[dict]:
    with tx() as conn:
        return [dict(r) for r in conn.execute(text(_LATEST.format(where=where)),
                                              {"days": MAX_AGE_DAYS, **(params or {})}).mappings()]


def list_stores(region: str | None = None) -> list[dict]:
    """Stores with recent shelf prices, optionally only those in one census region, most items first."""
    by: dict[str, dict] = {}
    for r in _rows("AND o.region_code = :r" if region and region != "US" else "", {"r": region}):
        sid = f"{r['source']}:{r['store_key']}"
        s = by.setdefault(sid, {"id": sid, "name": _label(r["source"], r["store_key"], r["raw"]),
                                "source": r["source"], "region": r["region_code"], "items": 0, "as_of": r["obs_date"]})
        s["items"] += 1
        s["as_of"] = max(s["as_of"], r["obs_date"])
    return sorted(by.values(), key=lambda s: (-s["items"], s["name"]))


def store_prices(store_id: str) -> dict | None:
    """The newest shelf price of each item at one store, in the item's unit, or None for an unknown store."""
    source, _, key = store_id.partition(":")
    rows = _rows("AND o.source = :s AND store_key = :k", {"s": source, "k": key})
    if not rows:
        return None
    region = max(rows, key=lambda r: r["obs_date"])["region_code"]
    return {"id": store_id, "name": _label(source, key, rows[0]["raw"]), "region": region,
            "as_of": max(r["obs_date"] for r in rows),
            "prices": {r["commodity"]: round(float(r["price"]), 2) for r in rows},
            "details": {r["commodity"]: {"date": r["obs_date"], **{k: (r["raw"] or {}).get(k) for k in (
                "description", "size", "regular", "promo")}} for r in rows}}
