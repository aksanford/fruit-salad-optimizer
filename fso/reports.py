"""Shelf prices that shoppers report from the web page: user-reported, unconfirmed.

They are stored like any shelf price (price_type 'store_shelf') under source 'user', with the store name the
shopper typed as the variant, and shown on the page only as "reported by shoppers, unconfirmed". They never
calibrate the model's store range (model._shelf_with_predictions) and are not offered as comparison stores.

A price far outside what any store charges (under a fifth or over five times the fair price) is refused as a
likely typo or wrong unit. One report per store, item and day: a second report that day replaces the first.
"""
import re
from datetime import date, datetime, timezone

from sqlalchemy import text

from fso.config import local_today
from fso.db import commodity_ids, tx, upsert_prices

SOURCE = "user"
MAX_AGE_DAYS = 14
PER_ITEM = 3
PLAUSIBLE = (0.2, 5.0)      # x fair price


def clean_store(name: str) -> str:
    """Collapse spaces, so 'Aldi  Main St ' and 'Aldi Main St' are one store."""
    return re.sub(r"\s+", " ", name or "").strip()[:80]


def save(store: str, region: str, prices: dict[str, float], fair: dict[str, float], zip_code: str | None = None,
         day: date | None = None) -> dict:
    """Save one shopper's prices at one store. `fair` is today's fair price per item, for the typo check."""
    store = clean_store(store)
    day = day or local_today()
    with tx() as conn:
        ids = commodity_ids(conn)
    rows, refused = [], {}
    for slug, price in prices.items():
        f = fair.get(slug)
        if slug not in ids or f is None:
            refused[slug] = "no current fair price for this item"
        elif not PLAUSIBLE[0] * f <= price <= PLAUSIBLE[1] * f:
            refused[slug] = f"${price:.2f} is far from the fair price ${f:.2f}: check the price and the unit"
        else:
            rows.append(dict(source=SOURCE, price_type="store_shelf", commodity_id=ids[slug], region_code=region,
                             obs_date=day, variant=store, price=round(float(price), 2),
                             raw={"store": store, "zip": zip_code,
                                  "reported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    if rows:
        with tx() as conn:
            upsert_prices(conn, rows)
    return {"saved": len(rows), "refused": refused}


def recent(region: str) -> dict[str, list[dict]]:
    """Newest reports per item in a region (a region of US means all regions), at most PER_ITEM stores each."""
    q = """SELECT c.slug, po.variant AS store, po.price::float AS price, po.obs_date, po.region_code
           FROM price_observation po JOIN commodity c ON c.id = po.commodity_id AND c.active
           WHERE po.source = :src AND po.price_type = 'store_shelf' AND po.obs_date >= current_date - :days"""
    if region != "US":
        q += " AND po.region_code = :r"
    with tx() as conn:
        rows = conn.execute(text(q + " ORDER BY po.obs_date DESC, po.ingested_at DESC"),
                            {"src": SOURCE, "days": MAX_AGE_DAYS, "r": region}).mappings().all()
    out: dict[str, list[dict]] = {}
    for r in rows:
        items = out.setdefault(r["slug"], [])
        if len(items) < PER_ITEM and all(i["store"] != r["store"] for i in items):
            items.append({"store": r["store"], "price": r["price"], "date": r["obs_date"], "region": r["region_code"]})
    return out
