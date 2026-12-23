"""Kroger shelf prices from Kroger's official Products and Locations APIs (https://developer.kroger.com).

Every day we look up the stores nearest a fixed list of ZIP codes (catalog.KROGER_ZIPS) and search each one
for our items. For each store and item we keep one price, in the item's BLS unit:

- the item sold loose by the pound if the store has it (bananas, russet potatoes, red tomatoes), otherwise
- the package with its weight on the label closest to the item's usual size (catalog.KrogerMatch.pack_lb):
  a 1 lb clamshell of strawberries, a 4 lb bag of navel oranges.

Items sold only by the each (heads of iceberg and romaine) have no weight and are not collected. The price is
the promotional price when one is running, since that is what a shopper pays at the shelf.

Rows go into price_observation as price_type 'store_shelf', source 'kroger', variant '<store id>|<pack>', so
they feed the same shelf-price check as `fso import-csv` (store_range.calibrate). Kroger is one chain, so these
prices check the range for Kroger stores; see docs/methodology.md, section 4, step 5 for what that does and does
not show.
"""
import logging
import math
import re
import time
from datetime import date

import httpx

from fso import catalog
from fso.config import local_today, settings
from fso.db import commodity_ids, tx, upsert_prices
from fso.ingest.base import SkipSource

log = logging.getLogger("fso.ingest.kroger")
SOURCE = "kroger"
_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(lb|lbs|oz)\b", re.I)


class Client:
    def __init__(self):
        if not (settings.kroger_client_id and settings.kroger_client_secret):
            raise SkipSource("KROGER_CLIENT_ID / KROGER_CLIENT_SECRET not set")
        self.base = settings.kroger_api_base.rstrip("/")
        r = httpx.post(f"{self.base}/connect/oauth2/token",
                       data={"grant_type": "client_credentials", "scope": "product.compact"},
                       auth=(settings.kroger_client_id, settings.kroger_client_secret), timeout=settings.http_timeout)
        r.raise_for_status()
        self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    def get(self, path: str, params: dict) -> list[dict]:
        for attempt in range(4):
            r = httpx.get(f"{self.base}/{path}", params=params, headers=self.headers, timeout=settings.http_timeout)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json().get("data", [])
        r.raise_for_status()
        return []

    def stores(self, zip_code: str | None, n: int, lat_lon: tuple[float, float] | None = None,
               radius_miles: int = 10) -> list[dict]:
        """The n nearest supermarkets to a ZIP code or a point. Kroger also lists its fuel centers (ids with
        'FC', chain 'HART')."""
        params = {"filter.limit": 10, "filter.radiusInMiles": radius_miles}
        if lat_lon:
            params["filter.latLong.near"] = f"{lat_lon[0]:.5f},{lat_lon[1]:.5f}"
        else:
            params["filter.zipCode.near"] = zip_code
        locs = self.get("locations", params)
        return [loc for loc in locs if "FC" not in loc["locationId"] and loc.get("chain") != "HART"][:n]

    def location(self, location_id: str) -> dict | None:
        got = self.get(f"locations/{location_id}", {})
        return got or None

    def products(self, term: str, location_id: str) -> list[dict]:
        return self.get("products", {"filter.term": term, "filter.locationId": location_id, "filter.limit": 25})


def pack_pounds(size: str) -> float | None:
    """'5 lb' -> 5.0, '16 oz' -> 1.0, '1 each' -> None."""
    m = _SIZE.match(size or "")
    if not m:
        return None
    qty = float(m.group(1))
    return qty / 16 if m.group(2).lower() == "oz" else qty


def shelf_price(price: dict) -> float | None:
    regular, promo = price.get("regular") or 0, price.get("promo") or 0
    if promo and 0 < promo < regular:
        return float(promo)
    return float(regular) if regular else None


def pick(slug: str, products: list[dict]) -> dict | None:
    """The product that best stands for the BLS item at this store, with its price per BLS unit."""
    rule = catalog.KROGER_MATCH[slug]
    unit_lb = catalog.COMMODITY_BY_SLUG[slug].unit_lb
    best = None
    for p in products:
        desc = (p.get("description") or "").lower()
        if "Produce" not in (p.get("categories") or []):
            continue
        if not re.search(rule.include, desc) or re.search(rule.exclude, desc):
            continue
        if str(p.get("organicClaimName") or "").upper().startswith("ORGANIC"):
            continue
        for it in p.get("items") or []:
            price = shelf_price(it.get("price") or {})
            lbs = pack_pounds(it.get("size") or "")
            if not price or not lbs:
                continue
            loose = it.get("soldBy") == "WEIGHT"
            if loose and lbs != 1:
                continue                     # a by-weight item's price is per pound; anything else is unclear
            per_lb = price if loose else price / lbs
            # loose first, then the package closest to the item's usual size (a 1 lb clamshell, a 5 lb bag)
            rank = (0 if loose else 1, abs(math.log(lbs / rule.pack_lb)), lbs)
            if best is None or rank < best[0]:
                pack = "loose_lb" if loose else f"{lbs:g}lb"
                best = (rank, dict(price=round(per_lb * unit_lb, 4), pack=pack, product_id=p.get("productId"),
                                   description=p.get("description"), size=it.get("size"),
                                   regular=(it.get("price") or {}).get("regular"),
                                   promo=(it.get("price") or {}).get("promo")))
    return best[1] if best else None


def store_rows(client: Client, loc: dict, region: str, day: date, ids: dict[str, int], zip_code: str = "") -> list[dict]:
    """One store's shelf prices for every item Kroger can price, as price_observation rows."""
    lid = loc["locationId"]
    rows = []
    for slug in catalog.KROGER_MATCH:
        got = pick(slug, client.products(catalog.KROGER_MATCH[slug].term, lid))
        if not got:
            continue
        rows.append(dict(source=SOURCE, price_type="store_shelf", commodity_id=ids[slug],
                         region_code=region, obs_date=day, variant=f"{lid}|{got['pack']}",
                         price=got["price"],
                         raw={**got, "store": lid, "chain": loc.get("chain"), "store_name": loc.get("name"), "zip": zip_code,
                              "city": (loc.get("address") or {}).get("city"),
                              "state": (loc.get("address") or {}).get("state")}))
    return rows


def ingest(day: date | None = None) -> tuple[int, int]:
    """One day's shelf prices at the sampled stores: about 46 stores x 7 searches = 320 product calls a day;
    Kroger's free tier allows 10,000."""
    client = Client()
    day = day or local_today()
    with tx() as conn:
        ids = commodity_ids(conn)
    rows, seen = [], set()
    for zips in catalog.KROGER_ZIPS.values():
        for z in zips:
            for loc in client.stores(z, catalog.KROGER_STORES_PER_ZIP):
                lid = loc["locationId"]
                region = catalog.STATE_REGION.get((loc.get("address") or {}).get("state", ""))
                if lid in seen or not region:
                    continue
                seen.add(lid)
                rows += store_rows(client, loc, region, day, ids, z)
    log.info("kroger: %d stores, %d prices", len(seen), len(rows))
    with tx() as conn:
        return len(rows), upsert_prices(conn, rows)
