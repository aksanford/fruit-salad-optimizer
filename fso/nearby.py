"""Where is the shopper? Region and nearest Kroger-family stores from a ZIP code or the phone's location, and
live shelf prices for a store the daily job doesn't sample.

- Region from a ZIP code needs no API: the first three digits of a ZIP code fix the state (ZIP3_STATE).
- Stores come from Kroger's Locations API (needs KROGER_CLIENT_ID / KROGER_CLIENT_SECRET), which also gives the
  state for a location the ZIP table can't (coordinates). Kroger's banners (Ralphs, Fry's, King Soopers, Harris
  Teeter...) count too. Where none is near (most of New England), the region still comes from the ZIP code.
- Live prices: the same product search and item matching as the daily job (fso.ingest.kroger.store_rows), saved to
  price_observation so they also feed the shelf-price check. About 7 Kroger calls per store, once a day: later
  requests that day read the saved rows.
"""
import logging
import math
import threading
from datetime import date

from fso import catalog
from fso.config import local_today
from fso.db import commodity_ids, tx, upsert_prices
from fso.ingest import kroger
from fso.ingest.base import SkipSource

log = logging.getLogger("fso.nearby")
SEARCH_RADIUS_MILES = 50
MAX_STORES = 5

# First three digits of a ZIP code -> state (USPS ranges). Military (APO/FPO) and territories are left out.
_ZIP3_RANGES = [
    (10, 27, "MA"), (28, 29, "RI"), (30, 38, "NH"), (39, 49, "ME"), (50, 59, "VT"), (60, 69, "CT"), (70, 89, "NJ"),
    (100, 149, "NY"), (150, 196, "PA"), (197, 199, "DE"), (200, 205, "DC"), (206, 219, "MD"), (220, 246, "VA"),
    (247, 268, "WV"), (270, 289, "NC"), (290, 299, "SC"), (300, 319, "GA"), (320, 339, "FL"), (341, 342, "FL"),
    (344, 344, "FL"), (346, 347, "FL"), (349, 349, "FL"), (350, 369, "AL"), (370, 385, "TN"), (386, 397, "MS"),
    (398, 399, "GA"), (400, 427, "KY"), (430, 459, "OH"), (460, 479, "IN"), (480, 499, "MI"), (500, 528, "IA"),
    (530, 549, "WI"), (550, 567, "MN"), (569, 569, "DC"), (570, 577, "SD"), (580, 588, "ND"), (590, 599, "MT"),
    (600, 629, "IL"), (630, 658, "MO"), (660, 679, "KS"), (680, 693, "NE"), (700, 714, "LA"), (716, 729, "AR"),
    (730, 749, "OK"), (750, 799, "TX"), (800, 816, "CO"), (820, 831, "WY"), (832, 838, "ID"), (840, 847, "UT"),
    (850, 865, "AZ"), (870, 884, "NM"), (885, 885, "TX"), (889, 898, "NV"), (900, 961, "CA"), (967, 968, "HI"),
    (970, 979, "OR"), (980, 994, "WA"), (995, 999, "AK"),
]


def zip_state(zip_code: str) -> str | None:
    z = (zip_code or "").strip()[:5]
    if len(z) != 5 or not z.isdigit():
        return None
    p = int(z[:3])
    return next((st for lo, hi, st in _ZIP3_RANGES if lo <= p <= hi), None)


def miles(a: tuple[float, float], b: tuple[float, float]) -> float:
    (la1, lo1), (la2, lo2) = (tuple(map(math.radians, x)) for x in (a, b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def _store(loc: dict, origin: tuple[float, float] | None) -> dict:
    addr = loc.get("address") or {}
    geo = loc.get("geolocation") or {}
    state = addr.get("state")
    out = {"id": f"kroger:{loc['locationId']}", "name": loc.get("name") or (loc.get("chain") or "Kroger").title(),
           "chain": loc.get("chain"), "address": addr.get("addressLine1"), "city": addr.get("city"), "state": state,
           "zip": addr.get("zipCode"), "region": catalog.STATE_REGION.get(state or "")}
    if origin and geo.get("latitude") is not None and geo.get("longitude") is not None:
        out["distance_miles"] = round(miles(origin, (float(geo["latitude"]), float(geo["longitude"]))), 1)
    return out


def _client() -> kroger.Client | None:
    try:
        return kroger.Client()
    except SkipSource:
        return None


def nearby(zip_code: str | None = None, lat: float | None = None, lon: float | None = None) -> dict:
    """Region and the nearest Kroger-family stores for a ZIP code or a point."""
    origin = (lat, lon) if lat is not None and lon is not None else None
    state = zip_state(zip_code) if zip_code else None
    out = {"region": catalog.STATE_REGION.get(state or ""), "state": state, "stores": [], "note": None}
    client = _client()
    if client is None:
        out["note"] = "Kroger API keys aren't set on the server, so nearby stores can't be looked up."
    else:
        try:
            locs = client.stores(zip_code, MAX_STORES, lat_lon=origin, radius_miles=SEARCH_RADIUS_MILES)
        except Exception as e:   # a Kroger outage must not break the page
            log.warning("kroger locations failed: %s", e)
            locs = []
            out["note"] = "Kroger's store finder didn't answer. Try again in a minute."
        out["stores"] = [s for s in (_store(loc, origin) for loc in locs) if s["region"]]
        if origin:
            out["stores"].sort(key=lambda s: s.get("distance_miles", 1e9))
        if not out["stores"] and not out["note"]:
            out["note"] = f"No Kroger-family store within {SEARCH_RADIUS_MILES} miles. Type the prices you see instead."
    if out["region"] is None and out["stores"]:
        out["region"], out["state"] = out["stores"][0]["region"], out["stores"][0]["state"]
    if out["region"] is None and not out["note"]:
        out["note"] = "Couldn't tell the region from that location."
    return out


_lock = threading.Lock()


def fetch_live(location_id: str, day: date | None = None) -> int:
    """Price one Kroger store now and save the prices. Returns the number of items priced (0 if Kroger can't)."""
    client = _client()
    if client is None:
        return 0
    day = day or local_today()
    with _lock:              # two taps on the same store shouldn't double the API calls
        from fso.stores import store_prices
        have = store_prices(f"kroger:{location_id}")
        if have and have["as_of"] >= day:
            return len(have["prices"])
        try:
            loc = client.location(location_id)
        except Exception as e:
            log.warning("kroger location %s failed: %s", location_id, e)
            return 0
        region = catalog.STATE_REGION.get(((loc or {}).get("address") or {}).get("state", ""))
        if not loc or not region:
            return 0
        with tx() as conn:
            ids = commodity_ids(conn)
        rows = kroger.store_rows(client, loc, region, day, ids)
        if rows:
            with tx() as conn:
                upsert_prices(conn, rows)
        log.info("kroger live: store %s, %d prices", location_id, len(rows))
        return len(rows)
