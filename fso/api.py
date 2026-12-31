"""Read-only HTTP API and the web page at /. Run with `uvicorn fso.api:app` (or `fso serve`)."""
import base64
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import text

from fso import best_buys as BB
from fso import rise_watch as RW
from fso import stores as ST
from fso.config import local_today, settings
from fso.db import tx
from fso.model import rate_price

app = FastAPI(title="Fruit Salad Optimizer", version="0.4.0")
WEB = Path(__file__).resolve().parent / "web"

# Paths that never ask for the password: the host's health check, and files a phone fetches without credentials
# when it adds the page to its home screen.
OPEN_PATHS = {"/ping", "/manifest.webmanifest", "/icon.svg"}


def _password_ok(header: str | None, password: str) -> bool:
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        _, _, given = base64.b64decode(header[6:]).decode().partition(":")
    except ValueError:
        return False
    return secrets.compare_digest(given.encode(), password.encode())


@app.middleware("http")
async def require_password(request: Request, call_next):
    """When APP_PASSWORD is set (on a public host), every page and endpoint asks for it once per browser."""
    password = settings.app_password
    if password and request.url.path not in OPEN_PATHS \
            and not _password_ok(request.headers.get("authorization"), password):
        return Response("Password required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Fruit Salad Optimizer", charset="UTF-8"'})
    return await call_next(request)


@app.get("/ping", include_in_schema=False)
def ping():
    """For the host's health check: answers without touching the database, so it doesn't keep Neon awake."""
    return {"ok": True}


@app.get("/", include_in_schema=False)
def index():
    """The web page: pick a region and a store (or type shelf prices), see verdicts and the top 5 buys."""
    return FileResponse(WEB / "index.html")


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    """Lets a phone add the page to its home screen as an app."""
    return FileResponse(WEB / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/icon.svg", include_in_schema=False)
def icon():
    return FileResponse(WEB / "icon.svg", media_type="image/svg+xml")


@app.get("/health")
def health():
    with tx() as conn:
        runs = conn.execute(text("""SELECT DISTINCT ON (source) source, status, finished_at, rows_changed
                                    FROM ingest_run ORDER BY source, id DESC""")).mappings().all()
    return {"ok": True, "last_ingest": [dict(r) for r in runs]}


@app.get("/commodities")
def commodities():
    with tx() as conn:
        return [dict(r) for r in conn.execute(text("SELECT slug, name, category, unit FROM commodity WHERE active ORDER BY slug")).mappings()]


@app.get("/regions")
def regions():
    with tx() as conn:
        return [dict(r) for r in conn.execute(text(
            "SELECT code, name, level, parent_code FROM region ORDER BY level, code")).mappings()]


MAX_PREDICTION_AGE_DAYS = 7  # older predictions mean the item has no current data; don't serve them


@app.get("/prices")
def prices(region: str = "US", commodity: str | None = None):
    """Today's prices. p50 is the fair (average) price, p10-p90 is how sure we are about that average,
    store_low-store_high is the range a single store's price normally falls in."""
    q = f"SELECT * FROM latest_prediction WHERE region_code = :r AND target_date >= current_date - {MAX_PREDICTION_AGE_DAYS}"
    if commodity:
        q += " AND commodity = :c"
    with tx() as conn:
        return [dict(r) for r in conn.execute(text(q + " ORDER BY commodity"), {"r": region, "c": commodity}).mappings()]


@app.get("/check")
def check(commodity: str, price: float = Query(gt=0), region: str = "US"):
    """Is this shelf price a good deal? Price must be in the commodity's unit (see /commodities).

    Answers both questions: is this store overcharging (verdict, store_percentile), and is the item pricey
    right now compared with its usual price for the time of year (usual_verdict, usual_percentile)."""
    row = BB.latest_rows(region).get(commodity)
    if not row:
        raise HTTPException(404, f"no current prediction for {commodity} (see `fso diagnose` for data gaps)")
    p10, p50, p90 = row["p10"], row["p50"], row["p90"]
    low, high = BB.normal_range(row)
    return {"commodity": commodity, "unit": row["unit"], "region": row["region_code"], "as_of": row["target_date"],
            "based_on_bls_month": row["anchor_date"], "your_price": price, "fair_price": p50,
            "normal_range": [low, high], "fair_price_uncertainty": [p10, p90], **rate_price(price, low, p50, high),
            **{k: v for k, v in BB.assess(row, price).items() if k not in (
                "commodity", "name", "category", "unit", "region", "fair_price", "your_price", "verdict",
                "store_percentile", "vs_fair_price_pct")}}


class ShelfPrices(BaseModel):
    prices: dict[str, float] = Field(description="commodity slug -> shelf price in its unit (see /commodities)")
    region: str = "US"
    top: int = Field(5, ge=1)
    category: str | None = Field(None, description="'fruit' or 'vegetable' to rank only those")


@app.post("/best-buys")
def best_buys(body: ShelfPrices):
    """The fruit salad optimizer: rank the items you priced at one store, best value first."""
    if any(p <= 0 for p in body.prices.values()):
        raise HTTPException(422, "prices must be positive")
    return BB.rank(BB.latest_rows(body.region), body.prices, body.top, body.category)


@app.get("/best-buys")
def best_buys_season(region: str = "US", top: int = Query(5, ge=1), category: str | None = None):
    """Without shelf prices: which items are cheapest compared with their usual price for the time of year."""
    return BB.rank(BB.latest_rows(region), None, top, category)


@app.get("/items")
def items(region: str = "US"):
    """Every item with a current prediction: fair price, the normal range of store prices, and how today's fair
    price compares with the item's usual price for the time of year. What the web page shows before you enter
    any shelf prices. as_of is the day the prediction was made for and age_days how long ago that was, by the same
    calendar that dates predictions (settings.timezone): 0 = today's, 1 = today's evening run hasn't predicted yet."""
    out = []
    today = local_today()
    rise = RW.signals()
    for row in BB.latest_rows(region).values():
        low, high = BB.normal_range(row)
        out.append({**BB.assess(row, None), "normal_range": [round(low, 2), round(high, 2)],
                    "as_of": row["target_date"], "age_days": max(0, (today - row["target_date"]).days),
                    "based_on_bls_month": row["anchor_date"],
                    "price_rise": rise.get(row["commodity"])})
    return sorted(out, key=lambda i: (i["category"], i["name"]))


@app.get("/history")
def price_history(commodity: str, region: str = "US"):
    """The last 24 months of BLS average prices for one item, each with the range that was usual for that time of
    year, plus today's fair price. `price` is null for months BLS skipped. `region` says whose prices these are:
    'US' when BLS has no current price of its own for the region you asked for."""
    from fso import history as H
    got = H.history(commodity, region)
    if not got:
        raise HTTPException(404, f"no current prediction for {commodity}")
    return got


@app.get("/accuracy")
def accuracy():
    """How accurate the fair price has been: each month's predictions against the BLS average once it is out.
    error is the mean |fair price - BLS| / BLS; naive_error is the same for last month's BLS price (no model);
    in_band is the share of actual prices inside p10-p90 (target 0.8). kind 'live' = what the app showed,
    'replay' = a model trained only on earlier data, re-run on that month."""
    from fso import accuracy as A
    return A.summary()


@app.get("/stores")
def stores(region: str | None = None):
    """Stores with shelf prices from the last two weeks (Kroger's API, or your own CSV imports)."""
    return ST.list_stores(region)


@app.get("/nearby")
def nearby(zip: str | None = Query(None, pattern=r"^\d{5}$"), lat: float | None = Query(None, ge=-90, le=90),
           lon: float | None = Query(None, ge=-180, le=180)):
    """Your region and the nearest Kroger-family stores, from a ZIP code or a location (lat and lon)."""
    from fso.nearby import nearby as _nearby
    if not zip and (lat is None or lon is None):
        raise HTTPException(422, "give zip, or lat and lon")
    return _nearby(zip, lat, lon)


@app.get("/stores/{store_id:path}/prices")
def store_prices(store_id: str, live: bool = True):
    """The newest shelf price of each item at one store, ready to send to POST /best-buys. For a Kroger store
    without prices from today, `live` prices it now through Kroger's API (when the server has Kroger keys)."""
    if live and store_id.startswith("kroger:"):
        from fso.nearby import fetch_live
        fetch_live(store_id.partition(":")[2])
    got = ST.store_prices(store_id)
    if not got:
        raise HTTPException(404, f"no recent shelf prices for store {store_id}")
    return got


class Report(BaseModel):
    store: str = Field(min_length=2, max_length=80, description="the store's name as the shopper typed it")
    region: str = Field(description="census region: NE, MW, S or W")
    zip: str | None = Field(None, pattern=r"^\d{5}$")
    prices: dict[str, float] = Field(description="commodity slug -> shelf price in its unit")


@app.post("/reports")
def report_prices(body: Report):
    """Save shelf prices a shopper saw at a store. They are shown as user-reported and unconfirmed, and never
    feed the model."""
    from fso import reports as RP
    if body.region not in ("NE", "MW", "S", "W"):
        raise HTTPException(422, "pick your region (Northeast, Midwest, South or West) first")
    if not body.prices or any(p <= 0 for p in body.prices.values()):
        raise HTTPException(422, "prices must be positive")
    fair = {slug: row["p50"] for slug, row in BB.latest_rows(body.region).items()}
    return RP.save(body.store, body.region, body.prices, fair, body.zip)


@app.get("/reports")
def reported_prices(region: str = "US"):
    """Shelf prices shoppers reported in the last two weeks, newest first, up to 3 stores per item.
    User-reported and unconfirmed."""
    from fso import reports as RP
    return RP.recent(region)
