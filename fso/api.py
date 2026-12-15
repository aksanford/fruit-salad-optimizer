"""Read-only HTTP API. Run with `uvicorn fso.api:app` (or `fso serve`)."""
from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import text

from fso.db import tx
from fso.model import rate_price

app = FastAPI(title="Fruit Salad Optimizer", version="0.1.0")


@app.get("/health")
def health():
    with tx() as conn:
        runs = conn.execute(text("""SELECT DISTINCT ON (source) source, status, finished_at, rows_changed
                                    FROM ingest_run ORDER BY source, id DESC""")).mappings().all()
    return {"ok": True, "last_ingest": [dict(r) for r in runs]}


@app.get("/commodities")
def commodities():
    with tx() as conn:
        return [dict(r) for r in conn.execute(text("SELECT slug, name, category, unit FROM commodity ORDER BY slug")).mappings()]


@app.get("/regions")
def regions():
    with tx() as conn:
        return [dict(r) for r in conn.execute(text(
            "SELECT code, name, level, parent_code FROM region ORDER BY level, code")).mappings()]


@app.get("/prices")
def prices(region: str = "US", commodity: str | None = None):
    """Today's fair-price bands. p50 is the fair price; p10-p90 is the normal range."""
    q = "SELECT * FROM latest_prediction WHERE region_code = :r"
    if commodity:
        q += " AND commodity = :c"
    with tx() as conn:
        return [dict(r) for r in conn.execute(text(q + " ORDER BY commodity"), {"r": region, "c": commodity}).mappings()]


@app.get("/check")
def check(commodity: str, price: float = Query(gt=0), region: str = "US"):
    """Is this shelf price a good deal? Price must be in the commodity's unit (see /commodities)."""
    with tx() as conn:
        row = conn.execute(text("SELECT * FROM latest_prediction WHERE commodity = :c AND region_code IN (:r, 'US') "
                                "ORDER BY (region_code = :r) DESC LIMIT 1"), {"c": commodity, "r": region}).mappings().first()
    if not row:
        raise HTTPException(404, f"no prediction for {commodity}")
    p10, p50, p90 = float(row["p10"]), float(row["p50"]), float(row["p90"])
    return {"commodity": commodity, "unit": row["unit"], "region": row["region_code"], "as_of": row["target_date"],
            "your_price": price, "fair_price": p50, "normal_range": [p10, p90], **rate_price(price, p10, p50, p90)}
