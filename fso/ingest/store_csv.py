"""Import shelf prices from a CSV: your own receipts, crowd-sourced checks, or a future retailer API/scraper.

Columns: date (YYYY-MM-DD), commodity (slug from catalog.py), region (US/NE/MW/S/W), price (in the
commodity's canonical unit), store (optional free text).
"""
import csv
from datetime import date
from pathlib import Path

from fso.db import commodity_ids, tx, upsert_prices


def ingest_file(path: Path) -> tuple[int, int]:
    with tx() as conn:
        ids = commodity_ids(conn)
        rows = []
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.append(dict(source="store_csv", price_type="store_shelf", commodity_id=ids[r["commodity"]],
                                 region_code=r["region"], obs_date=date.fromisoformat(r["date"]),
                                 variant=r.get("store", "") or "", price=float(r["price"]), raw=r))
        return len(rows), upsert_prices(conn, rows)
