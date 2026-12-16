import json
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from fso import catalog
from fso.config import settings

SCHEMA = Path(__file__).resolve().parent / "schema.sql"


@lru_cache
def engine() -> Engine:
    return create_engine(settings.database_url, pool_pre_ping=True)


@contextmanager
def tx():
    with engine().begin() as conn:
        yield conn


def init_db() -> None:
    """Create tables and sync regions/commodities from catalog.py."""
    with tx() as conn:
        conn.exec_driver_sql(SCHEMA.read_text())
        # parents first so the FK is satisfied
        for code, name, level, parent in sorted(catalog.REGIONS, key=lambda r: r[3] is not None):
            conn.execute(text("""
                INSERT INTO region (code, name, level, parent_code) VALUES (:c, :n, :l, :p)
                ON CONFLICT (code) DO UPDATE SET name = EXCLUDED.name, level = EXCLUDED.level,
                                                 parent_code = EXCLUDED.parent_code"""),
                         dict(c=code, n=name, l=level, p=parent))
        for c in catalog.COMMODITIES:
            conn.execute(text("""
                INSERT INTO commodity (slug, name, category, unit) VALUES (:s, :n, :c, :u)
                ON CONFLICT (slug) DO UPDATE SET name = EXCLUDED.name, category = EXCLUDED.category,
                                                 unit = EXCLUDED.unit"""),
                         dict(s=c.slug, n=c.name, c=c.category, u=c.unit))
        conn.execute(text("UPDATE commodity SET active = (slug = ANY(:s))"), {"s": list(catalog.COMMODITY_BY_SLUG)})


def commodity_ids(conn: Connection) -> dict[str, int]:
    return dict(conn.execute(text("SELECT slug, id FROM commodity")).all())


_PRICE_UPSERT = text("""
INSERT INTO price_observation
    (source, price_type, commodity_id, region_code, obs_date, variant, price, price_low, price_high, sample_n, raw)
VALUES (:source, :price_type, :commodity_id, :region_code, :obs_date, :variant, :price, :price_low, :price_high,
        :sample_n, CAST(:raw AS JSONB))
ON CONFLICT (source, price_type, commodity_id, region_code, obs_date, variant) DO UPDATE
SET price = EXCLUDED.price, price_low = EXCLUDED.price_low, price_high = EXCLUDED.price_high,
    sample_n = EXCLUDED.sample_n, raw = EXCLUDED.raw, ingested_at = now()
WHERE price_observation.price IS DISTINCT FROM EXCLUDED.price
RETURNING id
""")

_COV_UPSERT = text("""
INSERT INTO covariate_observation (series_code, region_code, obs_date, value, source)
VALUES (:series_code, :region_code, :obs_date, :value, :source)
ON CONFLICT (series_code, region_code, obs_date) DO UPDATE
SET value = EXCLUDED.value, source = EXCLUDED.source, ingested_at = now()
WHERE covariate_observation.value IS DISTINCT FROM EXCLUDED.value
RETURNING series_code
""")


def upsert_prices(conn: Connection, rows: list[dict]) -> int:
    """Upsert price rows; returns how many were new or changed."""
    changed = 0
    for r in rows:
        r = {"variant": "", "price_low": None, "price_high": None, "sample_n": None, **r}
        r["raw"] = json.dumps(r.get("raw")) if r.get("raw") is not None else None
        changed += len(conn.execute(_PRICE_UPSERT, r).all())
    return changed


def upsert_covariates(conn: Connection, rows: list[dict]) -> int:
    changed = 0
    for r in rows:
        changed += len(conn.execute(_COV_UPSERT, r).all())
    return changed
