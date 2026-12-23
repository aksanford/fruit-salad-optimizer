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


_TABLES = ("price_observation", "covariate_observation", "prediction", "prediction_score", "model_run", "ingest_run", "commodity", "region")


def info() -> str:
    """Connection check plus sizes, for `fso db-info`. The password in the URL is never printed."""
    url = engine().url
    lines = [f"connected to {url.host or 'local socket'} / {url.database} as {url.username}"]
    with tx() as conn:
        lines.append(conn.execute(text("SELECT version()")).scalar().split(" on ")[0])
        size = conn.execute(text("SELECT pg_database_size(current_database())")).scalar()
        lines.append(f"database size: {size / 2**20:.0f} MB")
        present = set(conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")).scalars())
        for t in _TABLES:
            if t not in present:
                lines.append(f"  {t:<22} (missing: run `fso init-db`)")
                continue
            n = conn.execute(text(f"SELECT count(*) FROM {t}")).scalar()
            mb = conn.execute(text("SELECT pg_total_relation_size(CAST(:t AS regclass))"), {"t": t}).scalar() / 2**20
            lines.append(f"  {t:<22} {n:>10,} rows {mb:>8.1f} MB")
        if "model_run" in present:
            kept = conn.execute(text("SELECT count(*) FROM model_run WHERE artifact IS NOT NULL")).scalar()
            lines.append(f"saved model files: {kept} (`fso prune` keeps the newest few)")
    return "\n".join(lines)


def prune_models(keep: int) -> int:
    """Null out the pickled artifact of every model_run but the newest `keep`. Returns how many were cleared."""
    keep = max(keep, 1)  # never remove the model that predict() uses
    with tx() as conn:
        return conn.execute(text("""UPDATE model_run SET artifact = NULL WHERE artifact IS NOT NULL AND id NOT IN
                                    (SELECT id FROM model_run ORDER BY id DESC LIMIT :k)"""), {"k": keep}).rowcount
