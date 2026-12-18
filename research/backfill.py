"""Backfill (first run) or update the candidate sources, offices in parallel, then print what came in."""
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from sqlalchemy import text

from fso import catalog
from fso.db import tx
from fso.ingest import macro, supply
from fso.ingest.base import run_source

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def have(source):
    with tx() as conn:
        return conn.execute(text("SELECT max(obs_date) FROM covariate_observation WHERE source=:s"), {"s": source}).scalar()


def sp_office(office, slugs):
    last = have("ams_shipping_point")
    start = date.today() - timedelta(days=365 * 10) if last is None else last - timedelta(days=21)
    jobs = [(s, lambda rows, o=office: supply.parse_shipping_point(rows, o)) for s in slugs]
    return supply._run("ams_shipping_point", jobs, 26, False, start)


tasks = {f"sp_{o}": (lambda o=o, s=s: sp_office(o, s)) for o, s in catalog.SHIPPING_POINT_REPORTS.items()}
with tx() as conn:   # first run only had imports: backfill domestic shipments once
    dom = conn.execute(text("SELECT count(*) FROM covariate_observation WHERE series_code LIKE 'MOVE_DOM:%'")).scalar()
tasks["movement"] = lambda: supply.ingest_movement(full=dom < 1000)
tasks["truck"] = lambda: supply.ingest_truck(full=have("ams_truck") is None)
tasks["drought"] = macro.ingest_drought
tasks["fx"] = macro.ingest_fx
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda kv: run_source(*kv), tasks.items()))

with tx() as conn:
    for r in conn.execute(text("""
        SELECT split_part(series_code, ':', 1) AS kind, split_part(series_code, ':', 2) AS item,
               count(DISTINCT series_code) AS series, count(*) AS n, min(obs_date), max(obs_date)
        FROM covariate_observation
        WHERE source IN ('ams_shipping_point','ams_movement','ams_truck','drought_monitor','fred','bls_ppi')
        GROUP BY 1, 2 ORDER BY 1, 2""")):
        print("COVERAGE", *r)
    for r in conn.execute(text("""SELECT source, status, rows_upserted, left(message, 300) FROM ingest_run
                                  ORDER BY id DESC LIMIT 20""")):
        print("RUN", *r)
