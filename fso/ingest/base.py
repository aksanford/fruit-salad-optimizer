import logging
import re
import traceback
from collections.abc import Callable
from datetime import date

from sqlalchemy import text

from fso.db import tx

log = logging.getLogger("fso.ingest")


class SkipSource(Exception):
    """Raised when a source can't run for an expected reason (e.g. no API key configured)."""


def last_obs_date(table: str, source: str) -> date | None:
    with tx() as conn:
        return conn.execute(text(f"SELECT max(obs_date) FROM {table} WHERE source = :s"), {"s": source}).scalar()


def _redact(msg: str) -> str:
    """Error messages can contain request URLs with API keys in them (EIA puts the key in the query string)."""
    return re.sub(r"(api_key|registrationkey|key)=[^&\s'\"]+", r"\1=***", msg, flags=re.I)


def run_source(source: str, fn: Callable[[], tuple[int, int]]) -> int:
    """Run one ingester, recording the attempt in ingest_run. Returns rows changed (0 on failure)."""
    with tx() as conn:
        run_id = conn.execute(text("INSERT INTO ingest_run (source) VALUES (:s) RETURNING id"), {"s": source}).scalar()
    status, upserted, changed, msg = "ok", 0, 0, None
    try:
        upserted, changed = fn()
    except SkipSource as e:
        status, msg = "skipped", str(e)
        log.warning("%s skipped: %s", source, e)
    except Exception:  # one bad source must not stop the others
        status, msg = "failed", _redact(traceback.format_exc(limit=5))
        log.error("%s failed: %s", source, msg)
    with tx() as conn:
        conn.execute(text("""UPDATE ingest_run SET finished_at = now(), status = :st, rows_upserted = :u,
                             rows_changed = :c, message = :m WHERE id = :id"""),
                     dict(st=status, u=upserted, c=changed, m=msg, id=run_id))
    log.info("%s: %s, %d rows, %d changed", source, status, upserted, changed)
    return changed
