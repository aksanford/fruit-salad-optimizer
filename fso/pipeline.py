"""Orchestration: ingest everything, then refresh the predictions (evening run) or stop there (morning run)."""
import logging
from functools import partial
from datetime import date

from sqlalchemy import text

from fso import accuracy, model
from fso.config import local_today
from fso.db import tx
from fso.ingest import ams, bls, eia, kroger, macro, supply, terminal, weather
from fso.ingest.base import run_source

log = logging.getLogger("fso.pipeline")

SOURCES = {
    "bls_ap": bls.ingest_prices,
    "bls_cpi": bls.ingest_cpi,
    "bls_ppi": bls.ingest_ppi,
    "ams": ams.ingest,
    "ams_terminal": terminal.ingest,
    "open_meteo": weather.ingest,
    "eia": eia.ingest,
    "kroger": kroger.ingest,
    "ams_shipping_point": supply.ingest_shipping_point,
}
# Tested and not used by the model (docs/methodology.md, section 2), so the daily run skips them: every extra
# source is one more way for `fso daily --strict` to fail. `fso ingest --source <name>` still fetches them, and
# `fso backtest` re-tests them once they are in the database.
EXTRA_SOURCES = {
    "ams_movement": supply.ingest_movement,
    "ams_truck": supply.ingest_truck,
    "drought_monitor": macro.ingest_drought,
    "fred": macro.ingest_fx,
}


# A source can answer "ok" and still send nothing new (a report was renamed, or USDA paused it). These are the days
# after which its newest row is too old: about when the model stops using it (the as-of joins in features.py), or,
# for BLS prices, longer than any normal gap between monthly releases.
STALE_AFTER_DAYS = {"bls_ap": 75, "ams_3324": 21, "ams_terminal": 21, "kroger": 7,
                    "ams_shipping_point": 21, "open_meteo": 10, "eia": 21, "bls_cpi": 100}
STALE_REPEAT_DAYS = 7      # a source that stays quiet (e.g. a government shutdown) is reported weekly, not daily


def ingest_all(only: list[str] | None = None, full_ams: bool = False, ams_since: date | None = None) -> int:
    """Run the daily sources (or the named ones, which may include EXTRA_SOURCES). --full and --since apply to
    the USDA AMS reports, which can't tell by themselves that history is missing."""
    fns = {**SOURCES, **EXTRA_SOURCES}
    for name in ("ams", "ams_terminal", "ams_shipping_point", "ams_movement", "ams_truck"):
        if name in fns:
            fns[name] = partial(fns[name], full=full_ams, since=ams_since)
    names = only or list(SOURCES)
    return sum(run_source(name, fn) for name, fn in fns.items() if name in names)


def _has_prediction_for(day: date) -> bool:
    with tx() as conn:
        return bool(conn.execute(text("SELECT 1 FROM prediction WHERE target_date = :d LIMIT 1"), {"d": day}).first())


def _last_ingest_run_id() -> int:
    with tx() as conn:
        return conn.execute(text("SELECT coalesce(max(id), 0) FROM ingest_run")).scalar()


def _failed_sources(after_id: int) -> list[str]:
    with tx() as conn:
        return list(conn.execute(text("SELECT source FROM ingest_run WHERE id > :i AND status = 'failed' ORDER BY id"),
                                 {"i": after_id}).scalars())


def _lost_predictions(day: date) -> list[str]:
    """Items and regions that had a prediction on the last day before `day` with any, but have none for `day`.
    Reported once, on the day they drop out."""
    with tx() as conn:
        rows = conn.execute(text("""
            SELECT c.slug, p.region_code FROM prediction p JOIN commodity c ON c.id = p.commodity_id AND c.active
            WHERE p.target_date = (SELECT max(target_date) FROM prediction WHERE target_date < :d)
              AND NOT EXISTS (SELECT 1 FROM prediction t WHERE t.target_date = :d
                              AND t.commodity_id = p.commodity_id AND t.region_code = p.region_code)
            ORDER BY 1, 2"""), {"d": day}).all()
    by: dict[str, list[str]] = {}
    for slug, region in rows:
        by.setdefault(slug, []).append(region)
    return [f"{slug} ({', '.join(regions)})" for slug, regions in by.items()]


def stale_sources(newest: dict[str, date], today: date) -> list[str]:
    """Which sources' newest row is older than STALE_AFTER_DAYS. Only sources that have data are checked, so one
    skipped for lack of a key is not reported."""
    out = []
    for source, limit in STALE_AFTER_DAYS.items():
        over = (today - newest[source]).days - limit if source in newest else 0
        if over > 0 and (over - 1) % STALE_REPEAT_DAYS == 0:
            out.append(f"{source} (newest data {newest[source]})")
    return out


def _newest_by_source() -> dict[str, date]:
    with tx() as conn:
        return dict(conn.execute(text("""
            SELECT source, max(obs_date) FROM price_observation WHERE source = ANY(:s) GROUP BY 1
            UNION ALL
            SELECT source, max(obs_date) FROM covariate_observation WHERE source = ANY(:s) GROUP BY 1"""),
            {"s": list(STALE_AFTER_DAYS)}).all())


def _score_accuracy() -> tuple[list, list[str]]:
    """Score stored predictions against any BLS month that just came out. Drift is reported only for months
    scored for the first time, so a bad month warns once, on the day its BLS price lands."""
    try:
        new = accuracy.score_live()
        return new, (accuracy.drift(accuracy.load(), accuracy.expected_error(), new) if new else [])
    except Exception:  # never let scoring stop the predictions that were already written
        log.exception("accuracy scoring failed")
        return [], []


def daily(force_retrain: bool = False, collect_only: bool = False) -> dict:
    """The job the scheduler runs: ingest every source, then predict. Retrains when asked or when no model exists
    yet. collect_only (the morning run) stops after ingesting, so the database's history is read once a day, in
    the evening, when most of the day's reports are in; without a model yet it is ignored, so a new setup gets
    predictions from its first run.
    The result lists the sources that failed (not the ones skipped for lack of a key), so `fso daily --strict`
    can fail the GitHub Actions run. has_predictions_today is None for a run that only collects."""
    first_run = _last_ingest_run_id()
    changed = ingest_all()
    failed = _failed_sources(first_run)
    has_model = model.has_model()
    if collect_only and has_model and not force_retrain:
        result = {"rows_changed": changed, "retrained_model_run": None, "predictions_written": 0,
                  "failed_sources": failed, "has_predictions_today": None}
        log.info("daily run (collect only): %s", result)
        return result
    retrained = None
    if force_retrain or not has_model:
        try:
            retrained = model.train()
        except RuntimeError as e:  # no data yet (e.g. no API keys): keep the worker alive
            log.warning("training skipped: %s", e)
            return {"rows_changed": changed, "retrained_model_run": None, "predictions_written": 0,
                    "failed_sources": failed, "has_predictions_today": False}
    today = local_today()
    n = model.predict(today)
    scored, drift = _score_accuracy()
    result = {"rows_changed": changed, "retrained_model_run": retrained, "predictions_written": n,
              "failed_sources": failed, "has_predictions_today": _has_prediction_for(today),
              "lost_predictions": _lost_predictions(today), "stale_sources": stale_sources(_newest_by_source(), today),
              "newly_scored_months": scored, "accuracy_drift": drift}
    log.info("daily run: %s", result)
    return result
