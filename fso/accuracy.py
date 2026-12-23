"""Prediction accuracy over time (`fso accuracy`, GET /accuracy, the web page's "How accurate is this?").

BLS publishes each month's average price about two weeks after the month ends. Every day the app stores a fair
price (p50) and a band (p10-p90) for that day. Once a month's BLS price is out, the month's daily predictions are
averaged (BLS is a monthly average too) and compared with it:

- error: |p50 - actual| / actual
- naive error: the same for last month's BLS price, which is what you would know without the model. The model
  earns its keep only while its error is below this one.
- in band: whether the actual price landed inside p10-p90. That band is meant to catch it 80% of the time.

Only predictions made before the month's BLS price was known count (anchor date before the month), so a score is
never flattered by hindsight.

Two kinds of score are kept in prediction_score:
- live: the predictions the app really showed. The first one arrives once a full month of stored predictions
  has its BLS price.
- replay: for each recent month, a model trained only on data from before that month predicts it, with the same
  inputs it would have had then. That gives a history to compare live scores with from day one. It is how the
  model would have done, not what the app showed, and the page labels it so.

Drift is flagged when a newly scored live month is worse than expected (see DRIFT rules below), and
`fso daily --strict` then fails the GitHub Actions run, which emails you.
"""
import logging
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso import features as F
from fso.db import tx

log = logging.getLogger("fso.accuracy")

# Drift rules, applied to each newly scored live month (all items and regions with a BLS price pooled):
DRIFT_ERROR_FACTOR = 1.5     # error more than 1.5x what the model's own holdout test expects
MIN_BAND_COVERAGE = 0.6      # actual inside p10-p90 less than 60% of the time over the last 3 months (target 80%)
COVERAGE_MONTHS = 3
NAIVE_STREAK = 3             # an item worse than "last month's price" this many months in a row
REPLAY_MONTHS = 12
HISTORY_MONTHS = 13          # how many months the page and `fso accuracy` show

_UPSERT = text("""
INSERT INTO prediction_score (kind, commodity_id, region_code, month, actual, p10, p50, p90, naive,
                              n_predictions, model_run_id)
VALUES (:kind, :commodity_id, :region_code, :month, :actual, :p10, :p50, :p90, :naive, :n_predictions, :model_run_id)
ON CONFLICT (kind, commodity_id, region_code, month) DO UPDATE
SET actual = EXCLUDED.actual, p10 = EXCLUDED.p10, p50 = EXCLUDED.p50, p90 = EXCLUDED.p90, naive = EXCLUDED.naive,
    n_predictions = EXCLUDED.n_predictions, model_run_id = EXCLUDED.model_run_id, scored_at = now()
RETURNING (xmax = 0) AS inserted, month
""")


def _actuals() -> pd.DataFrame:
    """BLS (or demo) monthly average prices, with the month before's price as the naive forecast. Loads only those
    rows: this runs every day, and the hosted database limits how much can be downloaded a month."""
    with tx() as conn:
        prices = pd.read_sql(text("""SELECT po.source, po.price_type, po.commodity_id, po.region_code, po.obs_date,
                                            po.price::float AS price
                                     FROM price_observation po JOIN commodity c ON c.id = po.commodity_id
                                     WHERE po.price_type = 'retail_avg' AND c.slug = ANY(:slugs)"""),
                             conn, params={"slugs": list(catalog.COMMODITY_BY_SLUG)}, parse_dates=["obs_date"])
    r = F.retail_series(prices)
    r = r[r.region_code.isin(catalog.PREDICTION_REGIONS)].copy()
    g = r.groupby(["commodity_id", "region_code"])
    prev_date, prev_price = g.obs_date.shift(1), g.price.shift(1)
    # "last month's price" only if it really is about a month old (BLS sometimes skips a month)
    r["naive"] = prev_price.where((r.obs_date - prev_date).dt.days <= 45)
    r["month"] = r.obs_date.dt.to_period("M").dt.to_timestamp()
    return r.rename(columns={"price": "actual"})


def score_frame(preds: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Average each month's daily predictions and pair them with that month's BLS price.

    preds: commodity_id, region_code, target_date, anchor_date, p10, p50, p90, model_run_id.
    actuals: commodity_id, region_code, obs_date, month, actual, naive (from _actuals)."""
    cols = ["commodity_id", "region_code", "month", "actual", "p10", "p50", "p90", "naive", "n_predictions",
            "model_run_id"]
    if preds.empty or actuals.empty:
        return pd.DataFrame(columns=cols)
    p = preds.assign(month=pd.to_datetime(preds.target_date).dt.to_period("M").dt.to_timestamp())
    m = p.merge(actuals, on=["commodity_id", "region_code", "month"])
    m = m[pd.to_datetime(m.anchor_date) < m.obs_date]  # made before this month's BLS price was known
    if m.empty:
        return pd.DataFrame(columns=cols)
    out = (m.groupby(["commodity_id", "region_code", "month"], as_index=False)
            .agg(actual=("actual", "first"), naive=("naive", "first"), p10=("p10", "mean"), p50=("p50", "mean"),
                 p90=("p90", "mean"), n_predictions=("p50", "size"), model_run_id=("model_run_id", "max")))
    return out[cols]


def _write(kind: str, scored: pd.DataFrame) -> list[date]:
    """Upsert scores; returns the months that were scored for the first time."""
    new = set()
    opt = lambda v: None if v is None or pd.isna(v) else round(float(v), 4)
    with tx() as conn:
        for r in scored.itertuples():
            row = conn.execute(_UPSERT, dict(
                kind=kind, commodity_id=int(r.commodity_id), region_code=r.region_code,
                month=pd.Timestamp(r.month).date(), actual=opt(r.actual), p10=opt(r.p10), p50=opt(r.p50),
                p90=opt(r.p90), naive=opt(r.naive), n_predictions=int(r.n_predictions),
                model_run_id=None if pd.isna(r.model_run_id) else int(r.model_run_id))).first()
            if row.inserted:
                new.add(row.month)
    return sorted(new)


def score_live() -> list[date]:
    """Score every month whose BLS price is out against the predictions stored for it. Cheap: run it daily.
    "Older data" predictions are left out: they are known to be less certain, and have no price from last month to
    compare with, so they would look like drift. Each retrain scores them apart (`older_data` in its metrics).
    Returns the months scored for the first time (a BLS release just landed)."""
    with tx() as conn:
        preds = pd.read_sql(text("""SELECT commodity_id, region_code, target_date, anchor_date, p10::float AS p10,
                                           p50::float AS p50, p90::float AS p90, model_run_id
                                    FROM prediction WHERE scaled_from IS NULL AND anchor_date IS NOT NULL
                                      AND target_date - anchor_date <= :age"""),
                            conn, params={"age": F.MAX_ANCHOR_AGE_DAYS}, parse_dates=["target_date", "anchor_date"])
    return _write("live", score_frame(preds, _actuals()))


def replay(months: int = REPLAY_MONTHS) -> int:
    """For each of the last `months` BLS months, train on data from before it and predict it, as the model would
    have then (about a minute per 12 months). Run after a retrain; returns rows written."""
    from fso import model as M
    frames = F.load_frames()
    df = F.training_rows(frames)
    if df.empty:
        return 0
    # The test row for a month is the one anchored on the month before (the newest BLS price at mid-month).
    # Training keeps every anchor gap, as `fso train` does.
    latest = df.sort_values("anchor_date").groupby(["commodity_id", "region_code", "target_date"]).tail(1)
    targets = sorted(df.target_date.unique())[-months:]
    if not targets:
        return 0
    # Band width: calibrated once, on the 6 months just before the replay, by a model that never saw them, so
    # band coverage in the replay is a fair test (the same split `fso train` uses for its own band).
    first = pd.Timestamp(targets[0])
    cal_start = first - pd.DateOffset(months=6)
    cal_train, cal = df[df.target_date < cal_start], df[(df.target_date >= cal_start) & (df.target_date < first)]
    scale = 1.0
    if len(cal_train) >= 50 and not cal.empty:
        b = M._fit(cal_train)
        scale = M._calibrate(b.predict_log_ratio(cal), np.log(cal.price / cal.anchor_price).to_numpy())
    rows = []
    for t in targets:
        train, test = df[df.target_date < t], latest[latest.target_date == t]
        if len(train) < 50 or test.empty:
            continue
        b = M._fit(train)
        b.band_scale = scale
        band = np.exp(b.predict_log_ratio(test)) * test.anchor_price.to_numpy()[:, None]
        rows.append(test[["commodity_id", "region_code", "target_date", "anchor_date"]]
                    .assign(p10=band[:, 0], p50=band[:, 1], p90=band[:, 2], model_run_id=np.nan))
        log.info("replayed %s: %d rows", pd.Timestamp(t).date(), len(test))
    if not rows:
        return 0
    scored = score_frame(pd.concat(rows), _actuals())
    _write("replay", scored)
    return len(scored)


def load(months: int = HISTORY_MONTHS) -> pd.DataFrame:
    with tx() as conn:
        return pd.read_sql(text("""
            SELECT s.kind, c.slug AS commodity, c.name, s.region_code, s.month, s.actual::float AS actual,
                   s.p10::float AS p10, s.p50::float AS p50, s.p90::float AS p90, s.naive::float AS naive,
                   s.n_predictions, s.first_scored_at
            FROM prediction_score s JOIN commodity c ON c.id = s.commodity_id
            WHERE c.active AND s.month >= date_trunc('month', current_date) - make_interval(months => :m)
            ORDER BY s.month, c.slug, s.region_code"""), conn, params={"m": months}, parse_dates=["month"])


def expected_error() -> float | None:
    """The p50 error the latest model's own holdout test measured: what "normal" accuracy looks like."""
    with tx() as conn:
        v = conn.execute(text("SELECT metrics->>'mape_p50' FROM model_run WHERE metrics ? 'mape_p50' "
                              "ORDER BY id DESC LIMIT 1")).scalar()
    return float(v) if v is not None else None


def _with_errors(s: pd.DataFrame) -> pd.DataFrame:
    return s.assign(err=(s.p50 - s.actual).abs() / s.actual, naive_err=(s.naive - s.actual).abs() / s.actual,
                    inside=(s.actual >= s.p10) & (s.actual <= s.p90))


def monthly(s: pd.DataFrame) -> pd.DataFrame:
    """One row per kind and month: items scored, mean error, naive error, share inside the band."""
    if s.empty:
        return pd.DataFrame(columns=["kind", "month", "scored", "error", "naive_error", "in_band"])
    e = _with_errors(s)
    return (e.groupby(["kind", "month"], as_index=False)
             .agg(scored=("err", "size"), error=("err", "mean"), naive_error=("naive_err", "mean"),
                  in_band=("inside", "mean")))


def by_item(s: pd.DataFrame, months: int = 6) -> pd.DataFrame:
    """Per item and region over the last `months` scored months, live scores where there are any, else replay."""
    if s.empty:
        return pd.DataFrame(columns=["commodity", "name", "region_code", "kind", "months", "error", "naive_error",
                                     "in_band", "last_month"])
    kind = "live" if (s.kind == "live").any() else "replay"
    e = _with_errors(s[s.kind == kind])
    recent = sorted(e.month.unique())[-months:]
    e = e[e.month.isin(recent)]
    out = (e.groupby(["commodity", "name", "region_code"], as_index=False)
            .agg(months=("err", "size"), error=("err", "mean"), naive_error=("naive_err", "mean"),
                 in_band=("inside", "mean"), last_month=("month", "max")))
    return out.assign(kind=kind).sort_values(["name", "region_code"])


def drift(s: pd.DataFrame, expected: float | None, months: list | None = None) -> list[str]:
    """Plain-language problems with the live scores. With `months`, only those months are checked for the error
    rule (the daily run passes the months a BLS release just scored, so one bad month warns once)."""
    live = s[s.kind == "live"]
    if live.empty:
        return []
    out = []
    m = monthly(live)
    check = m if months is None else m[m.month.isin(pd.to_datetime(list(months)))]
    for r in check.itertuples():
        label = pd.Timestamp(r.month).strftime("%B %Y")
        if expected and r.error > DRIFT_ERROR_FACTOR * expected:
            out.append(f"{label}: fair prices were off by {r.error:.1%} on average, more than {DRIFT_ERROR_FACTOR}x "
                       f"the {expected:.1%} the model's own test expects")
        if pd.notna(r.naive_error) and r.error > r.naive_error:
            out.append(f"{label}: the model ({r.error:.1%} off) did worse than just using last month's BLS price "
                       f"({r.naive_error:.1%} off)")
    e = _with_errors(live)
    recent = sorted(e.month.unique())[-COVERAGE_MONTHS:]
    cov = e[e.month.isin(recent)].inside.mean()
    if len(recent) == COVERAGE_MONTHS and cov < MIN_BAND_COVERAGE:
        out.append(f"over the last {COVERAGE_MONTHS} months the real price landed inside the predicted range only "
                   f"{cov:.0%} of the time (it should be about 80%)")
    for (name, region), g in e.sort_values("month").groupby(["name", "region_code"]):
        tail = g.tail(NAIVE_STREAK)
        if len(tail) == NAIVE_STREAK and (tail.err > tail.naive_err).all():
            out.append(f"{name} ({region}): worse than last month's BLS price {NAIVE_STREAK} months in a row")
    return out


def summary() -> dict:
    """What GET /accuracy and the web page show."""
    s = load()
    expected = expected_error()
    rnd = lambda v, nd=4: None if v is None or pd.isna(v) else round(float(v), nd)
    mon = monthly(s)
    items = by_item(s)
    return {
        "expected_error": rnd(expected),
        "has_live": bool((s.kind == "live").any()),
        "months": [{"kind": r.kind, "month": pd.Timestamp(r.month).date(), "scored": int(r.scored),
                    "error": rnd(r.error), "naive_error": rnd(r.naive_error), "in_band": rnd(r.in_band, 3)}
                   for r in mon.sort_values(["month", "kind"], ascending=[False, True]).itertuples()],
        "items": [{"commodity": r.commodity, "name": r.name, "region": r.region_code, "kind": r.kind,
                   "months": int(r.months), "error": rnd(r.error), "naive_error": rnd(r.naive_error),
                   "in_band": rnd(r.in_band, 3), "last_month": pd.Timestamp(r.last_month).date()}
                  for r in items.itertuples()],
        "drift": drift(s, expected),
    }


def report() -> str:
    """Text version of summary(), for `fso accuracy` and the GitHub Actions summary page."""
    s = load()
    expected = expected_error()
    if s.empty:
        return ("No scores yet. Live scores start once a full month of stored predictions has its BLS price "
                "(BLS publishes a month about two weeks after it ends). `fso accuracy --replay 12` fills in how "
                "the model would have done over the last 12 months.")
    out = ["== Fair price (p50) vs. the BLS average, by month. error = mean |p50 - BLS| / BLS; naive = last "
           "month's BLS price; in band = share inside p10-p90 (target 80%)"]
    if expected:
        out.append(f"   expected error (latest model's holdout test): {expected:.1%}")
    m = monthly(s).sort_values(["month", "kind"])
    out.append(m.assign(month=m.month.dt.strftime("%Y-%m")).to_string(
        index=False, formatters={"error": "{:.1%}".format, "naive_error": "{:.1%}".format,
                                 "in_band": "{:.0%}".format}))
    it = by_item(s)
    out.append(f"\n== By item, last 6 scored months ({it.kind.iloc[0] if len(it) else ''})")
    out.append(it.drop(columns=["commodity", "kind"]).to_string(
        index=False, formatters={"error": "{:.1%}".format, "naive_error": "{:.1%}".format,
                                 "in_band": "{:.0%}".format}))
    problems = drift(s, expected)
    out.append("\n== Drift: " + ("none" if not problems else "\n  - " + "\n  - ".join(problems)))
    return "\n".join(out)
