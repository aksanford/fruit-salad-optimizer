"""Scoring stored predictions against BLS months, and the drift rules (no database needed)."""
import pandas as pd

from fso import accuracy as A


def _actuals(rows):
    df = pd.DataFrame(rows, columns=["commodity_id", "region_code", "obs_date", "actual", "naive"])
    df["obs_date"] = pd.to_datetime(df.obs_date)
    return df.assign(month=df.obs_date.dt.to_period("M").dt.to_timestamp())


def _preds(rows):
    df = pd.DataFrame(rows, columns=["commodity_id", "region_code", "target_date", "anchor_date", "p10", "p50", "p90"])
    return df.assign(target_date=pd.to_datetime(df.target_date), anchor_date=pd.to_datetime(df.anchor_date),
                     model_run_id=3)


def test_month_of_daily_predictions_is_averaged_and_hindsight_is_dropped():
    actuals = _actuals([(1, "US", "2026-11-15", 0.66, 0.62)])
    preds = _preds([(1, "US", "2026-11-03", "2026-10-15", 0.60, 0.64, 0.68),
                    (1, "US", "2026-11-20", "2026-10-15", 0.62, 0.66, 0.70),
                    # anchored on November itself: made after the answer was known, so it doesn't count
                    (1, "US", "2026-11-30", "2026-11-15", 0.60, 0.70, 0.80),
                    # December has no BLS price yet
                    (1, "US", "2026-12-02", "2026-10-15", 0.60, 0.65, 0.70)])
    s = A.score_frame(preds, actuals)
    assert len(s) == 1
    r = s.iloc[0]
    assert r.n_predictions == 2 and abs(r.p50 - 0.65) < 1e-9 and r.actual == 0.66 and r.naive == 0.62


def _scores(month_errs, kind="live", naive=0.05, width=0.10):
    """One item, one region; month -> relative error of p50."""
    rows = []
    for m, e in month_errs.items():
        p50 = 1 + e
        rows.append(dict(kind=kind, commodity="bananas", name="Bananas", region_code="US", month=pd.Timestamp(m),
                         actual=1.0, p10=p50 - width, p50=p50, p90=p50 + width, naive=1 + naive))
    return pd.DataFrame(rows)


def test_no_drift_when_the_model_beats_last_months_price():
    s = _scores({"2026-08-01": 0.02, "2026-09-01": 0.03, "2026-10-01": 0.02})
    assert A.drift(s, expected=0.03) == []
    assert A.drift(s[s.kind == "replay"], expected=0.03) == []


def test_drift_rules():
    s = _scores({"2026-08-01": 0.06, "2026-09-01": 0.07, "2026-10-01": 0.08}, naive=0.05, width=0.04)
    problems = A.drift(s, expected=0.03)
    text = " ".join(problems)
    assert "October 2026" in text and "1.5x" in text          # error > 1.5x expected
    assert "did worse than just using last month" in text     # worse than naive
    assert "inside the predicted range only 0%" in text       # band coverage
    assert "3 months in a row" in text                        # item streak
    # the daily run only checks the month that was just scored for the error rules
    just_oct = A.drift(s, expected=0.03, months=[pd.Timestamp("2026-10-01").date()])
    assert not any("August" in p for p in just_oct) and any("October" in p for p in just_oct)


def test_summary_tables():
    s = pd.concat([_scores({"2026-09-01": 0.02}), _scores({"2026-08-01": 0.04, "2026-09-01": 0.01}, kind="replay")])
    m = A.monthly(s)
    assert len(m) == 3 and set(m.kind) == {"live", "replay"}
    items = A.by_item(s)
    assert list(items.kind) == ["live"] and items.iloc[0].months == 1   # live scores win over replayed ones
