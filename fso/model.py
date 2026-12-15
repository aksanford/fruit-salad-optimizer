"""Quantile gradient boosting on log(price / anchor_price), with a naive fallback for thin data."""
import logging
import pickle
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import features as F
from fso.db import tx

log = logging.getLogger("fso.model")
QUANTILES = (0.1, 0.5, 0.9)
MIN_ROWS_FOR_LGBM = 300
HOLDOUT_DAYS = 365


@dataclass
class Bundle:
    kind: str                                   # 'lgbm_quantile' | 'naive'
    models: dict = field(default_factory=dict)  # quantile -> fitted model
    naive_q: dict = field(default_factory=dict)  # quantile -> log-ratio offset (naive fallback)
    band_scale: float = 1.0                     # conformal widening so p10-p90 really covers ~80%

    def predict_log_ratio(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "naive":
            out = np.tile([self.naive_q[q] for q in QUANTILES], (len(X), 1))
        else:
            out = np.column_stack([self.models[q].predict(X[F.FEATURES]) for q in QUANTILES])
        out = np.sort(out, axis=1)  # quantile models can cross; keep p10 <= p50 <= p90
        mid = out[:, [1]]
        return mid + (out - mid) * self.band_scale


def _calibrate(lr: np.ndarray, y: np.ndarray, target: float = 0.8) -> float:
    """Smallest scale on the band half-widths (log space) that covers `target` of holdout outcomes."""
    mid = lr[:, 1]
    lo, hi = np.maximum(mid - lr[:, 0], 1e-6), np.maximum(lr[:, 2] - mid, 1e-6)
    need = np.where(y >= mid, (y - mid) / hi, (mid - y) / lo)
    return float(max(1.0, np.quantile(need, target)))


def _fit(df: pd.DataFrame) -> Bundle:
    y = np.log(df.price / df.anchor_price)
    if len(df) < MIN_ROWS_FOR_LGBM:
        return Bundle("naive", naive_q={q: float(np.quantile(y, q)) if len(y) else 0.0 for q in QUANTILES})
    import lightgbm as lgb
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=400, learning_rate=0.03,
                              num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1)
        m.fit(df[F.FEATURES], y, categorical_feature=["commodity_code", "region_code_n"])
        models[q] = m
    return Bundle("lgbm_quantile", models=models)


def evaluate(df: pd.DataFrame) -> dict:
    """Time-split backtest: train before the last year, score the last year. Compares to 'price stays at anchor'."""
    cutoff = df.target_date.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train, test = df[df.target_date <= cutoff], df[df.target_date > cutoff]
    if len(train) < 50 or test.empty:
        return {"note": "not enough history for a backtest"}
    b = _fit(train)
    raw = b.predict_log_ratio(test)
    scale = _calibrate(raw, np.log(test.price / test.anchor_price).to_numpy())
    b.band_scale = scale
    pred = np.exp(b.predict_log_ratio(test)) * test.anchor_price.to_numpy()[:, None]
    y = test.price.to_numpy()
    mape = lambda p: float(np.mean(np.abs(p - y) / y))
    return {
        "holdout_rows": int(len(test)), "holdout_start": str(cutoff.date()), "model_kind": b.kind,
        "mape_p50": round(mape(pred[:, 1]), 4), "mape_naive_anchor": round(mape(test.anchor_price.to_numpy()), 4),
        "coverage_p10_p90_raw": round(float(np.mean((y >= np.exp(raw[:, 0]) * test.anchor_price) &
                                                     (y <= np.exp(raw[:, 2]) * test.anchor_price))), 3),
        "band_scale": round(scale, 3),
        "coverage_p10_p90_calibrated": round(float(np.mean((y >= pred[:, 0]) & (y <= pred[:, 2]))), 3),
    }


def train() -> int:
    frames = F.load_frames()
    df = F.training_rows(frames)
    if df.empty:
        raise RuntimeError("no retail price history yet; run ingest (or `fso seed-demo`) first")
    metrics = evaluate(df)
    bundle = _fit(df)
    bundle.band_scale = metrics.get("band_scale", 1.0)
    metrics["train_rows"] = len(df)
    log.info("trained %s on %d rows: %s", bundle.kind, len(df), metrics)
    with tx() as conn:
        return conn.execute(text("""INSERT INTO model_run (kind, train_rows, metrics, artifact)
                                    VALUES (:k, :n, CAST(:m AS JSONB), :a) RETURNING id"""),
                            dict(k=bundle.kind, n=len(df), m=pd.Series(metrics).to_json(),
                                 a=pickle.dumps(bundle))).scalar()


def latest_model() -> tuple[int, Bundle] | None:
    with tx() as conn:
        row = conn.execute(text("SELECT id, artifact FROM model_run ORDER BY id DESC LIMIT 1")).first()
    return (row.id, pickle.loads(row.artifact)) if row else None


def predict(target: date | None = None) -> int:
    """Write today's fair-price band for every commodity x region that has a retail anchor."""
    found = latest_model()
    if not found:
        raise RuntimeError("no trained model; run `fso train`")
    run_id, bundle = found
    target_ts = pd.Timestamp(target or date.today())
    frames = F.load_frames()
    df = F.prediction_rows(frames, target_ts)
    if df.empty:
        return 0
    band = np.exp(bundle.predict_log_ratio(df)) * df.anchor_price.to_numpy()[:, None]
    with tx() as conn:
        for (_, r), (p10, p50, p90) in zip(df.iterrows(), band):
            conn.execute(text("""
                INSERT INTO prediction (model_run_id, commodity_id, region_code, target_date, p10, p50, p90)
                VALUES (:m, :c, :r, :d, :p10, :p50, :p90)
                ON CONFLICT (commodity_id, region_code, target_date) DO UPDATE
                SET model_run_id = EXCLUDED.model_run_id, p10 = EXCLUDED.p10, p50 = EXCLUDED.p50,
                    p90 = EXCLUDED.p90, created_at = now()"""),
                dict(m=run_id, c=int(r.commodity_id), r=r.region_code, d=target_ts.date(),
                     p10=round(float(p10), 4), p50=round(float(p50), 4), p90=round(float(p90), 4)))
    return len(df)


def rate_price(price: float, p10: float, p50: float, p90: float) -> dict:
    if price <= p10:
        verdict = "great deal"
    elif price <= p50:
        verdict = "good price"
    elif price <= p90:
        verdict = "typical"
    else:
        verdict = "overpriced"
    return {"verdict": verdict, "vs_fair_price_pct": round((price / p50 - 1) * 100, 1)}
