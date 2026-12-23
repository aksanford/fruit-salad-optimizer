"""Quantile gradient boosting on log(price / anchor_price), with a naive fallback for thin data."""
import logging
import pickle
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso import features as F
from fso import region_scale as RS
from fso import seasonal as SE
from fso import store_range as SR
from fso.config import local_today
from fso.db import tx
from fso.reports import SOURCE as REPORT_SOURCE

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
    store: SR.StoreSpread = field(default_factory=SR.StoreSpread)  # how far one store sits from the average
    seasonal: SE.Seasonal = field(default_factory=SE.Seasonal)     # how "usual" for the time of year is measured
    features: list = field(default_factory=lambda: list(F.FEATURES))  # the inputs this model was trained on
    region_scale: RS.RegionScale = field(default_factory=RS.RegionScale)  # national -> region with USDA ads

    def predict_log_ratio(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "naive":
            out = np.tile([self.naive_q[q] for q in QUANTILES], (len(X), 1))
        else:
            cols = getattr(self, "features", F.LEGACY_FEATURES)  # models saved before v0.4 have no list
            out = np.column_stack([self.models[q].predict(X[cols]) for q in QUANTILES])
        out = np.sort(out, axis=1)  # quantile models can cross; keep p10 <= p50 <= p90
        mid = out[:, [1]]
        return mid + (out - mid) * self.band_scale


def _calibrate(lr: np.ndarray, y: np.ndarray, target: float = 0.8) -> float:
    """Smallest scale on the band half-widths (log space) that covers `target` of holdout outcomes."""
    mid = lr[:, 1]
    lo, hi = np.maximum(mid - lr[:, 0], 1e-6), np.maximum(lr[:, 2] - mid, 1e-6)
    need = np.where(y >= mid, (y - mid) / hi, (mid - y) / lo)
    return float(max(1.0, np.quantile(need, target)))


def _fit(df: pd.DataFrame, features: list | None = None, seed: int = 0) -> Bundle:
    features = list(features or F.FEATURES)
    y = np.log(df.price / df.anchor_price)
    if len(df) < MIN_ROWS_FOR_LGBM:
        return Bundle("naive", naive_q={q: float(np.quantile(y, q)) if len(y) else 0.0 for q in QUANTILES},
                      features=features)
    import lightgbm as lgb
    models = {}
    for q in QUANTILES:
        # fixed seed: row and column subsampling would otherwise make two runs on the same data differ
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=400, learning_rate=0.03,
                              num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(df[features], y, categorical_feature=["commodity_code", "region_code_n"])
        models[q] = m
    return Bundle("lgbm_quantile", models=models, features=features)


def evaluate(df: pd.DataFrame, old: pd.DataFrame | None = None, retail: pd.DataFrame | None = None) -> dict:
    """Time-split backtest: train on everything before the last year, then score the last year.

    The last year is split in two by date. The first half sets `band_scale` (how much to widen p10-p90 so it
    covers 80%); the second half, which played no part in choosing it, reports the coverage we actually get.
    Scoring on the same rows used to calibrate would report 80% by construction.

    old: rows with an older anchor than the model trains on (features.old_anchor_rows), with `retail` prices to
    widen their range by. They are scored on the same last year and reported apart, as `older_data`.
    """
    cutoff = df.target_date.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train, test = df[df.target_date <= cutoff], df[df.target_date > cutoff]
    if len(train) < 50 or test.empty:
        return {"note": "not enough history for a backtest"}
    b = _fit(train)
    raw = b.predict_log_ratio(test)
    y_log = np.log(test.price / test.anchor_price).to_numpy()
    mid_date = cutoff + pd.Timedelta(days=HOLDOUT_DAYS // 2)
    cal = (test.target_date <= mid_date).to_numpy()
    scale = _calibrate(raw[cal], y_log[cal]) if cal.any() else 1.0
    b.band_scale = scale
    pred = np.exp(b.predict_log_ratio(test)) * test.anchor_price.to_numpy()[:, None]
    y = test.price.to_numpy()
    mape = lambda p, m=slice(None): float(np.mean(np.abs(p[m] - y[m]) / y[m]))
    inside = (y >= pred[:, 0]) & (y <= pred[:, 2])
    raw_inside = (y_log >= raw[:, 0]) & (y_log <= raw[:, 2])
    older = {}
    if old is not None and (old.target_date > cutoff).any():
        o = old[old.target_date > cutoff]
        # the widening is measured on prices from before the holdout year only
        op = np.exp(F.widen_old(o, b.predict_log_ratio(o), retail[retail.obs_date <= cutoff])) * o.anchor_price.to_numpy()[:, None]
        oy = o.price.to_numpy()
        older = {"older_data": {"rows": int(len(o)), "mape_p50": round(float(np.mean(np.abs(op[:, 1] - oy) / oy)), 4),
                                "mape_naive_anchor": round(float(np.mean(np.abs(o.anchor_price.to_numpy() - oy) / oy)), 4),
                                "coverage_p10_p90": round(float(np.mean((oy >= op[:, 0]) & (oy <= op[:, 2]))), 3)}}
    return {
        "holdout_rows": int(len(test)), "holdout_start": str(cutoff.date()), "model_kind": b.kind,
        "mape_p50": round(mape(pred[:, 1]), 4), "mape_naive_anchor": round(mape(test.anchor_price.to_numpy()), 4),
        "coverage_p10_p90_raw": round(float(np.mean(raw_inside)), 3),
        "band_scale": round(scale, 3), "calibrated_on_rows": int(cal.sum()),
        "coverage_p10_p90_calibrated_unseen": round(float(np.mean(inside[~cal])), 3) if (~cal).any() else None,
        **older,
    }


def _pinball(lr: np.ndarray, y: np.ndarray) -> float:
    """Mean quantile (pinball) loss of the p10/p50/p90 log-ratio predictions: lower is better, and it rewards
    both a good middle and honest band edges."""
    loss = [np.mean(np.maximum(q * (y - lr[:, i]), (q - 1) * (y - lr[:, i]))) for i, q in enumerate(QUANTILES)]
    return float(np.mean(loss))


def backtest(df: pd.DataFrame, feature_sets: dict[str, list], folds: int = 4, seeds: int = 3) -> pd.DataFrame:
    """Rolling-origin backtest: for each of the last `folds` years, train on everything before that year and
    score the year (BLS months the model never saw). Every feature set is scored on the same rows with the same
    seeds, so differences come from the inputs alone. One test year is a few hundred rows that move together
    (a produce shock hits every item at once), so a single year can flatter or punish a change; several years,
    each averaged over `seeds` fits, are what decide whether an input is kept.
    Returns one row per feature set and fold: mape_p50, pinball loss, raw p10-p90 coverage, naive MAPE."""
    out = []
    end = df.target_date.max()
    for k in range(folds, 0, -1):
        lo, hi = end - pd.Timedelta(days=HOLDOUT_DAYS * k), end - pd.Timedelta(days=HOLDOUT_DAYS * (k - 1))
        train, test = df[df.target_date <= lo], df[(df.target_date > lo) & (df.target_date <= hi)]
        if len(train) < MIN_ROWS_FOR_LGBM or test.empty:
            continue
        y_log = np.log(test.price / test.anchor_price).to_numpy()
        y = test.price.to_numpy()
        naive = float(np.mean(np.abs(test.anchor_price.to_numpy() - y) / y))
        for name, feats in feature_sets.items():
            lrs = [_fit(train, feats, seed).predict_log_ratio(test) for seed in range(seeds)]
            lr = np.mean(lrs, axis=0)
            p50 = np.exp(lr[:, 1]) * test.anchor_price.to_numpy()
            out.append(dict(features=name, fold_start=str(lo.date()), rows=len(test),
                            mape_p50=float(np.mean(np.abs(p50 - y) / y)), mape_naive=naive,
                            pinball=_pinball(lr, y_log),
                            coverage_raw=float(np.mean((y_log >= lr[:, 0]) & (y_log <= lr[:, 2])))))
    return pd.DataFrame(out)


def train() -> int:
    frames = F.load_frames()
    df = F.training_rows(frames)
    if df.empty:
        raise RuntimeError("no retail price history yet; run ingest (or `fso seed-demo`) first")
    metrics = evaluate(df, F.old_anchor_rows(frames), F.retail_series(frames["prices"]))
    slug_of = dict(zip(frames["commodities"].commodity_id, frames["commodities"].slug))
    bundle = _fit(df)
    bundle.band_scale = metrics.get("band_scale", 1.0)
    metrics["train_rows"] = len(df)
    spreads = SR.ad_spreads(frames["prices"])
    years, shrink_k, metrics["store_spread_holdout"] = SR.choose_window(spreads)
    shelf = _shelf_with_predictions(frames, bundle)
    # Kroger is one chain, so its prices check the range but do not rescale it (methodology.md, section 4, step 5)
    is_chain = shelf.source.isin(SR.SINGLE_CHAIN_SOURCES)
    bundle.store = SR.calibrate(shelf[~is_chain], SR.estimate(spreads, years, shrink_k=shrink_k))
    bundle.store.chain_check = SR.chain_check(shelf[is_chain], bundle.store, slug_of)
    bundle.seasonal = SE.choose_window(_real_prices(frames))
    metrics["vs_usual"] = bundle.seasonal.report
    bundle.region_scale = RS.fit(frames["prices"])
    metrics["region_scaling"] = bundle.region_scale.report
    metrics["store_spread"] = {"window_years": years or "all", "shrink_k": shrink_k, "pooled_down": round(bundle.store.pooled[0], 4),
                               "pooled_up": round(bundle.store.pooled[1], 4),
                               "by_commodity": {slug_of.get(c, c): {"down": round(d, 4), "up": round(u, 4),
                                                                    **bundle.store.fit.get(c, {})}
                                                for c, (d, u) in bundle.store.by_commodity.items()},
                               **bundle.store.calibration, "kroger_check": bundle.store.chain_check}
    log.info("trained %s on %d rows: %s", bundle.kind, len(df), metrics)
    with tx() as conn:
        return conn.execute(text("""INSERT INTO model_run (kind, train_rows, metrics, artifact)
                                    VALUES (:k, :n, CAST(:m AS JSONB), :a) RETURNING id"""),
                            dict(k=bundle.kind, n=len(df), m=pd.Series(metrics).to_json(),
                                 a=pickle.dumps(bundle))).scalar()


def _real_prices(frames: dict) -> pd.DataFrame:
    retail = F.retail_series(frames["prices"])
    return SE.real_prices(retail[retail.region_code.isin(catalog.PREDICTION_REGIONS)], frames["cov"])


def _shelf_with_predictions(frames: dict, bundle: Bundle) -> pd.DataFrame:
    """Shelf prices you recorded, each paired with what the model would have said that day (only data
    from before that day is used as the anchor). Prices shoppers report on the web page are unconfirmed, so they
    never calibrate the model."""
    p = frames["prices"]
    shelf = p[(p.price_type == "store_shelf") & (p.source != REPORT_SOURCE)][["source", "commodity_id", "region_code", "obs_date", "variant", "price"]]
    parts = []
    for day, g in shelf.groupby("obs_date"):
        rows = F.prediction_rows(frames, pd.Timestamp(day))
        if rows.empty:
            continue
        b = np.exp(bundle.predict_log_ratio(rows)) * rows.anchor_price.to_numpy()[:, None]
        pred = rows[["commodity_id", "region_code"]].assign(p10=b[:, 0], p50=b[:, 1], p90=b[:, 2])
        parts.append(g.merge(pred, on=["commodity_id", "region_code"]))
    return pd.concat(parts) if parts else pd.DataFrame(columns=["source", "commodity_id", "region_code", "obs_date",
                                                                "variant", "price", "p10", "p50", "p90"])


def latest_model() -> tuple[int, Bundle] | None:
    with tx() as conn:
        row = conn.execute(text("SELECT id, artifact FROM model_run WHERE artifact IS NOT NULL ORDER BY id DESC LIMIT 1")).first()
    return (row.id, pickle.loads(row.artifact)) if row else None


def has_model() -> bool:
    """Whether a trained model is saved, without downloading it."""
    with tx() as conn:
        return bool(conn.execute(text("SELECT 1 FROM model_run WHERE artifact IS NOT NULL LIMIT 1")).first())


def predict(target: date | None = None) -> int:
    """Write today's fair-price band for every commodity x region that has a retail anchor. Loads only the recent
    history that needs (features.load_recent_frames)."""
    found = latest_model()
    if not found:
        raise RuntimeError("no trained model; run `fso train`")
    run_id, bundle = found
    target_ts = pd.Timestamp(target or local_today())
    rs = getattr(bundle, "region_scale", RS.RegionScale())
    frames = F.load_recent_frames(target_ts, rs.window_weeks)
    df = F.prediction_rows(frames, target_ts, F.MAX_OLD_ANCHOR_AGE_DAYS)
    if df.empty:
        return 0
    lr = F.widen_old(df, bundle.predict_log_ratio(df), F.retail_series(frames["prices"]))
    band = np.exp(lr) * df.anchor_price.to_numpy()[:, None]
    store = getattr(bundle, "store", SR.StoreSpread())
    usual = SE.usual_levels(_real_prices(frames), df[["commodity_id", "region_code", "target_date"]],
                            getattr(bundle, "seasonal", SE.Seasonal()))
    rows = []
    for (_, r), (p10, p50, p90), u in zip(df.iterrows(), band, usual.itertuples()):
        lo, hi = SR.band(p10, p50, p90, *store.get(r.commodity_id))
        rows.append(dict(commodity_id=int(r.commodity_id), region_code=r.region_code, target_date=target_ts,
                         anchor_date=r.anchor_date, p10=p10, p50=p50, p90=p90, store_low=lo, store_high=hi,
                         usual=u.usual, usual_sigma=u.usual_sigma, usual_years=u.usual_years))
    out = pd.DataFrame(rows)
    # Regions whose own BLS series has ended: the national price scaled by USDA's regional ads
    have = set(zip(out.commodity_id, out.region_code))
    scaled = RS.scale_rows(out[out.region_code == "US"], have, frames["prices"], rs)
    if not scaled.empty:
        out = pd.concat([out, scaled.assign(scaled_from="US")], ignore_index=True)
    opt = lambda v, nd=4: None if v is None or pd.isna(v) else round(float(v), nd)
    with tx() as conn:
        for r in out.itertuples():
            conn.execute(text("""
                INSERT INTO prediction (model_run_id, commodity_id, region_code, target_date, anchor_date,
                                        p10, p50, p90, store_low, store_high, usual, usual_sigma, usual_years,
                                        scaled_from, region_factor)
                VALUES (:m, :c, :r, :d, :a, :p10, :p50, :p90, :lo, :hi, :u, :us, :uy, :sf, :rf)
                ON CONFLICT (commodity_id, region_code, target_date) DO UPDATE
                SET model_run_id = EXCLUDED.model_run_id, anchor_date = EXCLUDED.anchor_date, p10 = EXCLUDED.p10,
                    p50 = EXCLUDED.p50, p90 = EXCLUDED.p90, store_low = EXCLUDED.store_low,
                    store_high = EXCLUDED.store_high, usual = EXCLUDED.usual, usual_sigma = EXCLUDED.usual_sigma,
                    usual_years = EXCLUDED.usual_years, scaled_from = EXCLUDED.scaled_from,
                    region_factor = EXCLUDED.region_factor, created_at = now()"""),
                dict(m=run_id, c=int(r.commodity_id), r=r.region_code, d=target_ts.date(),
                     a=pd.Timestamp(r.anchor_date).date(),
                     p10=opt(r.p10), p50=opt(r.p50), p90=opt(r.p90), lo=opt(r.store_low), hi=opt(r.store_high),
                     u=opt(r.usual), us=opt(r.usual_sigma), uy=int(r.usual_years),
                     sf=getattr(r, "scaled_from", None) if isinstance(getattr(r, "scaled_from", None), str) else None,
                     rf=opt(getattr(r, "region_factor", None))))
    return len(out)


# Verdict tiers, as percentiles of what stores in the region charge. 10 and 90 are the edges of the normal
# range; 25 and 75 are the quartiles, so "typical" is the middle half of stores.
TIERS = ((10, "great deal"), (25, "good price"), (75, "typical"), (90, "above average"), (100, "overpriced"))
_Z = {10: -1.2816, 25: -0.6745, 75: 0.6745, 90: 1.2816}


def rate_price(price: float, low: float, fair: float, high: float) -> dict:
    """Where `price` sits among stores. low/high are the 10th/90th percentiles of store prices (the normal
    range), fair is the median. Below and above the median, log prices are treated as a normal distribution
    whose spread is set by low and high respectively (store prices are lopsided, so each side has its own)."""
    from scipy.special import ndtr
    s_down = max(np.log(fair / low), 1e-9) / 1.2816
    s_up = max(np.log(high / fair), 1e-9) / 1.2816
    z = np.log(price / fair)
    z = z / s_down if z < 0 else z / s_up
    pct = float(ndtr(z)) * 100
    verdict = next(name for cut, name in TIERS if round(pct, 1) <= cut)
    bounds = {p: round(fair * float(np.exp(zz * (s_down if zz < 0 else s_up))), 2) for p, zz in _Z.items()}
    return {"verdict": verdict, "vs_fair_price_pct": round((price / fair - 1) * 100, 1),
            "store_percentile": round(pct),
            "tiers": {"great deal": f"under {bounds[10]:.2f}", "good price": f"{bounds[10]:.2f}-{bounds[25]:.2f}",
                      "typical": f"{bounds[25]:.2f}-{bounds[75]:.2f}",
                      "above average": f"{bounds[75]:.2f}-{bounds[90]:.2f}", "overpriced": f"over {bounds[90]:.2f}"}}
