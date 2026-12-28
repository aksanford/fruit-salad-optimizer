"""Data health report (`fso diagnose`) and CSV export (`fso export-data`)."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso.db import tx
from fso.features import MAX_ANCHOR_AGE_DAYS
from fso.ingest import bls


def _status(last, today: date) -> str:
    if last is None or pd.isna(last):
        return "EMPTY"
    age = (today - pd.Timestamp(last).date()).days
    return "ok" if age <= MAX_ANCHOR_AGE_DAYS else f"STALE ({age} days old)"


def report() -> str:
    today = date.today()
    out = []
    with tx() as conn:
        runs = pd.read_sql(text("""SELECT DISTINCT ON (source) source, status, finished_at, rows_upserted, rows_changed,
                                          left(coalesce(message, ''), 300) AS message
                                   FROM ingest_run ORDER BY source, id DESC"""), conn)
        prices = pd.read_sql(text("""
            SELECT po.source, po.price_type, c.slug, po.region_code,
                   -- wholesale has thousands of variants that the report doesn't show: don't download them
                   CASE WHEN po.price_type = 'retail_advertised' THEN po.variant ELSE '' END AS variant, count(*) AS n,
                   min(po.obs_date) AS first, max(po.obs_date) AS last,
                   count(*) FILTER (WHERE po.price_low < po.price_high) AS n_with_range
            FROM price_observation po JOIN commodity c ON c.id = po.commodity_id
            GROUP BY 1, 2, 3, 4, 5"""), conn)
        cov = pd.read_sql(text("""SELECT series_code, region_code, count(*) AS n, min(obs_date) AS first,
                                         max(obs_date) AS last FROM covariate_observation GROUP BY 1, 2"""), conn)
        model = conn.execute(text("SELECT id, trained_at, kind, train_rows, metrics FROM model_run ORDER BY id DESC LIMIT 1")).first()

    out.append("== Last ingest per source")
    out.append(runs.to_string(index=False) if not runs.empty else "  (no ingest runs)")

    out.append("\n== BLS average retail prices (the model's target). ok = has a month within "
               f"{MAX_ANCHOR_AGE_DAYS} days")
    bls_rows = prices[prices.source == "bls_ap"].set_index(["slug", "region_code"])
    lines = []
    for sid, (slug, region) in bls.ap_series().items():
        if (slug, region) in bls_rows.index:
            r = bls_rows.loc[(slug, region)]
            lines.append((sid, slug, region, int(r.n), r["first"], r["last"], _status(r["last"], today)))
        else:
            lines.append((sid, slug, region, 0, None, None, "EMPTY"))
    out.append(pd.DataFrame(lines, columns=["series", "commodity", "region", "months", "first", "last", "status"])
               .to_string(index=False))

    out.append("\n== USDA AMS advertised prices, by commodity and pack (conventional only)")
    ams = prices[prices.price_type == "retail_advertised"].copy()
    if ams.empty:
        out.append("  EMPTY")
    else:
        ams["organic"] = ams.variant.str.startswith("organic")
        ams["pack"] = ams.variant.str.split("|").str[-1]
        g = ams[~ams.organic].groupby(["slug", "pack"]).agg(rows=("n", "sum"), with_range=("n_with_range", "sum"),
                                                             regions=("region_code", "nunique"),
                                                             first=("first", "min"), last=("last", "max"))
        out.append(g.reset_index().to_string(index=False))
        missing = sorted(set(catalog.COMMODITY_BY_SLUG) - set(ams.slug))
        if missing:
            out.append(f"  no AMS rows at all for: {', '.join(missing)}")

    other = prices[(prices.source != "bls_ap") & (prices.price_type != "retail_advertised")]
    if not other.empty:
        out.append("\n== Other price sources")
        out.append(other.groupby(["source", "price_type"]).agg(rows=("n", "sum"), last=("last", "max")).reset_index()
                   .to_string(index=False))

    out.append("\n== Covariates")
    if cov.empty:
        out.append("  EMPTY")
    else:
        cov["family"] = cov.series_code.str.split(":").str[0]
        g = cov.groupby(["family", "region_code"]).agg(series=("series_code", "nunique"), rows=("n", "sum"),
                                                       first=("first", "min"), last=("last", "max")).reset_index()
        g["status"] = [_status(x, today) if not f.startswith("CPI") else _status(x - pd.Timedelta(days=30), today)
                       for f, x in zip(g.family, g["last"])]
        out.append(g.to_string(index=False))
        expected = {f"{v}:{loc}" for v in ("WX_TMAX", "WX_TMIN", "WX_PRECIP") for loc in catalog.WEATHER_LOCATIONS}
        missing = sorted(expected - set(cov.series_code))
        if missing:
            out.append(f"  missing weather series: {', '.join(missing)}")

    out.append("\n== Latest model")
    if model:
        out.append(f"  run {model.id} at {model.trained_at:%Y-%m-%d %H:%M}, {model.kind}, {model.train_rows} rows")
        out.append(json.dumps(model.metrics, indent=2, default=str))
    else:
        out.append("  (none)")
    return "\n".join(out)


def export(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    queries = {
        "price_observation": """SELECT po.source, po.price_type, c.slug, po.region_code, po.obs_date, po.variant,
                                       po.price, po.price_low, po.price_high, po.sample_n
                                FROM price_observation po JOIN commodity c ON c.id = po.commodity_id""",
        "covariate_observation": "SELECT series_code, region_code, obs_date, value, source FROM covariate_observation",
        "model_run": "SELECT id, trained_at, kind, train_rows, metrics FROM model_run ORDER BY id",
        "prediction": """SELECT c.slug, p.* FROM prediction p JOIN commodity c ON c.id = p.commodity_id""",
        "ingest_run": "SELECT * FROM ingest_run ORDER BY id",
    }
    paths = []
    with tx() as conn:
        for name, q in queries.items():
            df = pd.read_sql(text(q), conn)
            path = out / f"{name}.csv.gz"
            df.to_csv(path, index=False)
            paths.append(path)
    return paths
