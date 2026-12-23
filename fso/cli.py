import json
import logging
import os
from datetime import date
from pathlib import Path

import typer

app = typer.Typer(help="Fruit Salad Optimizer: fair-price predictions for produce.", no_args_is_help=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@app.command("init-db")
def init_db():
    """Create tables and sync regions/commodities from catalog.py."""
    from fso.db import init_db as _init
    _init()
    typer.echo("database ready")


@app.command()
def ingest(source: list[str] = typer.Option(None, help="bls_ap, bls_cpi, bls_ppi, ams, ams_terminal, ams_shipping_point, open_meteo, eia, kroger "
                                                       "(default: these); also ams_movement, ams_truck, drought_monitor, fred"),
           full: bool = typer.Option(False, help="AMS reports: re-fetch all history (once, after adding "
                                                  "items to catalog.py)"),
           since: str = typer.Option(None, help="AMS reports: fetch from this date, YYYY-MM-DD (resume an "
                                                "interrupted --full)")):
    from fso.pipeline import ingest_all
    typer.echo(f"rows changed: {ingest_all(source, full_ams=full, ams_since=date.fromisoformat(since) if since else None)}")


@app.command()
def train():
    from fso.model import train as _train
    typer.echo(f"model_run {_train()}")


@app.command()
def backtest(folds: int = typer.Option(4, help="test years, each scored by a model trained on the years before it"),
             seeds: int = typer.Option(3, help="fits per test year, averaged"),
             out: Path = typer.Option(None, help="also write the per-year results to this CSV")):
    """Score the model with and without each optional group of inputs (features.OPTIONAL_GROUPS)."""
    from fso import features as F
    from fso.model import backtest as _bt
    df = F.training_rows(F.load_frames())
    sets = {"base": F.BASE_FEATURES}
    for name, cols in F.OPTIONAL_GROUPS.items():
        sets[f"base+{name}"] = F.BASE_FEATURES + cols
    sets["kept (fso train)"] = F.FEATURES
    res = _bt(df, sets, folds, seeds)
    if out:
        res.to_csv(out, index=False)
    typer.echo(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    typer.echo("\n== Mean over test years (lower is better, except coverage: 0.80 is the target)")
    typer.echo(res.groupby("features", sort=False)[["mape_p50", "mape_naive", "pinball", "coverage_raw"]].mean()
               .to_string(float_format=lambda v: f"{v:.4f}"))


@app.command("rise-backtest")
def rise_backtest():
    """How the "Price may increase soon" warning would have done at several thresholds (fso/rise_watch.py)."""
    from fso import rise_watch as RW
    res = RW.backtest(*RW.load_history())
    typer.echo(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    typer.echo(f"\nIn use: {RW.THRESHOLD_LOG} log points")


@app.command()
def predict(day: str = typer.Option(None, help="YYYY-MM-DD, default today")):
    from fso.model import predict as _predict
    typer.echo(f"predictions written: {_predict(date.fromisoformat(day) if day else None)}")


@app.command()
def daily(retrain: bool = False,
          collect_only: bool = typer.Option(False, "--collect-only", help="only ingest; leave predicting to the "
                                                                          "evening run"),
          strict: bool = typer.Option(False, help="exit with an error if any source failed or went quiet, or a "
                                                  "prediction is missing for today (GitHub Actions then marks the run failed and emails you)")):
    """One full cycle: ingest, (re)train if needed, predict."""
    from fso.pipeline import daily as _daily
    result = _daily(retrain, collect_only)
    typer.echo(json.dumps(result, default=str))
    if strict:
        problems = [f"source failed: {s}" for s in result["failed_sources"]]
        if result["has_predictions_today"] is False:   # None: this run only collects
            problems.append("no prediction for today")
        elif result["has_predictions_today"]:
            problems += [f"no prediction today for {x}, which had one before" for x in result["lost_predictions"]]
        problems += [f"no new data from {s}" for s in result.get("stale_sources", [])]
        problems += [f"accuracy drift: {d}" for d in result.get("accuracy_drift", [])]
        if problems:
            if os.getenv("GITHUB_ACTIONS"):   # shown at the top of the run's page
                for p in problems:
                    typer.echo(f"::error::{p}")
            typer.echo("; ".join(problems) + ". Run `fso diagnose` for details.", err=True)
            raise typer.Exit(1)


@app.command()
def accuracy(replay: int = typer.Option(0, help="first re-score the last N months as a model trained only on "
                                               "earlier data would have predicted them (about a minute for 12)"),
             score: bool = typer.Option(True, help="score stored predictions against newly published BLS months")):
    """How far the fair price has been from the BLS average, month by month, and whether accuracy is drifting."""
    from fso import accuracy as A
    if score:
        new = A.score_live()
        if new:
            typer.echo(f"newly scored months: {', '.join(str(m) for m in new)}")
    if replay:
        typer.echo(f"replayed rows: {A.replay(replay)}")
    typer.echo(A.report())


@app.command("db-info")
def db_info():
    """Check the database connection and show its size, the biggest tables and row counts (for free-tier limits)."""
    from fso.db import info
    typer.echo(info())


@app.command()
def prune(keep_models: int = typer.Option(4, help="how many of the newest saved models to keep")):
    """Free space: drop the saved model file from all but the newest models. Their metrics and the predictions
    they made stay. Each saved model is about 2 MB, which adds up on a 0.5 GB free database."""
    from fso.db import prune_models
    typer.echo(f"model files removed: {prune_models(keep_models)}")


@app.command()
def worker():
    """Run the scheduler forever (daily ingest+predict, weekly retrain)."""
    from fso.scheduler import main
    main()


@app.command()
def serve(host: str = "0.0.0.0",
          port: int = typer.Option(8000, envvar="PORT", help="hosts such as Render set PORT")):
    """Run the web page and API."""
    import uvicorn
    uvicorn.run("fso.api:app", host=host, port=port, proxy_headers=True, forwarded_allow_ips="*")


@app.command("seed-demo")
def seed_demo(clear: bool = typer.Option(False, help="delete demo rows, models and predictions instead")):
    from fso import demo
    if clear:
        demo.clear()
        typer.echo("demo data cleared")
    else:
        typer.echo(demo.seed())


@app.command("import-csv")
def import_csv(path: Path):
    """Import shelf prices (date,commodity,region,price,store)."""
    from fso.ingest.store_csv import ingest_file
    typer.echo(ingest_file(path))


@app.command("ams-reports")
def ams_reports(search: str = ""):
    """List MyMarketNews report slugs (needs AMS_API_KEY)."""
    from fso.ingest.ams import list_reports
    for r in list_reports():
        line = json.dumps(r)
        if search.lower() in line.lower():
            typer.echo(line)


@app.command("ams-sample")
def ams_sample(slug: str, days: int = 14):
    """Print raw rows of a report so you can check field names against fso/ingest/ams.py."""
    from datetime import timedelta
    from fso.ingest.ams import fetch_report
    rows = fetch_report(slug, date.today() - timedelta(days=days), date.today())
    typer.echo(json.dumps(rows[:5], indent=2, default=str))
    typer.echo(f"... {len(rows)} rows")


@app.command()
def show(region: str = "US"):
    """Print today's fair-price table, with each item's price compared with its usual for the time of year.
    The same rows the web page shows: a region without its own price gets the national one, scaled by
    regional ads where that passed its test."""
    from fso.api import items
    for i in items(region):
        lo, hi = i["normal_range"]
        vs = f"{i['vs_usual_pct']:+5.1f}% vs usual ({i['usual_verdict']})" if "usual_verdict" in i else ""
        src = (f" [national x{i['region_factor']:.3f}, regional ads]" if i.get("scaled_from")
               else " [national price]" if i.get("region_from") else "")
        src += " [older data]" if i.get("older_data") else ""
        typer.echo(f"{i['name']:<22} ${i['fair_price']:>5.2f}/{i['unit']:<5} "
                   f"normal ${lo:.2f}-${hi:.2f}  {vs:<40} (BLS month {i['based_on_bls_month']}){src}")


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


@app.command("best-buys")
def best_buys(prices: list[str] = typer.Argument(None, help="item=price pairs, e.g. bananas=0.59 strawberries=3.99"),
              region: str = "US", top: int = 5, category: str = typer.Option(None, help="fruit or vegetable")):
    """Rank shelf prices at one store, best value first (the fruit salad optimizer). With no prices, rank items
    by how cheap they are compared with their usual price for the time of year."""
    from fso.best_buys import latest_rows, rank
    shelf = {}
    for p in prices or []:
        slug, _, v = p.partition("=")
        shelf[slug.strip()] = float(v)
    res = rank(latest_rows(region), shelf, top, category)
    for title, items in (("Best buys", res["best_buys"]), ("The rest", res["others"])):
        if not items:
            continue
        typer.echo(f"== {title}")
        for i in items:
            if shelf:
                vs = f"{i['vs_usual_price_pct']:+.0f}% vs usual" if "vs_usual_price_pct" in i else "no usual yet"
                typer.echo(f"  {i['name']:<22} ${i['your_price']:.2f}/{i['unit']:<5} {i['value_verdict']:<16} "
                           f"store: {i['verdict']} ({_ordinal(i['store_percentile'])} pct), "
                           f"item: {i.get('usual_verdict', 'n/a')}, {vs}")
                if i.get("advice"):
                    typer.echo(f"  {'':<22} -> {i['advice']}")
            else:
                typer.echo(f"  {i['name']:<22} fair ${i['fair_price']:.2f}/{i['unit']:<5} usual ${i['usual_price']:.2f} "
                           f"({i['vs_usual_pct']:+.1f}%, {i['usual_verdict']})")
    if res["no_current_price_for"]:
        typer.echo(f"no current prediction for: {', '.join(res['no_current_price_for'])}")


@app.command()
def diagnose():
    """Report which sources and series have data, which are stale or empty, and the latest model metrics."""
    from fso.diagnostics import report
    typer.echo(report())


@app.command("ams-audit")
def ams_audit(slug: str = "3324", days: int = 21):
    """Fetch recent AMS rows and show the field names, and why rows were kept or dropped by the parser."""
    from datetime import timedelta
    from fso.ingest.ams import fetch_report, parse_rows
    rows = fetch_report(slug, date.today() - timedelta(days=days), date.today())
    from fso.ingest import ams as A
    typer.echo(f"{len(rows)} raw rows.")
    for section in sorted({str(r.get("_section")) for r in rows}):
        sec = [r for r in rows if str(r.get("_section")) == section]
        first = {k: v for k, v in sec[0].items() if k != "report_narrative"}
        typer.echo(f"\n== Section '{section}': {len(sec)} rows. First row:")
        typer.echo(json.dumps(first, indent=2, default=str))
        if section.upper() != "REPORT HEADER":
            used = {kind: A.resolve_field(sec[0], names) for kind, names in [
                ("date", A.DATE_FIELDS), ("region", A.REGION_FIELDS), ("commodity", A.COMMODITY_FIELDS),
                ("variety", A.VARIETY_FIELDS), ("unit", A.UNIT_FIELDS), ("avg", A.AVG_FIELDS), ("low", A.LOW_FIELDS),
                ("high", A.HIGH_FIELDS), ("range", A.RANGE_FIELDS), ("count", A.COUNT_FIELDS),
                ("organic", A.ORGANIC_FIELDS)]}
            typer.echo("Fields the parser will use: " + json.dumps(used))
    from fso.catalog import COMMODITIES
    near = {m.commodity.split(",")[0].split()[0].rstrip("S") for c in COMMODITIES for m in c.ams}
    reasons: dict = {}
    parse_rows(rows, "retail_advertised", slug, reasons)
    for why, keys in sorted(reasons.items()):
        typer.echo(f"\n== {why}: {sum(keys.values())} rows")
        for k, n in sorted(keys.items(), key=lambda kv: -kv[1])[:40]:
            if why == "commodity_not_in_catalog" and not any(w in str(k) for w in near):
                continue  # only show near-misses for our commodities
            typer.echo(f"  {n:>6}  {k}")


@app.command("export-data")
def export_data(out: Path = Path("exports")):
    """Write prices, covariates, models and predictions to CSV (gzip) for offline analysis."""
    from fso.diagnostics import export
    for path in export(out):
        typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
