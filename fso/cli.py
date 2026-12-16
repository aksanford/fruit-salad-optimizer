import json
import logging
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
def ingest(source: list[str] = typer.Option(None, help="bls_ap, bls_cpi, ams, open_meteo, eia (default: all)")):
    from fso.pipeline import ingest_all
    typer.echo(f"rows changed: {ingest_all(source)}")


@app.command()
def train():
    from fso.model import train as _train
    typer.echo(f"model_run {_train()}")


@app.command()
def predict(day: str = typer.Option(None, help="YYYY-MM-DD, default today")):
    from fso.model import predict as _predict
    typer.echo(f"predictions written: {_predict(date.fromisoformat(day) if day else None)}")


@app.command()
def daily(retrain: bool = False):
    """One full cycle: ingest, (re)train if needed, predict."""
    from fso.pipeline import daily as _daily
    typer.echo(json.dumps(_daily(retrain), default=str))


@app.command()
def worker():
    """Run the scheduler forever (daily ingest+predict, weekly retrain)."""
    from fso.scheduler import main
    main()


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run("fso.api:app", host=host, port=port)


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
    """Print today's fair-price table."""
    from fso.api import prices
    for r in prices(region):
        lo = r["store_low"] if r["store_low"] is not None else r["p10"]
        hi = r["store_high"] if r["store_high"] is not None else r["p90"]
        typer.echo(f"{r['commodity_name']:<28} ${float(r['p50']):>6.2f}/{r['unit']:<5} "
                   f"normal ${float(lo):.2f}-${float(hi):.2f}  ({r['target_date']}, BLS month {r['anchor_date']})")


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
    reasons: dict = {}
    parse_rows(rows, "retail_advertised", slug, reasons)
    for why, keys in sorted(reasons.items()):
        typer.echo(f"\n== {why}: {sum(keys.values())} rows")
        for k, n in sorted(keys.items(), key=lambda kv: -kv[1])[:40]:
            if why == "commodity_not_in_catalog" and not any(
                    w in str(k) for w in ("BANANA", "ORANGE", "APPLE", "LEMON", "GRAPE", "STRAWBERR", "POTATO",
                                          "LETTUCE", "TOMATO", "PEPPER")):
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
