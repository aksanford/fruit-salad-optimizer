"""End-to-end against a real Postgres: seed synthetic data, train, predict, query the API.
Skipped unless FSO_TEST_DB=1 (it wipes demo data and predictions in DATABASE_URL)."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("FSO_TEST_DB") != "1", reason="set FSO_TEST_DB=1 to run")


def test_end_to_end():
    from fastapi.testclient import TestClient

    from datetime import timedelta

    from fso import demo, model
    from fso.api import app
    from fso.db import init_db

    init_db()
    demo.clear()
    demo.seed(years=4)
    run_id = model.train()
    assert run_id
    assert model.predict() == 45  # 9 commodities x 5 regions
    client = TestClient(app)
    body = client.get("/check", params={"commodity": "bananas", "price": 0.01, "region": "MW"}).json()
    assert body["verdict"] == "great deal" and body["region"] == "MW"
    assert len(client.get("/prices", params={"region": "S"}).json()) == 9


    # accuracy: predictions stored for a past month are scored once its BLS (demo) price exists, once only
    from datetime import date

    from fso import accuracy
    model.predict((date.today().replace(day=1) - timedelta(days=70)).replace(day=5))  # anchored on the month before
    new = accuracy.score_live()
    assert new and accuracy.score_live() == []
    assert accuracy.replay(2) > 0
    acc = client.get("/accuracy").json()
    assert acc["has_live"] and {m["kind"] for m in acc["months"]} == {"live", "replay"}
    assert {"error", "naive_error", "in_band"} <= set(acc["items"][0])


def test_price_history():
    """24 months of prices with the usual range, agreeing with the "vs. usual" verdict; gaps stay gaps."""
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso.api import app
    from fso.db import tx

    client = TestClient(app)
    items = {i["commodity"]: i for i in client.get("/items", params={"region": "MW"}).json()}
    if not items:
        pytest.skip("no predictions (run test_end_to_end first)")
    get = lambda c, r="MW": client.get("/history", params={"commodity": c, "region": r})
    h = get("bananas").json()
    assert h["region"] == "MW" and len(h["months"]) == 24
    assert [m["month"] for m in h["months"]] == sorted({m["month"] for m in h["months"]})
    ranged = [m for m in h["months"] if m["usual"]]
    assert ranged and all(m["usual_low"] < m["usual"] < m["usual_high"] for m in ranged)
    it = items["bananas"]
    assert round(h["today"]["fair_price"], 2) == it["fair_price"]
    outside = not h["today"]["usual_low"] <= h["today"]["fair_price"] <= h["today"]["usual_high"]
    assert outside == it["usual_verdict"].startswith("unusually")
    assert get("no_such_item").status_code == 404

    gone = next(m["month"] for m in reversed(h["months"]) if m["price"])
    with tx() as conn:
        conn.execute(text("""UPDATE price_observation SET price_type = 'wholesale', variant = 'TEST'
                             WHERE source = 'demo' AND price_type = 'retail_avg' AND region_code = 'MW' AND obs_date = :d
                               AND commodity_id = (SELECT id FROM commodity WHERE slug = 'bananas')"""), {"d": gone})
        conn.execute(text("""UPDATE prediction SET scaled_from = 'US', region_factor = 1 WHERE region_code = 'MW'
                             AND commodity_id = (SELECT id FROM commodity WHERE slug = 'lemons')"""))
    try:
        assert next(m for m in get("bananas").json()["months"] if m["month"] == gone)["price"] is None
        assert get("lemons").json()["region"] == "US"     # no BLS price of its own: the national history
    finally:
        with tx() as conn:
            conn.execute(text("""UPDATE price_observation SET price_type = 'retail_avg', variant = ''
                                 WHERE source = 'demo' AND variant = 'TEST'"""))
            conn.execute(text("UPDATE prediction SET scaled_from = NULL, region_factor = NULL WHERE region_code = 'MW'"))


def test_web_page_and_store_endpoints():
    """The web page's endpoints: items with verdicts, the store picker, and a store's prices."""
    from datetime import timedelta

    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso.api import app
    from fso.config import local_today
    from fso.db import commodity_ids, tx, upsert_prices

    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200 and "Fruit Salad Optimizer" in page.text
    assert client.get("/manifest.webmanifest").json()["start_url"] == "/"
    assert client.get("/icon.svg").headers["content-type"].startswith("image/svg")
    if not client.get("/prices").json():
        pytest.skip("no predictions (run test_end_to_end first)")
    items = client.get("/items", params={"region": "MW"}).json()
    assert {"fair_price", "normal_range", "category", "price_rise"} <= set(items[0])

    # shipping-point prices of strawberries up 60% over the last 4 weeks -> "price may increase soon"
    from fso.db import upsert_covariates
    last_sunday = local_today() - timedelta(days=local_today().weekday() + 1)
    with tx() as conn:
        conn.execute(text("DELETE FROM covariate_observation WHERE series_code LIKE 'SP:strawberries:TEST%'"))
        upsert_covariates(conn, [dict(series_code="SP:strawberries:TEST", region_code="US", source="test",
                                      obs_date=last_sunday - timedelta(weeks=w), value=16.0 if w < 3 else 10.0)
                                 for w in range(8)])
    rise = {i["commodity"]: i["price_rise"] for i in client.get("/items", params={"region": "MW"}).json()}
    assert rise["strawberries"]["warning"] and rise["strawberries"]["shipping_point_change_pct"] == 60.0
    with tx() as conn:
        conn.execute(text("DELETE FROM covariate_observation WHERE series_code LIKE 'SP:strawberries:TEST%'"))

    with tx() as conn:
        ids = commodity_ids(conn)
        conn.execute(text("DELETE FROM price_observation WHERE source = 'kroger' AND variant LIKE 'TEST%'"))
        upsert_prices(conn, [dict(source="kroger", price_type="store_shelf", commodity_id=ids[slug], region_code="MW",
                                  obs_date=local_today() - timedelta(days=d), variant=f"TEST1|{d}lb", price=p,
                                  raw={"chain": "KROGER", "city": "Cincinnati", "state": "OH"})
                             for slug, p, d in (("bananas", 0.59, 1), ("bananas", 0.69, 3), ("lemons", 2.49, 1))])
    try:
        stores = client.get("/stores", params={"region": "MW"}).json()
        test_store = next(s for s in stores if s["id"] == "kroger:TEST1")
        assert test_store["items"] == 2 and "Cincinnati" in test_store["name"]
        assert all(s["id"] != "kroger:TEST1" for s in client.get("/stores", params={"region": "W"}).json())
        got = client.get("/stores/kroger:TEST1/prices").json()
        assert got["prices"] == {"bananas": 0.59, "lemons": 2.49}   # newest price per item
        ranked = client.post("/best-buys", json={"prices": got["prices"], "region": got["region"]}).json()
        assert len(ranked["best_buys"]) + len(ranked["others"]) == 2
        assert client.get("/stores/kroger:nope/prices").status_code == 404
    finally:
        with tx() as conn:
            conn.execute(text("DELETE FROM price_observation WHERE source = 'kroger' AND variant LIKE 'TEST%'"))


def test_live_store_prices_are_fetched_once_a_day_and_saved(monkeypatch):
    """A Kroger store the daily job doesn't sample is priced on demand, saved, and read back from the database."""
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso import nearby as NB
    from fso.api import app
    from fso.db import init_db, tx

    init_db()

    class Fake:
        calls = 0

        def location(self, lid):
            return {"locationId": lid, "chain": "RALPHS", "name": "Ralphs Test",
                    "address": {"city": "Los Angeles", "state": "CA"}}

        def products(self, term, lid):
            Fake.calls += 1
            if term != "bananas":
                return []
            return [{"description": "Banana", "categories": ["Produce"],
                     "items": [{"size": "1 lb", "soldBy": "WEIGHT", "price": {"regular": 0.69, "promo": 0.59}}]}]

    monkeypatch.setattr(NB, "_client", lambda: Fake())
    with tx() as conn:
        conn.execute(text("DELETE FROM price_observation WHERE source = 'kroger' AND variant LIKE 'LIVE1|%'"))
    try:
        client = TestClient(app)
        got = client.get("/stores/kroger:LIVE1/prices").json()
        assert got["prices"] == {"bananas": 0.59} and got["region"] == "W" and got["name"].startswith("Ralphs Test")
        first = Fake.calls
        client.get("/stores/kroger:LIVE1/prices")
        assert Fake.calls == first                     # the second request reads today's saved prices
    finally:
        with tx() as conn:
            conn.execute(text("DELETE FROM price_observation WHERE source = 'kroger' AND variant LIKE 'LIVE1|%'"))


def test_regions_without_their_own_bls_series_are_scaled_from_national_with_ads():
    """Drop recent regional BLS prices for strawberries (as BLS did in 2020): the regions get the national
    price scaled by their USDA ad gap, not the national price as is."""
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso import demo, model
    from fso.api import app
    from fso.db import init_db, tx

    init_db()
    demo.clear()
    demo.seed(years=4)
    with tx() as conn:
        conn.execute(text("""DELETE FROM price_observation po USING commodity c
                             WHERE c.id = po.commodity_id AND c.slug = 'strawberries' AND po.source = 'demo'
                               AND po.price_type = 'retail_avg' AND po.region_code IN ('NE', 'W')
                               AND po.obs_date > current_date - 400"""))
    model.train()
    rs = model.latest_model()[1].region_scale
    assert rs.enabled and rs.error < rs.baseline_error
    assert model.predict() == 45                       # 43 measured + 2 scaled
    client = TestClient(app)
    nat = {i["commodity"]: i for i in client.get("/items", params={"region": "US"}).json()}
    ne = {i["commodity"]: i for i in client.get("/items", params={"region": "NE"}).json()}
    s = ne["strawberries"]
    assert s["scaled_from"] == "US" and s["region"] == "NE"
    # demo Northeast prices run 10% above national; the scaled price should land near that, not at national
    assert 1.04 < s["fair_price"] / nat["strawberries"]["fair_price"] < 1.16
    assert "scaled_from" not in ne["bananas"]


def test_user_reported_prices_are_saved_shown_and_kept_out_of_stores():
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso.api import app
    from fso.db import init_db, tx

    init_db()
    client = TestClient(app)
    if not client.get("/items", params={"region": "MW"}).json():
        pytest.skip("no predictions (run test_end_to_end first)")
    with tx() as conn:
        conn.execute(text("DELETE FROM price_observation WHERE source = 'user'"))
    try:
        fair = {i["commodity"]: i["fair_price"] for i in client.get("/items", params={"region": "MW"}).json()}
        r = client.post("/reports", json={"store": "  Aldi   Main St ", "region": "MW",
                                          "prices": {"bananas": fair["bananas"], "lemons": fair["lemons"] * 20}}).json()
        assert r["saved"] == 1 and "lemons" in r["refused"]             # 20x the fair price: a typo
        assert client.post("/reports", json={"store": "Aldi", "region": "US", "prices": {"bananas": 0.5}}).status_code == 422
        got = client.get("/reports", params={"region": "MW"}).json()
        assert got["bananas"][0]["store"] == "Aldi Main St"
        assert client.get("/reports", params={"region": "W"}).json() == {}
        assert all(not s["id"].startswith("user:") for s in client.get("/stores").json())
    finally:
        with tx() as conn:
            conn.execute(text("DELETE FROM price_observation WHERE source = 'user'"))


def test_prune_keeps_newest_models_and_daily_strict_reports_failures(monkeypatch):
    import pickle

    from sqlalchemy import text
    from typer.testing import CliRunner

    from fso import cli, demo, model, pipeline
    from fso.db import info, init_db, prune_models, tx

    init_db()
    demo.clear()
    with tx() as conn:
        ids = [conn.execute(text("INSERT INTO model_run (kind, train_rows, artifact) VALUES ('naive', 1, :a) "
                                 "RETURNING id"), {"a": pickle.dumps(f"model {i}")}).scalar() for i in range(3)]
    assert prune_models(2) == 1
    assert model.latest_model() == (ids[-1], "model 2")
    assert prune_models(0) == 1  # always keeps at least the newest
    assert model.latest_model() == (ids[-1], "model 2")
    assert "saved model files: 1" in info()

    def boom():
        raise RuntimeError("source down")

    monkeypatch.setattr(pipeline, "SOURCES", {"bls_ap": boom})
    monkeypatch.setattr(pipeline.ams, "ingest", lambda **_: (0, 0))
    monkeypatch.setattr(pipeline.terminal, "ingest", lambda **_: (0, 0))
    monkeypatch.setattr(pipeline, "_has_prediction_for", lambda day: True)
    monkeypatch.setattr(pipeline.model, "predict", lambda day=None: 0)
    with tx() as conn:
        conn.execute(text("DELETE FROM ingest_run WHERE source = 'bls_ap'"))
    for _ in range(2):      # a short outage doesn't fail the run
        assert CliRunner().invoke(cli.app, ["daily", "--strict"]).exit_code == 0
    res = CliRunner().invoke(cli.app, ["daily", "--strict"])
    assert res.exit_code == 1
    assert "source keeps failing: bls_ap (3 runs in a row)" in res.output
    assert CliRunner().invoke(cli.app, ["daily"]).exit_code == 0
    demo.clear()


def test_predictions_from_recent_history_match_the_full_history():
    """predict() loads only recent rows; every input the model uses must be the same as with all of history."""
    import numpy as np
    import pandas as pd
    from sqlalchemy import text

    from fso import demo
    from fso import features as F
    from fso import region_scale as RS
    from fso.config import local_today
    from fso.db import commodity_ids, init_db, tx, upsert_covariates, upsert_prices

    init_db()
    demo.clear()
    demo.seed(years=4)
    rng = np.random.default_rng(3)
    today = pd.Timestamp(local_today())
    weeks = pd.date_range(today - pd.Timedelta(days=1400), today - pd.Timedelta(days=3), freq="7D")
    with tx() as conn:
        ids = commodity_ids(conn)
        markets = conn.execute(text("SELECT code FROM region WHERE code LIKE 'TM\\_%' ORDER BY code LIMIT 4")).scalars().all()
        rows = [dict(source="demo", price_type="wholesale", commodity_id=ids[slug], region_code=m, obs_date=w.date(),
                     variant=f"v{v}", price=round(float(np.exp(rng.normal(0, 0.2))), 4))
                for slug in ("bananas", "lemons", "grapefruit") for m in markets for v in range(3) for w in weeks
                if rng.random() < 0.7]
        # other packs and organic ads, which must not change which pack is used
        rows += [dict(source="demo", price_type="retail_advertised", commodity_id=ids["lemons"], region_code="AMS_SOUTHEAST",
                      obs_date=w.date(), variant=variant, price=9.0)
                 for w in weeks for variant in ("conventional||each", "organic||lb", "organic||2lb")]
        upsert_prices(conn, rows)
        upsert_covariates(conn, [dict(series_code=f"SP:{slug}:{s}", region_code="US", source="demo", obs_date=w.date(),
                                      value=round(float(np.exp(rng.normal(2, 0.2))), 3))
                                 for slug in ("bananas", "lettuce_iceberg") for s in range(3) for w in weeks])
        # grapefruit: last BLS price months old, so the look-back to the anchor month is as long as it gets
        conn.execute(text("""DELETE FROM price_observation WHERE source = 'demo' AND price_type = 'retail_avg'
                             AND commodity_id = :g AND obs_date > :d"""),
                     {"g": ids["grapefruit"], "d": (today - pd.Timedelta(days=140)).date()})
    full, recent = F.load_frames(), F.load_recent_frames(today)
    assert len(recent["prices"]) < len(full["prices"]) / 2 and len(recent["cov"]) < len(full["cov"]) / 5
    a, b = (F.prediction_rows(f, today, F.MAX_OLD_ANCHOR_AGE_DAYS) for f in (full, recent))
    assert len(a) == 45 and a[["wholesale_since_anchor", "ship_since_anchor", "ship_trend"]].notna().any().all()
    pd.testing.assert_frame_equal(a[F.FEATURES + ["anchor_date", "anchor_price"]],
                                  b[F.FEATURES + ["anchor_date", "anchor_price"]])
    at = a[a.region_code != "US"].rename(columns={"target_date": "date"})[["commodity_id", "region_code", "date"]]
    pd.testing.assert_series_equal(RS.factors(RS.ad_gaps(full["prices"]), at, 52),
                                   RS.factors(RS.ad_gaps(recent["prices"]), at, 52))
    demo.clear()


def test_item_bls_skipped_for_months_is_kept_with_a_wider_range_and_a_label(monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso import demo, model
    from fso.api import app
    from fso.config import local_today
    from fso.db import init_db, tx

    init_db()
    demo.clear()
    demo.seed(years=5)
    monkeypatch.setattr(model, "MIN_ROWS_FOR_LGBM", 10**9)     # skip the slow parts of training that don't matter here
    monkeypatch.setattr(model.SR, "choose_window", lambda spreads: (1, 0, {}))
    model.train()
    client = TestClient(app)
    items = lambda r: {i["commodity"]: i for i in client.get("/items", params={"region": r}).json()}
    width = lambda i: i["normal_range"][1] / i["normal_range"][0]
    model.predict()
    before = items("US")
    assert not any(i.get("older_data") for i in before.values())
    drop = text("""DELETE FROM price_observation po USING commodity c
                   WHERE c.id = po.commodity_id AND po.source = 'demo' AND po.price_type = 'retail_avg'
                     AND ((c.slug = 'grapefruit' AND po.region_code <> 'S') OR (c.slug = 'lemons' AND po.region_code = 'W'))
                     AND po.obs_date > CAST(:today AS date) - CAST(:days AS int)""")
    with tx() as conn:
        conn.execute(drop, {"today": local_today(), "days": 110})
        conn.execute(text("DELETE FROM prediction"))
    model.predict()
    us, south, west = items("US"), items("S"), items("W")
    assert us["grapefruit"]["older_data"] and width(us["grapefruit"]) > width(before["grapefruit"])
    assert "older_data" not in south["grapefruit"] and "older_data" not in us["bananas"]
    # the West has an old lemon price of its own, but the national one is newer
    assert "older_data" not in west["lemons"] and (west["lemons"].get("scaled_from") or west["lemons"].get("region_from"))
    with tx() as conn:
        conn.execute(drop, {"today": local_today(), "days": 185})
        conn.execute(text("DELETE FROM prediction"))
    model.predict()
    assert "grapefruit" not in items("US") and "grapefruit" in items("S")
    demo.clear()


def test_morning_run_only_collects_and_evening_run_predicts(monkeypatch):
    from typer.testing import CliRunner

    from fso import cli, model, pipeline
    from fso.db import init_db

    init_db()
    predicted, trained = [], []
    monkeypatch.setattr(pipeline, "ingest_all", lambda: 5)
    monkeypatch.setattr(pipeline, "_has_prediction_for", lambda day: bool(predicted))
    monkeypatch.setattr(model, "predict", lambda day=None: predicted.append(day) or 45)
    monkeypatch.setattr(model, "train", lambda: trained.append(1) or 1)
    monkeypatch.setattr(model, "has_model", lambda: True)
    run = lambda *args: CliRunner().invoke(cli.app, ["daily", "--strict", *args]).exit_code
    assert run("--collect-only") == 0 and not predicted and not trained
    assert run() == 0 and predicted == [pipeline.local_today()] and not trained
    monkeypatch.setattr(model, "has_model", lambda: False)     # a new setup doesn't wait for the evening
    assert run("--collect-only") == 0 and len(predicted) == 2 and trained
