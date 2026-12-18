"""End-to-end against a real Postgres: seed synthetic data, train, predict, query the API.
Skipped unless FSO_TEST_DB=1 (it wipes demo data and predictions in DATABASE_URL)."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("FSO_TEST_DB") != "1", reason="set FSO_TEST_DB=1 to run")


def test_end_to_end():
    from fastapi.testclient import TestClient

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


def test_web_page_and_store_endpoints():
    """The web page's endpoints: items with verdicts, the store picker, and a store's prices."""
    from datetime import date, timedelta

    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fso.api import app
    from fso.db import commodity_ids, tx, upsert_prices

    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200 and "Fruit Salad Optimizer" in page.text
    assert client.get("/manifest.webmanifest").json()["start_url"] == "/"
    assert client.get("/icon.svg").headers["content-type"].startswith("image/svg")
    if not client.get("/prices").json():
        pytest.skip("no predictions (run test_end_to_end first)")
    items = client.get("/items", params={"region": "MW"}).json()
    assert {"fair_price", "normal_range", "category"} <= set(items[0])

    with tx() as conn:
        ids = commodity_ids(conn)
        conn.execute(text("DELETE FROM price_observation WHERE source = 'kroger' AND variant LIKE 'TEST%'"))
        upsert_prices(conn, [dict(source="kroger", price_type="store_shelf", commodity_id=ids[slug], region_code="MW",
                                  obs_date=date.today() - timedelta(days=d), variant=f"TEST1|{d}lb", price=p,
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
