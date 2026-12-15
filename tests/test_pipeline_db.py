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
    assert model.predict() == 50  # 10 commodities x 5 regions
    client = TestClient(app)
    body = client.get("/check", params={"commodity": "bananas", "price": 0.01, "region": "MW"}).json()
    assert body["verdict"] == "great deal" and body["region"] == "MW"
    assert len(client.get("/prices", params={"region": "S"}).json()) == 10
