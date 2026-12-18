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
    res = CliRunner().invoke(cli.app, ["daily", "--strict"])
    assert res.exit_code == 1
    assert "source failed: bls_ap" in res.output
    assert CliRunner().invoke(cli.app, ["daily"]).exit_code == 0
    demo.clear()
