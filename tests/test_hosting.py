"""The password gate for a public host (APP_PASSWORD) and the PORT setting for `fso serve`."""
import base64

from fastapi.testclient import TestClient

from fso.api import app
from fso.config import settings


def _basic(password, user="me"):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


def test_no_password_on_the_laptop(monkeypatch):
    monkeypatch.setattr(settings, "app_password", None)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/ping").json() == {"ok": True}


def test_password_gate(monkeypatch):
    monkeypatch.setattr(settings, "app_password", "s3cret")
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Basic")
    assert client.get("/", headers=_basic("wrong")).status_code == 401
    assert client.get("/", headers={"Authorization": "Basic not-base64!"}).status_code == 401
    assert client.post("/reports", json={}).status_code == 401  # no writes without the password
    page = client.get("/", headers=_basic("s3cret", user="anything"))
    assert page.status_code == 200 and "Fruit Salad Optimizer" in page.text
    # the health check and the home-screen files stay open
    assert client.get("/ping").status_code == 200
    assert client.get("/manifest.webmanifest").status_code == 200
    assert client.get("/icon.svg").status_code == 200


def test_serve_reads_port(monkeypatch):
    from typer.testing import CliRunner

    import uvicorn
    from fso.cli import app as cli

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    monkeypatch.setenv("PORT", "10000")
    assert CliRunner().invoke(cli, ["serve"]).exit_code == 0
    assert seen["port"] == 10000
