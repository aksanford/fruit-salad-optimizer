"""When `fso daily --strict` reports a failing source, and that the EIA download is retried."""
from contextlib import nullcontext

import httpx

from fso.ingest import eia, fetch
from fso.pipeline import lasting_failures


def test_only_repeated_failures_are_reported_then_weekly():
    n_failed = lambda n: lasting_failures({"eia": ["failed"] * n + ["ok", "failed", "failed"]})
    assert n_failed(0) == n_failed(1) == n_failed(2) == []
    assert n_failed(3) == ["eia (3 runs in a row)"]
    assert [n for n in range(1, 32) if n_failed(n)] == [3, 17, 31]


def test_eia_download_is_retried_after_a_timeout(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.url)
        if len(calls) == 1:
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        return httpx.Response(200, json={"response": {"data": []}})

    real = httpx.Client
    monkeypatch.setattr(eia.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setitem(fetch.get.__kwdefaults__, "sleep", lambda s: None)
    monkeypatch.setattr(eia.settings, "eia_api_key", "k")
    monkeypatch.setattr(eia, "last_obs_date", lambda *a: None)
    monkeypatch.setattr(eia, "upsert_covariates", lambda conn, rows: 0)
    monkeypatch.setattr(eia, "tx", nullcontext)
    assert eia.ingest() == (0, 0)
    assert len(calls) == 2 and calls[1].params["frequency"] == "weekly"
