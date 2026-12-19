import httpx
import pytest

from fso.ingest import fetch


def _client(responses):
    """A client whose requests get the next item of `responses`: a status code, or an exception to raise."""
    calls = []

    def handler(request):
        calls.append(request)
        item = responses[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return httpx.Response(item, json={"ok": True})

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_retries_a_stalled_tls_handshake():
    client, calls = _client([httpx.ConnectTimeout("_ssl.c:1018: The handshake operation timed out"), 200])
    waits = []
    r = fetch.get(client, "https://example.test/a", sleep=waits.append)
    assert r.status_code == 200 and len(calls) == 2 and waits == [5.0]


def test_retries_429_and_5xx_with_growing_waits():
    client, calls = _client([429, 503, 200])
    waits = []
    assert fetch.get(client, "https://example.test/a", sleep=waits.append).status_code == 200
    assert waits == [5.0, 10.0]


def test_gives_up_after_the_last_attempt():
    client, calls = _client([httpx.ConnectTimeout("x")] * 3)
    with pytest.raises(httpx.ConnectTimeout):
        fetch.get(client, "https://example.test/a", attempts=3, sleep=lambda s: None)
    assert len(calls) == 3


def test_does_not_retry_a_client_error():
    client, calls = _client([404, 200])
    with pytest.raises(httpx.HTTPStatusError):
        fetch.get(client, "https://example.test/a", sleep=lambda s: None)
    assert len(calls) == 1


def test_short_connect_timeout():
    t = fetch.timeout(60.0)
    assert t.connect == 15.0 and t.read == 60.0
