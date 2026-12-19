"""HTTP helper with retries for flaky free APIs.

GitHub's hosted runners sometimes stall on a TLS handshake (the 2026-12-18 and 12-19 daily runs both lost the
Open-Meteo download to `ConnectTimeout: The handshake operation timed out`, and one also timed out on its own git
checkout). One retry after a short pause almost always gets through, so network errors, 429 and 5xx are retried
with backoff instead of failing the whole source.
"""
import logging
import time

import httpx

log = logging.getLogger("fso.ingest.fetch")

RETRY_STATUS = {429, 500, 502, 503, 504}


def timeout(total: float) -> httpx.Timeout:
    """Give up on a stalled connect or handshake after 15 s (then retry), but allow slow reads up to `total`."""
    return httpx.Timeout(total, connect=min(15.0, total))


def get(client: httpx.Client, url: str, *, attempts: int = 4, backoff: float = 5.0, sleep=time.sleep,
        **kwargs) -> httpx.Response:
    """GET with up to `attempts` tries, waiting backoff, 2x backoff, 4x backoff... between them."""
    for attempt in range(1, attempts + 1):
        try:
            r = client.get(url, **kwargs)
            if r.status_code not in RETRY_STATUS or attempt == attempts:
                r.raise_for_status()
                return r
            reason = f"HTTP {r.status_code}"
        except httpx.TransportError as e:  # connect/read timeouts, TLS and connection errors
            if attempt == attempts:
                raise
            reason = f"{type(e).__name__}: {e}"
        wait = backoff * 2 ** (attempt - 1)
        log.warning("%s failed (%s), retry %d/%d in %.0f s", url, reason, attempt, attempts - 1, wait)
        sleep(wait)
    raise AssertionError("unreachable")
