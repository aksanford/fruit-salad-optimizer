"""Free, keyless series that affect supply: drought in the growing states, and the peso exchange rate.

* U.S. Drought Monitor (University of Nebraska / USDA / NOAA), state statistics, weekly: the Drought Severity
  and Coverage Index (DSCI, 0 = no drought anywhere in the state, 500 = all of it in exceptional drought),
  stored as `DSCI:<state>`. Maps are dated Tuesday and published Thursday.
* Mexican pesos per US dollar (Federal Reserve H.10 noon buying rate, from FRED), daily, as `FX_MXN`. A weaker
  peso makes Mexican produce (tomatoes, berries, lemons, avocados) cheaper in dollars.
"""
import csv
import io
import time
from datetime import date, timedelta

import httpx

from fso import catalog
from fso.config import settings
from fso.db import tx, upsert_covariates
from fso.ingest.base import last_obs_date

DROUGHT_URL = ("https://usdmdataservices.unl.edu/api/StateStatistics/GetDroughtSeverityStatisticsByAreaPercent"
               "?aoi={state}&startdate={start:%m/%d/%Y}&enddate={end:%m/%d/%Y}&statisticsType=2")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def _get(url: str, attempts: int = 4, **kw) -> httpx.Response:
    for attempt in range(attempts):
        try:
            r = httpx.get(url, timeout=settings.http_timeout, follow_redirects=True, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            err: Exception = httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            err = e
        if attempt == attempts - 1:
            raise err
        time.sleep(5 * 2 ** attempt)
    raise RuntimeError("unreachable")


def parse_drought(payload: list[dict], state: str) -> list[dict]:
    """Area percentages -> DSCI. With categorical statistics (share of the state in exactly D0, D1 ... D4) the
    DSCI is 1*D0 + 2*D1 + ... + 5*D4; with cumulative ones (D0 and worse, D1 and worse ...) it is their plain sum.
    Both give the same number; the layout is told apart by whether 'none' + the categories add up to 100."""
    rows = []
    for r in payload:
        try:
            v = [float(r[k]) for k in ("d0", "d1", "d2", "d3", "d4")]
            none = float(r.get("none") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        dsci = sum((i + 1) * c for i, c in enumerate(v)) if abs(none + sum(v) - 100) < 1 else sum(v)
        d = date.fromisoformat(str(r["mapDate"])[:10])
        rows.append(dict(series_code=f"DSCI:{state}", region_code="US", obs_date=d, value=round(dsci, 2),
                         source="drought_monitor"))
    return rows


def ingest_drought() -> tuple[int, int]:
    end = date.today()
    last = last_obs_date("covariate_observation", "drought_monitor")
    start = end - timedelta(days=365 * settings.history_years) if last is None else last - timedelta(days=28)
    total = changed = 0
    for state in sorted({s for states in catalog.DROUGHT_STATES.values() for s in states}):
        r = _get(DROUGHT_URL.format(state=catalog.STATE_FIPS[state], start=start, end=end), headers={"Accept": "application/json"})
        rows = parse_drought(r.json(), state)
        with tx() as conn:
            changed += upsert_covariates(conn, rows)
        total += len(rows)
    return total, changed


def parse_fred(text: str, code: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        d, v = r.get("observation_date") or r.get("DATE"), list(r.values())[-1]
        try:
            rows.append(dict(series_code=code, region_code="US", obs_date=date.fromisoformat(d), value=float(v),
                             source="fred"))
        except (TypeError, ValueError):
            continue   # FRED writes '.' or '' for holidays
    return rows


def ingest_fx() -> tuple[int, int]:
    last = last_obs_date("covariate_observation", "fred")
    start = date.today() - timedelta(days=365 * settings.history_years) if last is None else last - timedelta(days=14)
    r = _get(FRED_URL.format(series="DEXMXUS") + f"&cosd={start:%Y-%m-%d}")
    rows = parse_fred(r.text, "FX_MXN")
    if not rows:
        raise RuntimeError(f"FRED returned no rows (first bytes: {r.text[:80]!r})")
    with tx() as conn:
        return len(rows), upsert_covariates(conn, rows)
