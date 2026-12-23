"""Early warning that an item's store price may rise soon: its shipping-point prices jumped in the last 4 weeks.

Shipping-point (F.O.B.) prices are what packers and importers charge when produce leaves the growing area. Store
prices follow them with a lag. The signal fades after about 4 weeks, so a rise measured on weeks more than 3
weeks old is not shown.

The threshold is a 4-week rise of 40 log points (+49%). In the 2017-2026 test on the four warned items
(docs/methodology.md, section 2; rerun with `fso rise-backtest`), it fired 66 times; the national BLS store price
then rose 10% or more that month 39% of the time (11% for any month), rose 5% or more 62% of the time, and fell
14% of the time. It came before 26 of the 43 such jumps. The earlier threshold of 20 log points (+22%) caught 31
but fired 115 times, and only 27% of those were followed by a 10% jump. Requiring wholesale or advertised prices
to agree, or the rise to still be going on, did no better than the higher threshold alone.

Only items where such jumps actually happen get the warning: 41 of the 42 jumps were lettuce, strawberries or
tomatoes. Oranges, grapefruit and potatoes had none in ten years, and lemons one, so a warning there would be a
false alarm. The pooled odds above are not shown to shoppers, because they differ by item.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso import features as F
from fso.config import local_today
from fso.db import tx

THRESHOLD_LOG = 0.40          # 4-week rise of the chained index, in log points (0.40 = +49%)
WEEKS = 4
MAX_AGE_DAYS = 21             # newest shipping-point week must have ended within this many days
WARN_ITEMS = ("lettuce_iceberg", "lettuce_romaine", "strawberries", "tomatoes_field")


def _index(sp: pd.DataFrame) -> pd.DataFrame:
    """Chained weekly log index per item slug from 'SP:<slug>:<key>' covariate rows."""
    sp = sp.assign(obs_date=pd.to_datetime(sp.obs_date))
    parts = sp.series_code.str.split(":", n=2)
    return F.chained_index(sp.assign(slug=parts.str[1], series=parts.str[2], price=sp.value), ["slug"])


def _change(g: pd.Series, today: pd.Timestamp) -> tuple[float, pd.Timestamp] | None:
    """4-week change of one item's index (indexed by week end) up to its newest complete week before `today`,
    or None when that week is too old or there is no week 4 weeks before it."""
    g = g[g.index < today]
    if g.empty:
        return None
    newest = g.index.max()
    then = g.loc[:newest - pd.Timedelta(weeks=WEEKS)]
    if (today - newest).days > MAX_AGE_DAYS or then.empty or (newest - then.index.max()).days > WEEKS * 7 + 7:
        return None
    return float(g.iloc[-1] - then.iloc[-1]), newest


def changes(sp: pd.DataFrame, today: date) -> dict[str, dict]:
    """sp: covariate rows (series_code 'SP:<slug>:<key>', obs_date = week end, value). Returns, per item slug,
    the 4-week change of its chained index up to the newest complete week, and whether to warn (a WARN_ITEMS item
    over the threshold)."""
    if sp.empty:
        return {}
    sp = sp[pd.to_datetime(sp.obs_date) < pd.Timestamp(today)]  # a week still in progress is incomplete
    out = {}
    for slug, g in _index(sp).groupby("slug"):
        c = _change(g.set_index("obs_date").idx.sort_index(), pd.Timestamp(today))
        if c is None:
            continue
        d, newest = c
        out[slug] = {"warning": slug in WARN_ITEMS and d >= THRESHOLD_LOG, "shipping_point_change_pct": round((np.exp(d) - 1) * 100, 1),
                     "weeks": WEEKS, "as_of": newest.date().isoformat()}
    return out


def signals(today: date | None = None) -> dict[str, dict]:
    today = today or local_today()
    since = today - timedelta(weeks=WEEKS + 10)
    with tx() as conn:
        sp = pd.read_sql(text("""SELECT series_code, obs_date, value FROM covariate_observation
                                 WHERE series_code LIKE :p AND obs_date >= :d"""), conn,
                         params={"p": "SP:%", "d": since})
    return {s: v for s, v in changes(sp, today).items() if s in catalog.COMMODITY_BY_SLUG}


def backtest(sp: pd.DataFrame, bls: pd.DataFrame, thresholds=(0.2, 0.25, 0.3, 0.35, 0.4, 0.5)) -> pd.DataFrame:
    """How the warning would have done. For each WARN_ITEMS item and BLS month, the 4-week shipping-point change
    as of the 1st of the month (two weeks before the BLS mid-month date, the best lead found) is compared with the
    month's change in the national BLS price. sp: 'SP:' covariate rows (all history). bls: slug, obs_date, price
    (national). Returns one row per threshold: alerts, jumps caught, and what share of alerts were followed by a
    10%+ rise, a 5%+ rise, or a fall."""
    idx = _index(sp)
    rows = []
    for slug in WARN_ITEMS:
        g = idx[idx.slug == slug].set_index("obs_date").idx.sort_index()
        b = bls[bls.slug == slug].assign(obs_date=lambda x: pd.to_datetime(x.obs_date)).set_index("obs_date").price
        b = b.sort_index().astype(float)
        for t in b.index:
            prev = t - pd.DateOffset(months=1)
            c = _change(g, pd.Timestamp(t.year, t.month, 1)) if prev in b.index else None
            if c is not None:
                rows.append({"slug": slug, "month": t, "sp4": c[0], "ret": float(np.log(b[t] / b[prev]))})
    m = pd.DataFrame(rows)
    if m.empty:
        return pd.DataFrame()
    jump = m.ret >= np.log(1.10)
    out = []
    for th in thresholds:
        a = m.sp4 >= th
        out.append({"threshold_log": th, "rise_pct": round((np.exp(th) - 1) * 100), "months": len(m),
                    "alerts": int(a.sum()), "jumps_caught": int((a & jump).sum()), "jumps": int(jump.sum()),
                    "then_up_10pct": (m.ret[a] >= np.log(1.10)).mean(), "then_up_5pct": (m.ret[a] >= np.log(1.05)).mean(),
                    "then_fell": (m.ret[a] < 0).mean()})
    return pd.DataFrame(out)


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All shipping-point rows of the warned items and their national BLS prices, for backtest()."""
    with tx() as conn:
        sp = pd.read_sql(text("SELECT series_code, obs_date, value FROM covariate_observation WHERE series_code LIKE 'SP:%'"),
                         conn)
        bls = pd.read_sql(text("""SELECT c.slug, p.obs_date, p.price FROM price_observation p JOIN commodity c ON c.id = p.commodity_id
                                  WHERE p.source = 'bls_ap' AND p.region_code = 'US' AND p.variant = ''"""), conn)
    return sp, bls
