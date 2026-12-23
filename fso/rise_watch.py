"""Early warning that an item's store price may rise soon: its shipping-point prices jumped in the last 4 weeks.

Shipping-point (F.O.B.) prices are what packers and importers charge when produce leaves the growing area. Store
prices follow them with a lag. In the 2016-2026 test (docs/methodology.md, section 2), a rise of 20% or more over
4 weeks was followed by a 10%+ rise in the national BLS store price the next month 26% of the time, against 6%
for any month, and the warning came before 32 of the 42 such jumps it could be scored on. The signal fades after
about 4 weeks, so a rise measured on weeks more than 3 weeks old is not shown.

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

THRESHOLD_LOG = 0.20          # 4-week rise of the chained index, in log points (0.20 = +22%)
WEEKS = 4
MAX_AGE_DAYS = 21             # newest shipping-point week must have ended within this many days
WARN_ITEMS = ("lettuce_iceberg", "lettuce_romaine", "strawberries", "tomatoes_field")


def changes(sp: pd.DataFrame, today: date) -> dict[str, dict]:
    """sp: covariate rows (series_code 'SP:<slug>:<key>', obs_date = week end, value). Returns, per item slug,
    the 4-week change of its chained index up to the newest complete week, and whether to warn (a WARN_ITEMS item
    over the threshold)."""
    if sp.empty:
        return {}
    sp = sp.assign(obs_date=pd.to_datetime(sp.obs_date))
    sp = sp[sp.obs_date < pd.Timestamp(today)]               # a week still in progress is incomplete
    parts = sp.series_code.str.split(":", n=2)
    q = sp.assign(slug=parts.str[1], series=parts.str[2], price=sp.value)
    idx = F.chained_index(q, ["slug"])
    out = {}
    for slug, g in idx.groupby("slug"):
        g = g.set_index("obs_date").idx.sort_index()
        newest = g.index.max()
        then = g.loc[:newest - pd.Timedelta(weeks=WEEKS)]
        if (pd.Timestamp(today) - newest).days > MAX_AGE_DAYS or then.empty \
                or (newest - then.index.max()).days > WEEKS * 7 + 7:
            continue
        d = float(g.iloc[-1] - then.iloc[-1])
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
