"""Best buys: given shelf prices at one store, which items are the best value right now? (The "fruit salad optimizer".)

Each item gets two scores that answer the two questions a shopper has:

- **store_percentile** (`fso.model.rate_price`): is this store overcharging me? Where the shelf price sits among
  what stores in the region charge today.
- **usual_percentile** (`fso.seasonal.rate_vs_usual`): is this item pricey right now? Where today's fair price sits
  among past years at this time of year, after inflation.

They are combined into one **value_percentile**: where the shelf price sits among what you'd pay at a random store
in a typical year at this time of year. In log terms, that price is usual level + this year's deviation + this
store's deviation. The two deviations are independent (one is about the market, the other about the store), so
their spreads add as squares, the same rule used for the store range. Below the usual level the store's downward
spread is used, above it the upward one, so the lopsidedness of store prices carries through.

Ranking by value_percentile puts first the item that is the biggest bargain relative to its own normal price. That
makes items with very different prices and volatility comparable: a 10% discount on bananas (whose price barely
moves) is rarer, and so a better find, than a 10% discount on strawberries.
"""
import numpy as np
from scipy.special import ndtr
from sqlalchemy import text

from fso.db import tx
from fso.features import MAX_ANCHOR_AGE_DAYS
from fso.model import TIERS, rate_price
from fso.seasonal import rate_vs_usual
from fso.store_range import band

Z80 = 1.2816
MAX_PREDICTION_AGE_DAYS = 7
VALUE_TIERS = tuple(zip((c for c, _ in TIERS), ("excellent value", "good value", "fair", "poor value", "skip it")))
TOP_QUARTILE = 75   # "dearer than three quarters of stores / years": the same landmark as the verdict tiers


def rate_value(price: float, low: float, fair: float, high: float, usual: float | None,
               usual_sigma: float | None) -> dict:
    """Combined value of a shelf price. Without a usual level (too little history) it is the store percentile."""
    s_down = max(np.log(fair / low), 1e-9) / Z80
    s_up = max(np.log(high / fair), 1e-9) / Z80
    center, y = (fair, 0.0) if usual is None or usual_sigma is None else (usual, usual_sigma)
    z = np.log(price / center)
    z = z / np.hypot(s_down, y) if z < 0 else z / np.hypot(s_up, y)
    pct = float(ndtr(z)) * 100
    verdict = next(name for cut, name in VALUE_TIERS if round(pct, 1) <= cut)
    out = {"value_percentile": round(pct), "value_verdict": verdict}
    if usual is not None:
        out["vs_usual_price_pct"] = round((price / usual - 1) * 100, 1)
    return out


def advice(store_pct: float, usual_pct: float | None) -> str | None:
    """Which of the shopper's two options fits: go to another store, or skip the item for now."""
    store_high = store_pct > TOP_QUARTILE
    market_high = usual_pct is not None and usual_pct > TOP_QUARTILE
    if store_high and market_high:
        return "pricey everywhere right now, and dearer here than at most stores: skip it or swap it"
    if market_high:
        return "pricey everywhere right now: another store won't help much, consider skipping or swapping it"
    if store_high:
        return "this store charges more than most: it's likely cheaper elsewhere"
    return None


def _pooled_store_spread() -> tuple[float, float] | None:
    """The all-items store spread (below, above; log units) of the newest trained model, if it has one."""
    with tx() as conn:
        got = conn.execute(text("""SELECT metrics->'store_spread'->>'pooled_down', metrics->'store_spread'->>'pooled_up',
                                          metrics->'store_spread'->>'scale'
                                   FROM model_run WHERE metrics->'store_spread' IS NOT NULL ORDER BY id DESC LIMIT 1""")).first()
    if not got or got[0] is None or float(got[0]) + float(got[1]) <= 0:
        return None
    k = float(got[2]) if got[2] is not None else 1.0
    return float(got[0]) * k, float(got[1]) * k


def fill_store_range(row: dict, nat: dict | None, pooled: tuple[float, float] | None) -> None:
    """Give a row without a store range one, so the normal range is never just the narrow fair-price band
    (p10-p90 only says how sure we are about the average, not how far stores differ). First choice: the national
    row's store range, as a ratio to its fair price (store spread is about the same in every region). Else the
    newest model's all-items store spread, combined with this row's own band. The range is never narrower than
    the row's own p10-p90."""
    if row.get("store_low") is not None and row.get("store_high") is not None:
        return
    p10, p50, p90 = row["p10"], row["p50"], row["p90"]
    if nat and nat.get("store_low") is not None and nat.get("store_high") is not None:
        lo, hi = p50 * nat["store_low"] / nat["p50"], p50 * nat["store_high"] / nat["p50"]
        row["store_range_from"] = "US"
    elif pooled:
        lo, hi = band(p10, p50, p90, *pooled)
        row["store_range_from"] = "all items"
    else:
        lo, hi = p10, p90
    row["store_low"], row["store_high"] = float(min(lo, p10)), float(max(hi, p90))


def normal_range(row: dict) -> tuple[float, float]:
    """10th-90th percentile of what stores charge (see fill_store_range for rows without one)."""
    low = row["store_low"] if row.get("store_low") is not None else row["p10"]
    high = row["store_high"] if row.get("store_high") is not None else row["p90"]
    return low, high


def latest_rows(region: str) -> dict[str, dict]:
    """Newest prediction per item for `region`, falling back to the national row when the region has none.
    When the regional row has no usual level, the national ratio of fair price to usual is used instead (a
    relative measure, so it carries over between regions)."""
    with tx() as conn:
        rows = conn.execute(text(f"""SELECT * FROM latest_prediction WHERE region_code IN (:r, 'US')
                                     AND target_date >= current_date - {MAX_PREDICTION_AGE_DAYS}"""),
                            {"r": region}).mappings().all()
    by = {}
    for r in rows:
        by.setdefault(r["commodity"], {})[r["region_code"]] = {k: (float(v) if k in (
            "p10", "p50", "p90", "store_low", "store_high", "usual", "usual_sigma", "region_factor") and v is not None
            else v)
            for k, v in r.items()}
    out = {}
    pooled = None
    if any(r.get("store_low") is None for regs in by.values() for r in regs.values()):
        pooled = _pooled_store_spread()
    for slug, regs in by.items():
        if region not in regs and "US" not in regs:
            continue
        row = dict(regs.get(region) or regs["US"])
        if region != "US" and region not in regs:
            row["region_from"] = "US"            # no regional price, not even a scaled one: national as is
        nat = regs.get("US")
        if row.get("usual") is None and nat and nat.get("usual") is not None:
            row["usual"] = row["p50"] * nat["usual"] / nat["p50"]
            row["usual_sigma"] = nat["usual_sigma"]
            row["usual_from"] = "US"
        fill_store_range(row, nat if row["region_code"] != "US" else None, pooled)
        out[slug] = row
    return out


def assess(row: dict, price: float | None) -> dict:
    """All scores for one item. With no shelf price, only the vs-usual part."""
    p50 = row["p50"]
    low, high = normal_range(row)
    out = {"commodity": row["commodity"], "name": row["commodity_name"], "category": row["category"],
           "unit": row["unit"], "region": row["region_code"], "fair_price": round(p50, 2)}
    if row.get("scaled_from"):
        out["scaled_from"] = row["scaled_from"]
        out["region_factor"] = round(row["region_factor"], 3)
    elif row.get("region_from"):
        out["region_from"] = row["region_from"]
    if row.get("store_range_from"):
        out["store_range_from"] = row["store_range_from"]
    usual = row.get("usual")
    if usual is not None:
        out.update(rate_vs_usual(p50, usual, row["usual_sigma"]))
        if row.get("usual_from"):
            out["usual_from"] = row["usual_from"]
    anchor = row.get("anchor_date")
    if anchor and (row["target_date"] - anchor).days > MAX_ANCHOR_AGE_DAYS:
        out["older_data"] = True             # BLS has skipped this item for months: wider range, label it
    if price is not None:
        out["your_price"] = price
        r = rate_price(price, low, p50, high)
        out.update(verdict=r["verdict"], store_percentile=r["store_percentile"],
                   vs_fair_price_pct=r["vs_fair_price_pct"])
        out.update(rate_value(price, low, p50, high, usual, row.get("usual_sigma")))
        out["advice"] = advice(r["store_percentile"], out.get("usual_percentile"))
    return out


def rank(rows: dict[str, dict], prices: dict[str, float] | None = None, top: int = 5,
         category: str | None = None) -> dict:
    """Best buys first. With shelf prices: by value_percentile (then by % below usual). Without: what is cheapest
    relative to its usual price this time of year, by usual_percentile (no store information)."""
    prices = prices or {}
    unknown = sorted(set(prices) - set(rows))
    picked = [s for s in rows if (not prices or s in prices) and (not category or rows[s]["category"] == category)]
    items = [assess(rows[s], prices.get(s)) for s in picked]
    if prices:
        key = lambda i: (i["value_percentile"], i.get("vs_usual_price_pct", i["vs_fair_price_pct"]))
    else:
        items = [i for i in items if "usual_percentile" in i]
        key = lambda i: (i["usual_percentile"], i["vs_usual_pct"])
    items.sort(key=key)
    # An item dearer than three quarters of the comparison is never called a best buy, even if fewer than `top`
    # items qualify: it stays in `others`, with advice on whether another store or skipping it would help.
    score = "value_percentile" if prices else "usual_percentile"
    best = [i for i in items if i[score] <= TOP_QUARTILE][:top]
    return {"ranked_by": score, "best_buys": best, "others": [i for i in items if i not in best],
            "no_current_price_for": unknown}
