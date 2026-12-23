"""Feature engineering. Everything is computed "as of" a target date so training never sees the future.

A training example says: given the retail price we knew at `anchor_date`, plus wholesale, advertised,
CPI, diesel and weather signals available before `target_date`, what is the retail price on `target_date`?
The model predicts log(price / anchor_price), which lets one model pool all commodities and regions.
"""
import numpy as np
import pandas as pd
from sqlalchemy import text

from fso import catalog
from fso.db import tx

RETAIL_SOURCES = ("bls_ap", "demo")
CPI_PUBLICATION_LAG = pd.Timedelta(days=30)
# BLS publishes a month about 2 weeks after it ends, so on any day the newest price is 30-75 days old. Training
# anchors 1-3 months back. Anything older than this is a gap (seasonal item off the shelf, or a series BLS
# discontinued) and is not used as an anchor: predicting from a 2017 price is worse than predicting nothing.
MAX_ANCHOR_AGE_DAYS = 100
# When BLS skips an item for a few months (too few stores stocked it), its last price is still the best starting
# point there is. Up to this age it is used for predictions, never for training, with a wider range (`gap_sigma`),
# and the app labels it "older data".
MAX_OLD_ANCHOR_AGE_DAYS = 180
# How much history one day's prediction needs (`load_recent_frames`). The as-of joins look back at most 180 days
# to the anchor month plus a few weekly quotes before it; the yearly ratios need a year and a bit.
RECENT_DAYS = {"wholesale": 365, "SP:": 365, "WX_": 100, "other": 800}
# The inputs the model was trained on before wholesale prices were ingested (`wholesale_trend` was always empty).
# Models saved before v0.4 have no feature list of their own and use this one.
LEGACY_FEATURES = [
    "commodity_code", "region_code_n", "gap_days", "doy_sin", "doy_cos", "log_anchor",
    "anchor_vs_last_year", "adv_ratio", "adv_trend", "wholesale_trend", "cpi_fv_yoy", "cpi_food_yoy",
    "diesel_yoy", "wx_precip_60d", "wx_heat_days_60d", "wx_frost_days_60d",
]
BASE_FEATURES = [f for f in LEGACY_FEATURES if f != "wholesale_trend"]
# Optional groups of inputs. A group is used (listed in KEPT_GROUPS) only if the rolling backtest
# (`fso backtest`) shows it helps; docs/methodology.md, section 2, has the results. `FEATURES` is what
# `fso train` uses.
WHOLESALE_FEATURES = ["wholesale_since_anchor", "wholesale_trend"]
PPI_FEATURES = ["ppi_1m", "ppi_since_anchor"]
SHIPPING_FEATURES = ["ship_since_anchor", "ship_trend"]
MOVEMENT_FEATURES = ["move_yoy", "move_trend"]
IMPORT_FEATURES = ["imp_share", "imp_yoy"]
TRUCK_FEATURES = ["truck_since_anchor", "truck_yoy"]
PESO_FEATURES = ["mxn_since_anchor", "mxn_yoy"]
DROUGHT_FEATURES = ["dsci", "dsci_chg_8w"]
OPTIONAL_GROUPS = {"wholesale": WHOLESALE_FEATURES, "ppi": PPI_FEATURES, "shipping": SHIPPING_FEATURES,
                   "movement": MOVEMENT_FEATURES, "imports": IMPORT_FEATURES, "truck": TRUCK_FEATURES,
                   "peso": PESO_FEATURES, "drought": DROUGHT_FEATURES}
KEPT_GROUPS = ["wholesale", "shipping"]
FEATURES = BASE_FEATURES + [f for g in KEPT_GROUPS for f in OPTIONAL_GROUPS[g]]
MAX_WHOLESALE_GAP_DAYS = 28        # a series key quoted again after a longer pause starts a new chain


def load_frames() -> dict[str, pd.DataFrame]:
    """Prices for the commodities in catalog.py only. Items dropped from the catalog (e.g. ones BLS stopped
    publishing) keep their rows in the database but no longer train or get predictions."""
    slugs = list(catalog.COMMODITY_BY_SLUG)
    with tx() as conn:
        prices = pd.read_sql(text("""
            SELECT po.source, po.price_type, c.slug, po.commodity_id, po.region_code, po.obs_date, po.variant,
                   po.price::float AS price, po.price_low::float AS price_low,
                   po.price_high::float AS price_high, po.sample_n, r.parent_code
            FROM price_observation po JOIN commodity c ON c.id = po.commodity_id JOIN region r ON r.code = po.region_code
            WHERE c.slug = ANY(:slugs)
        """), conn, params={"slugs": slugs}, parse_dates=["obs_date"])
        cov = pd.read_sql(text("SELECT series_code, region_code, obs_date, value FROM covariate_observation"),
                          conn, parse_dates=["obs_date"])
        commodities = pd.read_sql(text("SELECT id AS commodity_id, slug FROM commodity WHERE slug = ANY(:slugs)"),
                                  conn, params={"slugs": slugs})
    return {"prices": prices, "cov": cov, "commodities": commodities}


def load_recent_frames(target: pd.Timestamp, ad_weeks: int = 52) -> dict[str, pd.DataFrame]:
    """The part of `load_frames` that predicting for `target` uses: every BLS price (a few thousand rows), and
    only recent wholesale, advertised, shipping-point and weather rows. The full history is about 90 MB, and the
    hosted database allows 5 GB of downloads a month, so only training loads it.

    ad_weeks: the longest window of ads needed (region_scale's window). Ads are limited in the database to each
    item's most common conventional pack over all history, the same choice `reference_packs` makes."""
    ago = lambda days: (target - pd.Timedelta(days=days)).date()
    params = {"slugs": list(catalog.COMMODITY_BY_SLUG), "whl": ago(RECENT_DAYS["wholesale"]),
              "ads": ago(max(365, 7 * ad_weeks + 60)), "sp": ago(RECENT_DAYS["SP:"]), "wx": ago(RECENT_DAYS["WX_"]),
              "other": ago(RECENT_DAYS["other"])}
    with tx() as conn:
        prices = pd.read_sql(text(r"""
            WITH packs AS (
                SELECT commodity_id, regexp_replace(variant, '^.*\|', '') AS pack, count(*) AS n
                FROM price_observation
                WHERE price_type = 'retail_advertised' AND NOT starts_with(variant, 'organic')
                GROUP BY 1, 2),
            ref AS (
                SELECT DISTINCT ON (commodity_id) commodity_id, pack FROM packs
                ORDER BY commodity_id, n DESC, pack COLLATE "C")
            SELECT po.source, po.price_type, po.commodity_id, po.region_code, po.obs_date, po.variant,
                   po.price::float AS price, r.parent_code
            FROM price_observation po JOIN commodity c ON c.id = po.commodity_id JOIN region r ON r.code = po.region_code
            LEFT JOIN ref ON ref.commodity_id = po.commodity_id
            WHERE c.slug = ANY(:slugs) AND (
                po.price_type = 'retail_avg'
                OR (po.price_type = 'wholesale' AND po.obs_date >= :whl)
                OR (po.price_type = 'retail_advertised' AND po.obs_date >= :ads
                    AND NOT starts_with(po.variant, 'organic')
                    AND regexp_replace(po.variant, '^.*\|', '') = ref.pack))
        """), conn, params={k: params[k] for k in ("slugs", "whl", "ads")}, parse_dates=["obs_date"])
        cov = pd.read_sql(text("""
            SELECT series_code, region_code, obs_date, value FROM covariate_observation
            WHERE CASE WHEN series_code LIKE 'CPI%' OR series_code = 'DIESEL' THEN true
                       WHEN starts_with(series_code, 'SP:') THEN obs_date >= :sp
                       WHEN starts_with(series_code, 'WX_') THEN obs_date >= :wx
                       ELSE obs_date >= :other END
        """), conn, params={k: params[k] for k in ("sp", "wx", "other")}, parse_dates=["obs_date"])
        commodities = pd.read_sql(text("SELECT id AS commodity_id, slug FROM commodity WHERE slug = ANY(:slugs)"),
                                  conn, params={"slugs": params["slugs"]})
    return {"prices": prices, "cov": cov, "commodities": commodities}


def retail_series(prices: pd.DataFrame) -> pd.DataFrame:
    r = prices[(prices.price_type == "retail_avg") & prices.source.isin(RETAIL_SOURCES)]
    r = r.groupby(["commodity_id", "region_code", "obs_date"], as_index=False).price.mean()
    return r.sort_values(["commodity_id", "region_code", "obs_date"])


def reference_packs(p: pd.DataFrame) -> pd.DataFrame:
    """For each commodity, the conventional pack with the most observations (e.g. bananas 'lb', lemons 'each').

    Bagged, loose and per-item prices differ systematically, so mixing them would make a trend out of a
    change in which packs happened to be advertised. Picking the most common pack is a rule, not a tuning knob.
    """
    if p.empty:
        return pd.DataFrame(columns=["commodity_id", "pack"])
    p = p.assign(pack=p.variant.str.split("|").str[-1])
    counts = p.groupby(["commodity_id", "pack"]).size().rename("n").reset_index()
    return counts.sort_values(["commodity_id", "n", "pack"], ascending=[True, False, True]).drop_duplicates("commodity_id")[
        ["commodity_id", "pack"]]


def advertised_rows(prices: pd.DataFrame) -> pd.DataFrame:
    """Conventional AMS advertised rows in each commodity's reference pack, with AMS regions kept."""
    p = prices[(prices.price_type == "retail_advertised") & ~prices.variant.str.startswith("organic")].copy()
    if p.empty:
        return p
    ref = reference_packs(p)
    p["pack"] = p.variant.str.split("|").str[-1]
    return p.merge(ref, on=["commodity_id", "pack"])


def _rollup(prices: pd.DataFrame, price_type: str) -> pd.DataFrame:
    """Price type averaged per commodity/census region/week (AMS regions roll up to their parent)."""
    p = advertised_rows(prices) if price_type == "retail_advertised" else prices[prices.price_type == price_type].copy()
    if p.empty:
        return pd.DataFrame(columns=["commodity_id", "region_code", "obs_date", "price"])
    # AMS ad regions and terminal markets roll up to their census region
    p["region_code"] = np.where(p.region_code.isin(catalog.PREDICTION_REGIONS), p.region_code, p.parent_code)
    p["obs_date"] = p.obs_date.dt.to_period("W").dt.end_time.dt.normalize()
    # a national row for every week = mean of whatever regions reported (AMS's own NATIONAL rows count too)
    nat = p.assign(region_code="US")
    p = pd.concat([p[p.region_code != "US"], nat])
    return p.groupby(["commodity_id", "region_code", "obs_date"], as_index=False).price.mean()


def _asof(left: pd.DataFrame, right: pd.DataFrame, on_left: str, by: list[str], cols: list[str],
          tolerance_days: int) -> pd.DataFrame:
    """Backward as-of join of `right` (keyed by obs_date) onto `left[on_left]`."""
    if right.empty:
        for c in cols:
            left[c] = np.nan
        return left
    left = left.assign(**{on_left: left[on_left].astype("datetime64[ns]")}).sort_values(on_left)
    right = right.assign(obs_date=right.obs_date.astype("datetime64[ns]")).sort_values("obs_date")[by + ["obs_date"] + cols]
    out = pd.merge_asof(left, right, left_on=on_left, right_on="obs_date", by=by, direction="backward",
                        tolerance=pd.Timedelta(days=tolerance_days), allow_exact_matches=False)
    return out.drop(columns="obs_date")


def _trend_frame(weekly: pd.DataFrame, name: str) -> pd.DataFrame:
    """4-week mean, and its ratio to the previous 4 weeks, per commodity/region."""
    if weekly.empty:
        return pd.DataFrame(columns=["commodity_id", "region_code", "obs_date", f"{name}_4w", f"{name}_trend"])
    w = weekly.sort_values("obs_date").copy()
    g = w.groupby(["commodity_id", "region_code"]).price
    w[f"{name}_4w"] = g.transform(lambda s: s.rolling(4, min_periods=1).mean())
    prev = w.groupby(["commodity_id", "region_code"])[f"{name}_4w"].shift(4)
    w[f"{name}_trend"] = np.log(w[f"{name}_4w"] / prev)
    return w.drop(columns="price")


def wholesale_index(prices: pd.DataFrame) -> pd.DataFrame:
    """Weekly log price index of terminal-market wholesale prices per commodity and census region (+ US).

    Each market quotes many series of one item (variety, package, size, origin), and which ones are quoted
    changes with the season. Averaging raw prices would turn a change in that mix into a fake price move, so the
    index is chained: every week, each series' log change since its previous quote (at most 4 weeks earlier) is
    taken, the median change across all series of that commodity in the region is the region's change for the
    week, and the index is the running sum of those changes. The level of the index means nothing; only
    differences between two dates are used (a difference of 0.1 is about a 10% rise).
    Returns commodity_id, region_code, obs_date, whl_idx.
    """
    cols = ["commodity_id", "region_code", "obs_date", "whl_idx"]
    w = prices[prices.price_type == "wholesale"]
    if w.empty:
        return pd.DataFrame(columns=cols)
    w = w[w.price > 0].sort_values("obs_date")
    g = w.groupby(["commodity_id", "region_code", "variant"])
    gap = (w.obs_date - g.obs_date.shift()).dt.days
    w = w.assign(d=np.log(w.price) - np.log(g.price.shift()))
    w = w[gap.between(1, MAX_WHOLESALE_GAP_DAYS)]
    w = w.assign(census=w.parent_code)
    parts = [w.assign(region_code=w.census), w.assign(region_code="US")]
    d = pd.concat(parts).groupby(["commodity_id", "region_code", "obs_date"], as_index=False).d.median()
    d = d.sort_values("obs_date")
    d["whl_idx"] = d.groupby(["commodity_id", "region_code"]).d.cumsum()
    return d[cols]


def _wholesale_features(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """wholesale_since_anchor: how far wholesale prices have moved between the BLS anchor month and the last two
    weeks before the target date (log ratio). Retail follows wholesale with a lag, so this is the move that has
    not reached the shelf average yet. wholesale_trend: the latest 4 weeks against the 4 weeks before them."""
    idx = wholesale_index(prices)
    if idx.empty:
        for c in WHOLESALE_FEATURES:
            df[c] = np.nan
        return df
    idx = idx.sort_values("obs_date")
    g = idx.groupby(["commodity_id", "region_code"]).whl_idx
    idx["whl_2w"] = g.transform(lambda s: s.rolling(2, min_periods=1).mean())
    idx["whl_4w"] = g.transform(lambda s: s.rolling(4, min_periods=2).mean())
    idx["whl_trend"] = idx.whl_4w - idx.groupby(["commodity_id", "region_code"]).whl_4w.shift(4)
    by = ["commodity_id", "region_code"]
    df = _asof(df, idx[by + ["obs_date", "whl_2w", "whl_trend"]], "target_date", by, ["whl_2w", "whl_trend"], 21)
    # the anchor is a monthly average dated the 15th: compare with the 4 weeks to the end of that month
    df["anchor_month_end"] = df.anchor_date + pd.Timedelta(days=16)
    df = _asof(df, idx[by + ["obs_date", "whl_4w"]].rename(columns={"whl_4w": "whl_anchor"}), "anchor_month_end",
               by, ["whl_anchor"], 21)
    df["wholesale_since_anchor"] = df.whl_2w - df.whl_anchor
    df["wholesale_trend"] = df.whl_trend
    return df.drop(columns=["whl_2w", "whl_trend", "whl_anchor", "anchor_month_end"])


def _ppi_features(df: pd.DataFrame, cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """The item's Producer Price Index (national): its latest monthly change, and its change since the anchor
    month, using only months published before the target date (BLS releases a month about 2 weeks after it
    ends, the same lag as the CPI)."""
    p = cov[cov.series_code.str.startswith("PPI:")]
    if p.empty:
        for c in PPI_FEATURES:
            df[c] = np.nan
        return df
    slug_to_id = dict(zip(commodities.slug, commodities.commodity_id))
    p = p.assign(commodity_id=p.series_code.str.split(":").str[1].map(slug_to_id)).dropna(subset=["commodity_id"])
    p = p.assign(commodity_id=p.commodity_id.astype(int)).sort_values("obs_date")
    p["ppi_1m"] = np.log(p.value / p.groupby("commodity_id").value.shift(1))
    p["log_ppi"] = np.log(p.value)
    by = ["commodity_id"]
    df["ppi_date"] = df.target_date - CPI_PUBLICATION_LAG
    df = _asof(df, p[by + ["obs_date", "ppi_1m", "log_ppi"]], "ppi_date", by, ["ppi_1m", "log_ppi"], 70)
    df["anchor_next"] = df.anchor_date + pd.Timedelta(days=1)
    df = _asof(df, p[by + ["obs_date", "log_ppi"]].rename(columns={"log_ppi": "ppi_anchor"}), "anchor_next", by,
               ["ppi_anchor"], 20)
    df["ppi_since_anchor"] = df.log_ppi - df.ppi_anchor
    return df.drop(columns=["ppi_date", "log_ppi", "anchor_next", "ppi_anchor"])


def chained_index(quotes: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Chained weekly log index from many quoted series (see wholesale_index for why): each series' log change
    since its previous quote (at most MAX_WHOLESALE_GAP_DAYS earlier), the median change across series per `by`
    group and week, summed over time. quotes: by + [series, obs_date, price]. Returns by + [obs_date, idx]."""
    q = quotes[quotes.price > 0].sort_values("obs_date")
    if q.empty:
        return pd.DataFrame(columns=by + ["obs_date", "idx"])
    g = q.groupby(by + ["series"])
    gap = (q.obs_date - g.obs_date.shift()).dt.days
    q = q.assign(d=np.log(q.price) - np.log(g.price.shift()))[gap.between(1, MAX_WHOLESALE_GAP_DAYS)]
    d = q.groupby(by + ["obs_date"], as_index=False).d.median().sort_values("obs_date")
    d["idx"] = d.groupby(by).d.cumsum()
    return d[by + ["obs_date", "idx"]]


def _cov_by_item(cov: pd.DataFrame, prefix: str, commodities: pd.DataFrame) -> pd.DataFrame:
    """Covariate rows named '<prefix>:<slug>[:<series>]' with commodity_id and series columns added."""
    c = cov[cov.series_code.str.startswith(prefix + ":")]
    if c.empty:
        return c.assign(commodity_id=pd.Series(dtype=int), series=pd.Series(dtype=str))
    parts = c.series_code.str.split(":", n=2)
    slug_to_id = dict(zip(commodities.slug, commodities.commodity_id))
    c = c.assign(commodity_id=parts.str[1].map(slug_to_id), series=parts.str[2].fillna(""))
    c = c.dropna(subset=["commodity_id"])
    return c.assign(commodity_id=c.commodity_id.astype(int))


def _index_features(df: pd.DataFrame, idx: pd.DataFrame, since: str, trend: str, trend_weeks: int = 4,
                    lag_days: int = 0) -> pd.DataFrame:
    """Two inputs from a national weekly log index per commodity: how far it moved between the anchor month and
    the last two weeks before the target date, and its latest 4-week mean against the one `trend_weeks` earlier.
    `lag_days` is how long after the week ends the data is published."""
    by = ["commodity_id"]
    if idx.empty:
        df[since], df[trend] = np.nan, np.nan
        return df
    idx = idx.sort_values("obs_date").copy()
    idx["obs_date"] = idx.obs_date + pd.Timedelta(days=lag_days)
    g = idx.groupby(by).idx
    idx["i2"] = g.transform(lambda s: s.rolling(2, min_periods=1).mean())
    idx["i4"] = g.transform(lambda s: s.rolling(4, min_periods=2).mean())
    idx["tr"] = idx.i4 - idx.groupby(by).i4.shift(trend_weeks)
    df = _asof(df, idx[by + ["obs_date", "i2", "tr"]], "target_date", by, ["i2", "tr"], 21)
    df["_am"] = df.anchor_date + pd.Timedelta(days=16)
    df = _asof(df, idx[by + ["obs_date", "i4"]].rename(columns={"i4": "_ia"}), "_am", by, ["_ia"], 21)
    df[since], df[trend] = df.i2 - df._ia, df.tr
    return df.drop(columns=["i2", "tr", "_am", "_ia"])


def _shipping_features(df: pd.DataFrame, cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """Shipping-point (F.O.B.) prices: the same two inputs as wholesale, from a chained national index."""
    sp = _cov_by_item(cov, "SP", commodities).rename(columns={"value": "price"})
    return _index_features(df, chained_index(sp, ["commodity_id"]), "ship_since_anchor", "ship_trend")


def _truck_features(df: pd.DataFrame, cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """Truck rates out of the item's growing districts: change since the anchor month, and over 52 weeks."""
    tr = _cov_by_item(cov, "TRUCK", commodities).rename(columns={"value": "price"})
    return _index_features(df, chained_index(tr, ["commodity_id"]), "truck_since_anchor", "truck_yoy",
                           trend_weeks=52, lag_days=2)


def _weekly_sum_features(df: pd.DataFrame, cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """Shipment volumes (domestic + imports, million lb a week). move_yoy: last 4 weeks against the same 4 weeks a
    year earlier (log); move_trend: last 4 weeks against the 4 before. imp_share: imports' share of the last 4
    weeks; imp_yoy: import volume against a year earlier (log). Seasonal swings cancel out of the yearly ratios."""
    by = ["commodity_id"]
    dom = _cov_by_item(cov, "MOVE_DOM", commodities)[by + ["obs_date", "value"]].rename(columns={"value": "dom"})
    imp = _cov_by_item(cov, "MOVE_IMP", commodities)[by + ["obs_date", "value"]].rename(columns={"value": "imp"})
    cols = MOVEMENT_FEATURES + IMPORT_FEATURES
    if dom.empty and imp.empty:
        for c in cols:
            df[c] = np.nan
        return df
    w = dom.merge(imp, on=by + ["obs_date"], how="outer")
    # a complete weekly grid per item, so a week with no shipments counts as 0 and shifts are exact weeks
    grid = [pd.DataFrame({"commodity_id": cid, "obs_date": pd.date_range(g.obs_date.min(), g.obs_date.max(), freq="7D")})
            for cid, g in w.groupby("commodity_id")]
    w = pd.concat(grid).merge(w, on=by + ["obs_date"], how="left").fillna({"dom": 0.0, "imp": 0.0})
    w = w.sort_values("obs_date")
    g = w.groupby(by)
    w["tot4"] = g.dom.transform(lambda s: s.rolling(4).sum()) + g.imp.transform(lambda s: s.rolling(4).sum())
    w["imp4"] = g.imp.transform(lambda s: s.rolling(4).sum())
    g = w.groupby(by)
    eps = 0.05
    w["move_yoy"] = np.log((w.tot4 + eps) / (g.tot4.shift(52) + eps))
    w["move_trend"] = np.log((w.tot4 + eps) / (g.tot4.shift(4) + eps))
    w["imp_share"] = w.imp4 / w.tot4.where(w.tot4 > 0)
    w["imp_yoy"] = np.log((w.imp4 + eps) / (g.imp4.shift(52) + eps))
    w["obs_date"] = w.obs_date + pd.Timedelta(days=1)   # the daily reports for a week are out by Monday
    return _asof(df, w[by + ["obs_date"] + cols], "target_date", by, cols, 21)


def _peso_features(df: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Pesos per dollar: log change since the anchor month and over the last year (positive = weaker peso)."""
    fx = cov[cov.series_code == "FX_MXN"][["obs_date", "value"]].sort_values("obs_date")
    if fx.empty:
        for c in PESO_FEATURES:
            df[c] = np.nan
        return df
    fx = fx.assign(lfx=np.log(fx.value), key=0)
    df = df.assign(key=0, _fx_date=df.target_date, _fx_am=df.anchor_date + pd.Timedelta(days=16),
                   _fx_ly=df.target_date - pd.Timedelta(days=365))
    for col, name in (("_fx_date", "_now"), ("_fx_am", "_anc"), ("_fx_ly", "_ly")):
        df = _asof(df, fx[["key", "obs_date", "lfx"]].rename(columns={"lfx": name}), col, ["key"], [name], 10)
    df["mxn_since_anchor"], df["mxn_yoy"] = df._now - df._anc, df._now - df._ly
    return df.drop(columns=["key", "_fx_date", "_fx_am", "_fx_ly", "_now", "_anc", "_ly"])


def _drought_features(df: pd.DataFrame, cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """Drought Severity and Coverage Index averaged over the item's growing states (0-500), and its change over
    the last 8 weeks. Maps are dated Tuesday and published Thursday."""
    d = cov[cov.series_code.str.startswith("DSCI:")]
    if d.empty:
        for c in DROUGHT_FEATURES:
            df[c] = np.nan
        return df
    d = d.assign(state=d.series_code.str.split(":").str[1])
    slug_to_id = dict(zip(commodities.slug, commodities.commodity_id))
    link = pd.DataFrame([(slug_to_id[s], st) for s, sts in catalog.DROUGHT_STATES.items() if s in slug_to_id
                         for st in sts], columns=["commodity_id", "state"])
    m = d.merge(link, on="state").groupby(["commodity_id", "obs_date"], as_index=False).value.mean()
    m = m.sort_values("obs_date").rename(columns={"value": "dsci"})
    m["dsci_chg_8w"] = m.dsci - m.groupby("commodity_id").dsci.shift(8)
    m["obs_date"] = m.obs_date + pd.Timedelta(days=2)
    return _asof(df, m, "target_date", ["commodity_id"], DROUGHT_FEATURES, 21)


def _cov_yoy(cov: pd.DataFrame, code: str, periods: int, name: str) -> pd.DataFrame:
    s = cov[cov.series_code == code].sort_values("obs_date").copy()
    if s.empty:
        return pd.DataFrame(columns=["region_code", "obs_date", name])
    s[name] = np.log(s.value / s.groupby("region_code").value.shift(periods))
    return s[["region_code", "obs_date", name]]


def _weather(cov: pd.DataFrame, commodities: pd.DataFrame) -> pd.DataFrame:
    """Per commodity per day: 60-day precip, heat days (tmax>35C), frost days (tmin<0C), averaged across its growing regions."""
    wx = cov[cov.series_code.str.startswith("WX_")]
    cols = ["commodity_id", "obs_date", "wx_precip_60d", "wx_heat_days_60d", "wx_frost_days_60d"]
    if wx.empty:
        return pd.DataFrame(columns=cols)
    wx = wx.assign(var=wx.series_code.str.split(":").str[0], loc=wx.series_code.str.split(":").str[1])
    wide = wx.pivot_table(index=["loc", "obs_date"], columns="var", values="value").reset_index().sort_values("obs_date")
    wide["heat"] = (wide.get("WX_TMAX", np.nan) > 35).astype(float)
    wide["frost"] = (wide.get("WX_TMIN", np.nan) < 0).astype(float)
    wide["precip"] = wide.get("WX_PRECIP", np.nan)
    parts = []
    for loc, g in wide.groupby("loc"):
        g = g.set_index("obs_date")[["precip", "heat", "frost"]].rolling("60D").sum()
        parts.append(g.assign(loc=loc).reset_index())
    rolled = pd.concat(parts)
    slug_to_id = dict(zip(commodities.slug, commodities.commodity_id))
    link = pd.DataFrame([(slug_to_id[c.slug], loc) for c in catalog.COMMODITIES for loc in c.growing_regions
                         if c.slug in slug_to_id], columns=["commodity_id", "loc"])
    m = rolled.merge(link, on="loc").groupby(["commodity_id", "obs_date"], as_index=False)[["precip", "heat", "frost"]].mean()
    return m.rename(columns={"precip": "wx_precip_60d", "heat": "wx_heat_days_60d", "frost": "wx_frost_days_60d"})[cols]


def build_features(rows: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """rows: commodity_id, region_code, target_date, anchor_date, anchor_price (+ optional price target)."""
    prices, cov, commodities = frames["prices"], frames["cov"], frames["commodities"]
    df = rows.copy()
    df["gap_days"] = (df.target_date - df.anchor_date).dt.days
    doy = df.target_date.dt.day_of_year
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["log_anchor"] = np.log(df.anchor_price)
    df["commodity_code"] = df.commodity_id.astype(int)
    df["region_code_n"] = df.region_code.map({r: i for i, r in enumerate(catalog.PREDICTION_REGIONS)}).astype(int)

    # retail price one year before the target (seasonality)
    retail = retail_series(prices)
    df["ly_date"] = df.target_date - pd.Timedelta(days=365)
    ly = retail.rename(columns={"price": "ly_price"})
    df = _asof(df, ly, "ly_date", ["commodity_id", "region_code"], ["ly_price"], 45)
    df["anchor_vs_last_year"] = np.log(df.anchor_price / df.ly_price)

    adv = _trend_frame(_rollup(prices, "retail_advertised"), "adv")
    df = _asof(df, adv, "target_date", ["commodity_id", "region_code"], ["adv_4w", "adv_trend"], 21)
    df["adv_ratio"] = np.log(df.adv_4w / df.anchor_price)
    df = _wholesale_features(df, prices)
    df = _ppi_features(df, cov, commodities)
    df = _shipping_features(df, cov, commodities)
    df = _truck_features(df, cov, commodities)
    df = _weekly_sum_features(df, cov, commodities)
    df = _peso_features(df, cov)
    df = _drought_features(df, cov, commodities)

    df["cpi_date"] = df.target_date - CPI_PUBLICATION_LAG
    df = _asof(df, _cov_yoy(cov, "CPI_FV", 12, "cpi_fv_yoy"), "cpi_date", ["region_code"], ["cpi_fv_yoy"], 70)
    df = _asof(df, _cov_yoy(cov, "CPI_FOOD_HOME", 12, "cpi_food_yoy"), "cpi_date", ["region_code"], ["cpi_food_yoy"], 70)
    df = _asof(df, _cov_yoy(cov, "DIESEL", 52, "diesel_yoy"), "target_date", ["region_code"], ["diesel_yoy"], 21)
    df = _asof(df, _weather(cov, commodities), "target_date", ["commodity_id"],
               ["wx_precip_60d", "wx_heat_days_60d", "wx_frost_days_60d"], 10)
    for f in dict.fromkeys(LEGACY_FEATURES + FEATURES + [f for g in OPTIONAL_GROUPS.values() for f in g]):
        df[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
    return df.sort_values(["commodity_id", "region_code", "target_date"]).reset_index(drop=True)


def gap_sigma(retail: pd.DataFrame, commodity_id: int, gap_days: int) -> float:
    """Extra uncertainty (log units) of an anchor older than MAX_ANCHOR_AGE_DAYS: how much further the item's BLS
    prices have drifted over that many months than over the 3 months the model's band already covers. Drift is
    the spread that holds 80% of past log changes (every region of the item), and never shrinks with the gap."""
    if gap_days <= MAX_ANCHOR_AGE_DAYS:
        return 0.0
    r = retail[retail.commodity_id == commodity_id].assign(m=lambda d: d.obs_date.dt.year * 12 + d.obs_date.dt.month)
    r = r.assign(lp=np.log(r.price))[["region_code", "m", "lp"]]

    def drift(months: int) -> float:
        j = r.merge(r.assign(m=r.m + months), on=["region_code", "m"])
        return float(np.quantile(np.abs(j.lp_x - j.lp_y), 0.8) / 1.2816) if len(j) >= 12 else 0.0

    base = drift(3)
    worst = max(drift(k) for k in range(3, int(np.ceil(gap_days / 30.4)) + 1))
    return float(np.sqrt(max(worst ** 2 - base ** 2, 0.0)))


def widen_old(df: pd.DataFrame, lr: np.ndarray, retail: pd.DataFrame) -> np.ndarray:
    """Widen the p10-p90 log ratios of rows with an old anchor by `gap_sigma` (squares add)."""
    gap = (df.target_date - df.anchor_date).dt.days
    z = 1.2816 * np.array([gap_sigma(retail, c, g) for c, g in zip(df.commodity_id, gap)])
    mid = lr[:, 1]
    return np.column_stack([mid - np.hypot(mid - lr[:, 0], z), mid, mid + np.hypot(lr[:, 2] - mid, z)])


def old_anchor_rows(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Past BLS prices paired with an anchor as old as the "older data" predictions use (over
    MAX_ANCHOR_AGE_DAYS, up to MAX_OLD_ANCHOR_AGE_DAYS), to check how well those predictions do."""
    return training_rows(frames, 6, MAX_ANCHOR_AGE_DAYS + 1, MAX_OLD_ANCHOR_AGE_DAYS)


def training_rows(frames: dict[str, pd.DataFrame], max_lag_obs: int = 3, min_age: int = 0,
                  max_age: int = MAX_ANCHOR_AGE_DAYS) -> pd.DataFrame:
    """Each retail observation becomes up to `max_lag_obs` examples, anchored 1..k observations back,
    so the model learns to predict across the 1-3 month gaps it faces in production (BLS publishes with a lag)."""
    retail = retail_series(frames["prices"])
    retail = retail[retail.region_code.isin(catalog.PREDICTION_REGIONS)]
    parts = []
    g = retail.groupby(["commodity_id", "region_code"])
    for k in range(1, max_lag_obs + 1):
        part = retail.assign(anchor_date=g.obs_date.shift(k), anchor_price=g.price.shift(k)).dropna(subset=["anchor_price"])
        parts.append(part[(part.obs_date - part.anchor_date).dt.days.between(min_age, max_age)])
    rows = pd.concat(parts).rename(columns={"obs_date": "target_date"})
    return build_features(rows, frames)


def prediction_rows(frames: dict[str, pd.DataFrame], target_date: pd.Timestamp,
                    max_age: int = MAX_ANCHOR_AGE_DAYS) -> pd.DataFrame:
    """One row per item and region with a BLS price at most `max_age` days old. A region whose own price is over
    MAX_ANCHOR_AGE_DAYS old is left out when the national one is newer: the national price is used instead."""
    retail = retail_series(frames["prices"])
    retail = retail[retail.region_code.isin(catalog.PREDICTION_REGIONS) & (retail.obs_date < target_date)]
    last = retail.groupby(["commodity_id", "region_code"], as_index=False).last()
    rows = last.rename(columns={"obs_date": "anchor_date", "price": "anchor_price"}).assign(target_date=target_date)
    age = (target_date - rows.anchor_date).dt.days
    national = rows.commodity_id.map(rows[rows.region_code == "US"].set_index("commodity_id").anchor_date)
    rows = rows[(age <= max_age) & ~((age > MAX_ANCHOR_AGE_DAYS) & (national > rows.anchor_date))]
    if rows.empty:
        return rows
    return build_features(rows, frames)
