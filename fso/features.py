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
FEATURES = [
    "commodity_code", "region_code_n", "gap_days", "doy_sin", "doy_cos", "log_anchor",
    "anchor_vs_last_year", "adv_ratio", "adv_trend", "wholesale_trend", "cpi_fv_yoy", "cpi_food_yoy",
    "diesel_yoy", "wx_precip_60d", "wx_heat_days_60d", "wx_frost_days_60d",
]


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
    p["region_code"] = np.where(p.region_code.str.startswith("AMS_"), p.parent_code, p.region_code)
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
    whl = _trend_frame(_rollup(prices, "wholesale"), "wholesale")
    df = _asof(df, whl, "target_date", ["commodity_id", "region_code"], ["wholesale_trend"], 21)

    df["cpi_date"] = df.target_date - CPI_PUBLICATION_LAG
    df = _asof(df, _cov_yoy(cov, "CPI_FV", 12, "cpi_fv_yoy"), "cpi_date", ["region_code"], ["cpi_fv_yoy"], 70)
    df = _asof(df, _cov_yoy(cov, "CPI_FOOD_HOME", 12, "cpi_food_yoy"), "cpi_date", ["region_code"], ["cpi_food_yoy"], 70)
    df = _asof(df, _cov_yoy(cov, "DIESEL", 52, "diesel_yoy"), "target_date", ["region_code"], ["diesel_yoy"], 21)
    df = _asof(df, _weather(cov, commodities), "target_date", ["commodity_id"],
               ["wx_precip_60d", "wx_heat_days_60d", "wx_frost_days_60d"], 10)
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
    return df.sort_values(["commodity_id", "region_code", "target_date"]).reset_index(drop=True)


def training_rows(frames: dict[str, pd.DataFrame], max_lag_obs: int = 3) -> pd.DataFrame:
    """Each retail observation becomes up to `max_lag_obs` examples, anchored 1..k observations back,
    so the model learns to predict across the 1-3 month gaps it faces in production (BLS publishes with a lag)."""
    retail = retail_series(frames["prices"])
    retail = retail[retail.region_code.isin(catalog.PREDICTION_REGIONS)]
    parts = []
    g = retail.groupby(["commodity_id", "region_code"])
    for k in range(1, max_lag_obs + 1):
        part = retail.assign(anchor_date=g.obs_date.shift(k), anchor_price=g.price.shift(k)).dropna(subset=["anchor_price"])
        parts.append(part[(part.obs_date - part.anchor_date).dt.days <= MAX_ANCHOR_AGE_DAYS])
    rows = pd.concat(parts).rename(columns={"obs_date": "target_date"})
    return build_features(rows, frames)


def prediction_rows(frames: dict[str, pd.DataFrame], target_date: pd.Timestamp) -> pd.DataFrame:
    retail = retail_series(frames["prices"])
    retail = retail[retail.region_code.isin(catalog.PREDICTION_REGIONS) & (retail.obs_date < target_date)]
    last = retail.groupby(["commodity_id", "region_code"], as_index=False).last()
    rows = last.rename(columns={"obs_date": "anchor_date", "price": "anchor_price"}).assign(target_date=target_date)
    rows = rows[(target_date - rows.anchor_date).dt.days <= MAX_ANCHOR_AGE_DAYS]
    if rows.empty:
        return rows
    return build_features(rows, frames)
