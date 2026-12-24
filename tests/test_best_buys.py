import numpy as np
import pandas as pd
import pytest

from fso import best_buys as BB
from fso import catalog, seasonal as SE
from fso.ingest import ams
from fso.model import rate_price


def _synthetic(years=10, noise=0.06, seed=1):
    """Monthly BLS-like prices: a seasonal cycle in real terms, 3%/yr inflation, lognormal year-to-year noise."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2016-01-15", periods=12 * years, freq="MS") + pd.Timedelta(days=14)
    cpi = 250 * 1.03 ** (np.arange(len(months)) / 12)
    season = 0.2 * np.sin(2 * np.pi * months.month / 12)
    real = np.exp(np.log(2.0) + season + rng.normal(0, noise, len(months)))
    retail = pd.DataFrame({"commodity_id": 1, "region_code": "US", "obs_date": months, "price": real * cpi})
    cov = pd.DataFrame({"series_code": "CPI_FOOD_HOME", "region_code": "US", "obs_date": months, "value": cpi})
    return retail, cov, cpi


def test_real_prices_take_out_inflation():
    retail, cov, cpi = _synthetic(noise=0)
    real = SE.real_prices(retail, cov)
    # with no noise, the same calendar month has the same real price every year
    assert real.groupby("cal_month").log_real.std().max() < 1e-9


def test_usual_level_is_in_todays_money_and_window_is_scored():
    retail, cov, cpi = _synthetic()
    real = SE.real_prices(retail, cov)
    s = SE.choose_window(real)
    assert s.report["chosen_window"] in ("3y", "5y", "7y", "all") and s.report["holdout_rows"] == 12
    target = pd.Timestamp("2026-01-20")
    u = SE.usual_levels(real, pd.DataFrame({"commodity_id": [1], "region_code": ["US"], "target_date": [target]}), s)
    expected = 2.0 * np.exp(0.2 * np.sin(2 * np.pi * 1 / 12)) * cpi[-1]   # January level at the latest CPI
    assert abs(u.usual.iloc[0] / expected - 1) < 0.08
    assert 0.03 < u.usual_sigma.iloc[0] < 0.12            # noise was 6%
    assert u.usual_years.iloc[0] == (s.window_years or 10)


def test_spread_covers_80_percent_of_surprises():
    retail, cov, _ = _synthetic(years=30, noise=0.08, seed=3)
    real = SE.real_prices(retail, cov)
    errs = SE.forecast_errors(real, 5)
    sd = SE.spreads(errs)(1, "US")
    assert abs(np.mean(np.abs(errs.dev) <= SE.Z80 * sd) - 0.8) < 0.01


def test_not_enough_history_gives_no_usual():
    retail, cov, _ = _synthetic(years=2)
    real = SE.real_prices(retail, cov)
    s = SE.choose_window(real)
    assert "note" in s.report
    u = SE.usual_levels(real, pd.DataFrame({"commodity_id": [1], "region_code": ["US"],
                                            "target_date": [pd.Timestamp("2018-01-20")]}), s)
    assert np.isnan(u.usual.iloc[0])


def test_rate_vs_usual_tiers():
    v = lambda fair: SE.rate_vs_usual(fair, 2.00, 0.10)
    assert v(2.00)["usual_percentile"] == 50 and v(2.00)["usual_verdict"] == "usual"
    assert v(2.00 * np.exp(-0.15))["usual_verdict"] == "unusually cheap"
    assert v(2.00 * np.exp(-0.10))["usual_verdict"] == "cheaper than usual"
    assert v(2.00 * np.exp(0.10))["usual_verdict"] == "pricier than usual"
    assert v(2.00 * np.exp(0.15))["usual_verdict"] == "unusually pricey"
    assert v(2.20)["vs_usual_pct"] == 10.0


def test_rate_value_combines_store_and_year_spreads():
    low, fair, high = 0.55, 0.65, 0.80
    # without a usual level, value = store percentile
    assert BB.rate_value(0.69, low, fair, high, None, None)["value_percentile"] == \
        rate_price(0.69, low, fair, high)["store_percentile"]
    # the usual level is the center: a price at the usual level is the 50th percentile
    assert BB.rate_value(0.70, low, fair, high, 0.70, 0.08)["value_percentile"] == 50
    # adding year-to-year spread makes the same distance from the center less extreme
    narrow = BB.rate_value(0.55, low, fair, high, 0.65, 1e-9)["value_percentile"]
    wide = BB.rate_value(0.55, low, fair, high, 0.65, 0.10)["value_percentile"]
    assert narrow < wide < 50


def test_advice():
    assert BB.advice(90, 50).startswith("this store charges more")
    assert BB.advice(50, 90).startswith("pricey everywhere right now: another store")
    assert "skip it" in BB.advice(90, 90)
    assert BB.advice(50, 50) is None and BB.advice(50, None) is None


def _row(slug, category, p50, usual, sigma=0.08, spread=0.15):
    return {"commodity": slug, "commodity_name": slug.title(), "category": category, "unit": "lb", "region_code": "US",
            "p10": p50 * 0.98, "p50": p50, "p90": p50 * 1.02, "store_low": p50 * np.exp(-spread),
            "store_high": p50 * np.exp(spread), "usual": usual, "usual_sigma": sigma}


def test_rank_best_value_first_and_poor_value_never_a_best_buy():
    rows = {"bananas": _row("bananas", "fruit", 0.65, 0.65),
            "strawberries": _row("strawberries", "fruit", 4.00, 3.50),     # pricey everywhere this year
            "lemons": _row("lemons", "fruit", 2.20, 2.20),
            "potatoes_white": _row("potatoes_white", "vegetable", 0.95, 1.05)}
    prices = {"bananas": 0.59, "strawberries": 4.49, "lemons": 2.20, "potatoes_white": 0.90, "kiwi": 1.0}
    res = BB.rank(rows, prices, top=5)
    order = [i["commodity"] for i in res["best_buys"]]
    assert order[0] == "potatoes_white"            # below this store's average AND a cheap year
    assert "strawberries" not in order             # dearer than 3/4 of stores and years
    assert res["others"][0]["commodity"] == "strawberries" and "skip" in res["others"][0]["advice"]
    assert res["no_current_price_for"] == ["kiwi"]
    fruit = BB.rank(rows, prices, top=5, category="fruit")
    assert all(i["category"] == "fruit" for i in fruit["best_buys"] + fruit["others"])
    season = BB.rank(rows, None, top=2)            # no shelf prices: cheapest vs usual this time of year
    assert season["ranked_by"] == "usual_percentile"
    assert [i["commodity"] for i in season["best_buys"]] == ["potatoes_white", "bananas"]


def test_catalog_only_items_every_source_covers():
    assert len(catalog.COMMODITIES) == 9
    assert all(c.bls_item and c.ams for c in catalog.COMMODITIES)
    assert {c.slug for c in catalog.COMMODITIES if c.category == "fruit"} == {
        "bananas", "oranges_navel", "lemons", "grapefruit", "strawberries"}
    for c in catalog.COMMODITIES:
        assert set(c.growing_regions) <= set(catalog.WEATHER_LOCATIONS)


def test_ams_matches_grapefruit_and_romaine_heads_only():
    base = {"report_end_date": "12/11/2026", "region": "Northeast", "organic": "No", "_section": "Report by Region",
            "stores_with_Ads": 40, "price_Range": "1.00 - 2.00"}
    rows = [{**base, "commodity": "Grapefruit", "variety": "RED", "size": "each", "wtd_Avg_Price": 1.25},
            {**base, "commodity": "Lettuce", "variety": "ROMAINE", "size": "each", "wtd_Avg_Price": 1.99},
            {**base, "commodity": "Lettuce", "variety": "ROMAINE HEARTS", "size": "each", "wtd_Avg_Price": 3.49},
            {**base, "commodity": "Apples", "variety": "RED DELICIOUS", "size": "per lb", "wtd_Avg_Price": 1.49}]
    got = {(r["slug"], r["variant"]) for r in ams.parse_rows(rows, "retail_advertised", "3324")}
    assert got == {("grapefruit", "conventional|red|each"), ("lettuce_romaine", "conventional|romaine|each")}


def test_rows_without_a_store_range_never_get_the_narrow_band():
    nat = {"p10": 0.63, "p50": 0.65, "p90": 0.66, "store_low": 0.56, "store_high": 0.76}
    row = {"p10": 0.69, "p50": 0.70, "p90": 0.71, "store_low": None, "store_high": None}
    BB.fill_store_range(row, nat, (0.25, 0.25))
    # national ratio carried over: 0.70 * 0.56 / 0.65 and 0.70 * 0.76 / 0.65
    assert np.isclose(row["store_low"], 0.70 * 0.56 / 0.65) and np.isclose(row["store_high"], 0.70 * 0.76 / 0.65)
    assert row["store_range_from"] == "US"
    # no national range: the all-items spread, combined with the row's own band
    row = {"p10": 0.69, "p50": 0.70, "p90": 0.71, "store_low": None, "store_high": None}
    BB.fill_store_range(row, None, (0.25, 0.25))
    assert row["store_low"] < 0.70 * np.exp(-0.25) + 1e-9 and row["store_high"] > 0.70 * np.exp(0.25) - 1e-9
    # +6% is no longer "overpriced"
    assert rate_price(0.742, row["store_low"], 0.70, row["store_high"])["verdict"] == "typical"
    # a row that has its own range keeps it
    row = {"p10": 0.69, "p50": 0.70, "p90": 0.71, "store_low": 0.6, "store_high": 0.8}
    BB.fill_store_range(row, nat, (0.25, 0.25))
    assert (row["store_low"], row["store_high"]) == (0.6, 0.8) and "store_range_from" not in row


def test_usual_level_uses_the_latest_cpi_even_when_the_item_has_no_recent_price():
    """The history chart looks at one item alone. If BLS skipped it for years, its own last month's CPI is stale."""
    months = pd.date_range("2015-01-15", "2025-01-15", freq="12MS") + pd.Timedelta(days=14)
    cpi = pd.DataFrame({"region_code": "NE", "obs_date": months, "cpi": [100.0] * 5 + [200.0] * (len(months) - 5)})
    real = cpi.iloc[:5].assign(commodity_id=1, price=2.0, log_real=np.log(2.0 / 100), cal_month=lambda d: d.obs_date.dt.month)
    at = pd.DataFrame({"commodity_id": [1], "region_code": ["NE"], "target_date": [months[-1] + pd.Timedelta(days=1)]})
    assert SE.usual_levels(real, at, SE.Seasonal(3)).usual[0] == pytest.approx(2.0)
    assert SE.usual_levels(real, at, SE.Seasonal(3), cpi).usual[0] == pytest.approx(4.0)
