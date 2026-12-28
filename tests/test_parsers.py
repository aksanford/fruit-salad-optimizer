from datetime import date

from fso.ingest import ams, bls, eia, weather
from fso import store_range
from fso.model import rate_price

import numpy as np


def test_bls_parse_skips_annual_and_missing():
    payload = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": "APU0000711211", "data": [
        {"year": "2026", "period": "M10", "value": "0.641"},
        {"year": "2026", "period": "M09", "value": "-"},
        {"year": "2025", "period": "M13", "value": "0.62"},
    ]}]}}
    out = bls.parse_series(payload)
    assert out == {"APU0000711211": [(date(2026, 10, 15), 0.641)]}


def test_bls_series_ids_cover_regions():
    ids = bls.ap_series()
    assert ids["APU0000711211"] == ("bananas", "US")
    assert ids["APU0400711211"] == ("bananas", "W")


def test_ams_parse_maps_region_commodity_variety_and_pack():
    base = {"report_date": "12/04/2026", "region": "SOUTHEAST U.S.", "organic": "N"}
    rows = [
        {**base, "commodity": "Bananas", "unit": "per lb", "wtd_avg_price": "0.54", "price_min": "0.39",
         "price_max": "0.69", "store_count": "1234"},
        # a 5 lb bag is $0.698/lb, not $3.49/lb (v0.1 matched "LB" inside "5 LB BAG")
        {**base, "commodity": "Potatoes", "variety": "RUSSET", "unit": "5 lb bag", "wtd_avg_price": "3.49"},
        {**base, "commodity": "Potatoes", "variety": "ROUND RED", "unit": "per lb", "wtd_avg_price": "0.97"},  # not white
        {**base, "commodity": "Apples", "variety": "Honeycrisp", "unit": "per lb", "wtd_avg_price": "1.86"},  # not Red Delicious
        {**base, "commodity": "Strawberries", "unit": "1 lb package", "wtd_avg_price": "3.74"},  # -> per 12 oz
        {**base, "commodity": "Lettuce", "variety": "Iceberg", "unit": "each", "wtd_avg_price": "1.96"},
        {**base, "commodity": "Blueberries", "unit": "1 pint (11-12 oz cntr w/ lid)", "wtd_avg_price": "3.64"},
        {**base, "region": "HAWAII U.S.", "commodity": "Bananas", "unit": "per lb", "wtd_avg_price": "0.99"},
    ]
    reasons = {}
    out = ams.parse_rows(ams.flatten([{"reportSection": "Report Detail", "results": rows}]), "retail_advertised",
                         "3324", reasons)
    got = {(r["slug"], r["variant"]): r for r in out}
    assert set(got) == {("bananas", "conventional||lb"), ("potatoes_white", "conventional|russet|5lb"),
                        ("strawberries", "conventional||1lb"), ("lettuce_iceberg", "conventional|iceberg|each")}
    b = got[("bananas", "conventional||lb")]
    assert (b["region_code"], b["obs_date"], b["price"], b["price_low"], b["sample_n"]) == (
        "AMS_SOUTHEAST", date(2026, 12, 4), 0.54, 0.39, 1234)
    assert got[("potatoes_white", "conventional|russet|5lb")]["price"] == 0.698
    assert got[("strawberries", "conventional||1lb")]["price"] == round(3.74 * 0.75, 4)
    assert "HAWAII U.S." in reasons["region_not_mapped"]


def test_ams_parse_real_mars_field_names():
    """Row shapes copied from the MARS API response for report 3324 (December 2026)."""
    common = {"community": "Fruit", "report_begin_date": "12/05/2026", "report_end_date": "12/11/2026",
              "published_date": "12/11/2026 16:48:16", "slug_id": 3324, "organic": "No"}
    rows = [
        {**common, "commodity": "Bananas", "variety": "N/A", "region": "Northeast", "size": "per lb",
         "price_Range": "0.59 - 0.69", "stores_with_Ads": 380, "wtd_Avg_Price": 0.60, "%_Marked_Local": None,
         "_section": "Report by Region"},
        {**common, "commodity": "Bananas", "variety": "N/A", "region": "SouthCentral", "size": "per lb",
         "price_Range": "0.49", "stores_with_Ads": 97, "wtd_Avg_Price": 0.49, "_section": "Report by Region"},
        {**common, "commodity": "Bananas", "variety": "N/A", "region": "Northeast", "size": "per lb",
         "store_count": 380, "wtd_avg_price": 0.60, "_section": "Report Details"},   # duplicate of the first row
        {**common, "commodity": "Bananas", "variety": "N/A", "region": "National", "size": "per lb",
         "store_count": 1243, "wtd_avg_price": 0.59, "_section": "Report Details"},
        {"report_date": "12/11/2026", "_section": "Report Header"},
    ]
    out = ams.parse_rows(rows, "retail_advertised", "3324")
    by_region = {r["region_code"]: r for r in out}
    assert set(by_region) == {"AMS_NORTHEAST", "AMS_SOUTH_CENTRAL", "US"}
    ne = by_region["AMS_NORTHEAST"]
    assert (ne["price"], ne["price_low"], ne["price_high"], ne["sample_n"], ne["variant"], ne["obs_date"]) == (
        0.60, 0.59, 0.69, 380, "conventional||lb", date(2026, 12, 11))
    assert by_region["AMS_SOUTH_CENTRAL"]["price_low"] == by_region["AMS_SOUTH_CENTRAL"]["price_high"] == 0.49
    assert by_region["US"]["sample_n"] == 1243


def test_redact_api_keys():
    from fso.ingest.base import _redact
    assert _redact("for url 'https://api.eia.gov/x?api_key=abc123&frequency=weekly'") == (
        "for url 'https://api.eia.gov/x?api_key=***&frequency=weekly'")


def test_ams_organic_section():
    rows = [{"report_date": "12/04/2026", "region": "NATIONAL", "commodity": "Bananas", "unit": "per lb",
             "wtd_avg_price": "0.78"}]
    out = ams.parse_rows(ams.flatten([{"reportSection": "National Organic Summary", "results": rows}]),
                         "retail_advertised", "3324")
    assert out[0]["variant"].startswith("organic") and out[0]["region_code"] == "US"


def test_parse_pack():
    assert ams.parse_pack("per lb") == ("lb", 1.0)
    assert ams.parse_pack("24 oz bag") == ("24oz", 1.5)
    assert ams.parse_pack("3 count filmbag") is None


def test_weather_parse():
    payload = {"daily": {"time": ["2026-12-01"], "temperature_2m_max": [18.2],
                         "temperature_2m_min": [None], "precipitation_sum": [3.1]}}
    rows = weather.parse(payload, "salinas_ca")
    assert {r["series_code"] for r in rows} == {"WX_TMAX:salinas_ca", "WX_PRECIP:salinas_ca"}


def test_eia_parse():
    payload = {"response": {"data": [{"period": "2026-12-08", "series": "EMD_EPD2D_PTE_NUS_DPG", "value": 3.71}]}}
    assert eia.parse(payload)[0]["region_code"] == "US"


def test_store_band_adds_spreads_in_quadrature():
    lo, hi = store_range.band(0.64, 0.65, 0.66, 0.08, 0.10)
    assert round(lo, 4) == round(0.65 * np.exp(-np.hypot(0.08, np.log(0.65 / 0.64))), 4)
    assert hi > 0.65 * np.exp(0.10)
    # no store spread -> the model band itself
    assert np.allclose(store_range.band(0.64, 0.65, 0.66, 0, 0), (0.64, 0.66))


def test_d2_matches_textbook_constants():
    # expected range of 2, 5, 10 standard normal draws (control-chart d2 constants)
    assert np.allclose(store_range.d2([1, 2, 5, 10]), [0.0, 1.128, 2.326, 3.078], atol=2e-3)


def test_fit_sigma_recovers_simulated_spread():
    rng = np.random.default_rng(0)
    n = rng.integers(10, 400, 800).astype(float)
    sigma, c = 0.15, 10.0
    gap = np.array([np.ptp(rng.normal(0, sigma, max(int(k / c), 1))) for k in n])
    s_hat, c_hat = store_range.fit_sigma(gap, n)
    assert abs(s_hat - sigma) / sigma < 0.15 and 5 <= c_hat <= 20


def test_store_spread_rows():
    import pandas as pd
    prices = pd.DataFrame({
        "price_type": "retail_advertised", "commodity_id": 1, "region_code": ["AMS_MIDWEST", "AMS_MIDWEST", "US"],
        "obs_date": pd.to_datetime(["2026-11-06", "2026-11-13", "2026-11-13"]), "variant": "conventional||lb",
        "price": [0.60, 0.59, 0.59], "price_low": [0.50, 0.59, 0.40], "price_high": [0.70, 0.59, 0.90],
        "sample_n": [100, 40, 900]})
    s = store_range.ad_spreads(prices)
    assert len(s) == 2  # national row skipped; a one-price week is kept (it says the stores agreed)
    assert np.isclose(s.gap.iloc[0], np.log(0.7 / 0.5))


def test_rate_price_tiers():
    # bananas from the first real run: fair 0.65, normal range 0.55-0.80
    v = lambda p: rate_price(p, 0.55, 0.65, 0.80)
    assert v(0.50)["verdict"] == "great deal"
    assert v(0.58)["verdict"] == "good price"
    assert v(0.69)["verdict"] == "typical"
    assert v(0.76)["verdict"] == "above average"
    assert v(0.82)["verdict"] == "overpriced"
    assert v(0.65)["store_percentile"] == 50 and v(0.80)["store_percentile"] == 90
    assert v(0.69)["tiers"]["typical"] == "0.60-0.73"
    assert v(0.80)["verdict"] == "above average"  # the top of the normal range is still inside it


def _simulated_spreads(sigmas: dict, rows: int, one_price_share: dict | None = None, seed: int = 0):
    """AMS-like region-weeks: gap = range of n/c store prices with spread sigma (per commodity)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    out = []
    for cid, sigma in sigmas.items():
        n = rng.integers(20, 400, rows).astype(float)
        draws = [rng.normal(0, sigma, max(int(k / 10), 2)) for k in n]
        gap = np.array([np.ptp(d) for d in draws])
        share = (one_price_share or {}).get(cid, 0.0)
        gap[rng.random(rows) < share] = 0.0            # weeks where only one chain advertised
        out.append(pd.DataFrame({"commodity_id": cid, "region_code": "AMS_MIDWEST", "gap": gap, "n": n,
                                 "obs_date": pd.date_range("2024-01-07", periods=rows, freq="W"),
                                 "down": gap / 2, "up": gap / 2}))
    return pd.concat(out, ignore_index=True)


def test_thin_items_borrow_spread_from_the_rest():
    # item 3 has the same true spread as the others, but 85% of its weeks show only one price
    s = _simulated_spreads({1: 0.2, 2: 0.2, 3: 0.2}, 150, {3: 0.85})
    alone = store_range.estimate(s, shrink_k=0)
    pooled = store_range.estimate(s, shrink_k=50)
    assert alone.fit[3]["informative_rows"] < 40 and alone.fit[1]["informative_rows"] == 150
    # pooling moves the thin item toward the others, and barely moves the well-measured ones
    assert pooled.fit[3]["sigma"] > alone.fit[3]["sigma"]
    assert pooled.fit[3]["own_weight"] < 0.5 < pooled.fit[1]["own_weight"]
    assert abs(pooled.fit[1]["sigma"] - alone.fit[1]["sigma"]) < 0.02


def test_choose_window_returns_window_and_pooling():
    s = _simulated_spreads({1: 0.15, 2: 0.25}, 160)
    years, k, report = store_range.choose_window(s)
    assert k in store_range.SHRINK_K and report["chosen_shrink_k"] == k
    assert years in store_range.WINDOWS_YEARS and "by_shrink_k" in report


def test_chosen_pooling_never_leaves_a_thin_item_without_spread():
    # item 3 almost never shows two prices, before and during the holdout year, so "no spread" predicts its gaps best
    s = _simulated_spreads({1: 0.2, 2: 0.2, 3: 0.2}, 160, {3: 0.95})
    years, k, _ = store_range.choose_window(s)
    est = store_range.estimate(s, years, shrink_k=k)
    assert k >= 100
    assert est.fit[3]["sigma_own"] < 0.05 and est.fit[3]["sigma"] > 0.1
