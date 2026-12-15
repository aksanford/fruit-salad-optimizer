from datetime import date

from fso.ingest import ams, bls, eia, weather
from fso.model import rate_price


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


def test_ams_parse_maps_region_commodity_and_filters_units():
    rows = [
        {"report_date": "12/12/2026", "region": "SOUTHEAST U.S.", "commodity": "Bananas", "unit": "per pound",
         "organic": "N", "weighted_avg_price": "0.54", "price_min": "0.39", "price_max": "0.69", "store_count": "1234"},
        {"report_date": "12/12/2026", "region": "NATIONAL", "commodity": "Bananas", "unit": "each",  # wrong unit
         "weighted_avg_price": "0.25"},
        {"report_date": "12/12/2026", "region": "MARS", "commodity": "Bananas", "unit": "per pound",  # unknown region
         "weighted_avg_price": "0.50"},
    ]
    out = ams.parse_rows(ams.flatten([{"results": rows}]), "retail_advertised", "3324")
    assert len(out) == 1
    r = out[0]
    assert (r["slug"], r["region_code"], r["obs_date"], r["price"], r["sample_n"]) == (
        "bananas", "AMS_SOUTHEAST", date(2026, 12, 12), 0.54, 1234)
    assert r["variant"] == "conventional"


def test_weather_parse():
    payload = {"daily": {"time": ["2026-12-01"], "temperature_2m_max": [18.2],
                         "temperature_2m_min": [None], "precipitation_sum": [3.1]}}
    rows = weather.parse(payload, "salinas_ca")
    assert {r["series_code"] for r in rows} == {"WX_TMAX:salinas_ca", "WX_PRECIP:salinas_ca"}


def test_eia_parse():
    payload = {"response": {"data": [{"period": "2026-12-08", "series": "EMD_EPD2D_PTE_NUS_DPG", "value": 3.71}]}}
    assert eia.parse(payload)[0]["region_code"] == "US"


def test_rate_price():
    assert rate_price(0.9, 1, 1.2, 1.4)["verdict"] == "great deal"
    assert rate_price(1.3, 1, 1.2, 1.4)["verdict"] == "typical"
    assert rate_price(1.5, 1, 1.2, 1.4)["verdict"] == "overpriced"
