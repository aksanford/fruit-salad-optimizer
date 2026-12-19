from datetime import date

import numpy as np
import pandas as pd

from fso import features as F
from fso.ingest import macro, supply


def test_shipping_point_parse_averages_week_per_series_and_drops_organic_and_other_items():
    base = {"_section": "Report Details", "organic": "N", "env": "N/A", "pkg": "cartons", "item_size": "95s",
            "district": "CALIFORNIA DISTRICT", "commodity": "Oranges", "var": "NAVEL"}
    rows = [
        {**base, "report_date": "12/14/2026", "mostly_low_price": "20", "mostly_high_price": "22"},
        {**base, "report_date": "12/16/2026", "low_price": "23", "high_price": "25"},
        {**base, "report_date": "12/16/2026", "var": "VALENCIA", "low_price": "30"},
        {**base, "report_date": "12/16/2026", "organic": "Y", "low_price": "40"},
        {**base, "report_date": "12/16/2026", "commodity": "Tomatoes", "var": "VINE RIPES", "env": "GREENHOUSE",
         "low_price": "15"},
    ]
    reasons = {}
    out = supply.parse_shipping_point(rows, "fresno", reasons)
    assert len(out) == 1
    r = out[0]
    assert r["series_code"] == "SP:oranges_navel:fresno|navel|cartons|95s|california district"
    assert (r["obs_date"], r["value"]) == (date(2026, 12, 20), 22.5)
    assert reasons["organic_or_greenhouse"] == 2 and reasons["not_matched"] == 1


def test_movement_parse_sums_pounds_by_week_and_splits_imports():
    base = {"_section": "Report Details", "commodity": "Lemons", "organic": "No", "variety": None}
    rows = [
        {**base, "report_begin_date": "12/14/2026", "import/Export": "D (domestic)", "1 lb units": 2_000_000},
        {**base, "report_begin_date": "12/15/2026", "import/Export": "D (domestic)", "1 lb units": 1_000_000},
        {**base, "report_begin_date": "12/15/2026", "import/Export": "I (import)", "1 lb units": None,
         "ttd 10000 lb units": 50},
        {**base, "report_begin_date": "12/15/2026", "import/Export": "E (export)", "1 lb units": 9_000_000},
    ]
    out = {r["series_code"]: r["value"] for k in ("DOM", "IMP") for r in supply.parse_movement(rows, k)}
    assert out == {"MOVE_DOM:lemons": 3.0, "MOVE_IMP:lemons": 0.5}


def test_truck_parse_keys_by_lane():
    rows = [{"report_Begin_Date": "12/14/2026", "commodity": "Lettuce, Iceberg", "district": "SALINAS",
             "destination_city": "Atlanta", "low_price": "7000", "high_price": "7400"}]
    (r,) = supply.parse_truck(rows)
    assert r["series_code"] == "TRUCK:lettuce_iceberg:salinas|atlanta" and r["value"] == 7200


def test_drought_dsci_same_for_categorical_and_cumulative_layouts():
    cat = [{"mapDate": "2024-01-30T00:00:00", "none": 50, "d0": 20, "d1": 20, "d2": 10, "d3": 0, "d4": 0}]
    cum = [{"mapDate": "2024-01-30T00:00:00", "none": 50, "d0": 50, "d1": 30, "d2": 10, "d3": 0, "d4": 0}]
    assert macro.parse_drought(cat, "CA")[0]["value"] == macro.parse_drought(cum, "CA")[0]["value"] == 90


def test_fred_parse_skips_holidays():
    rows = macro.parse_fred("observation_date,DEXMXUS\n2026-12-10,19.886\n2026-12-11,.\n", "FX_MXN")
    assert [(r["obs_date"], r["value"]) for r in rows] == [(date(2026, 12, 10), 19.886)]


def test_supply_features_use_only_data_published_before_the_target():
    commodities = pd.DataFrame({"commodity_id": [1], "slug": ["lemons"]})
    weeks = pd.date_range("2025-01-05", periods=80, freq="7D")
    cov = pd.concat([
        pd.DataFrame({"series_code": "SP:lemons:a", "region_code": "US", "obs_date": weeks,
                      "value": np.where(weeks < pd.Timestamp("2026-03-01"), 10.0, 12.0)}),
        pd.DataFrame({"series_code": "MOVE_DOM:lemons", "region_code": "US", "obs_date": weeks, "value": 5.0}),
        pd.DataFrame({"series_code": "FX_MXN", "region_code": "US", "obs_date": weeks, "value": 20.0}),
    ])
    rows = pd.DataFrame({"commodity_id": [1, 1], "region_code": ["US", "US"],
                         "anchor_date": pd.to_datetime(["2026-01-15", "2026-01-15"]),
                         "target_date": pd.to_datetime(["2026-02-20", "2026-04-20"])})
    out = F._shipping_features(rows.copy(), cov, commodities)
    assert out.ship_since_anchor.iloc[0] == 0                       # the jump came after the first target
    assert abs(out.ship_since_anchor.iloc[1] - np.log(1.2)) < 1e-9
    out = F._weekly_sum_features(rows.copy(), cov, commodities)
    assert out.move_yoy.iloc[1] == 0 and out.imp_share.iloc[1] == 0
    out = F._peso_features(rows.copy(), cov)
    assert out.mxn_since_anchor.iloc[1] == 0


def test_rise_warning_on_a_big_four_week_shipping_point_jump_only_when_recent():
    from fso import rise_watch as RW
    weeks = pd.date_range("2026-10-04", periods=10, freq="7D")       # Sundays to 2026-12-06
    jump = np.where(weeks >= pd.Timestamp("2026-11-22"), 16.0, 10.0)  # +60% in the last 3 weeks
    sp = pd.concat([
        pd.DataFrame({"series_code": "SP:strawberries:a", "obs_date": weeks, "value": jump}),
        pd.DataFrame({"series_code": "SP:strawberries:b", "obs_date": weeks, "value": jump * 2}),
        pd.DataFrame({"series_code": "SP:lemons:a", "obs_date": weeks, "value": jump}),
        pd.DataFrame({"series_code": "SP:tomatoes_field:a", "obs_date": weeks, "value": 20.0}),
    ])
    out = RW.changes(sp, date(2026, 12, 10))
    assert out["strawberries"]["warning"] and out["strawberries"]["shipping_point_change_pct"] == 60.0
    assert out["strawberries"]["as_of"] == "2026-12-06"
    # lemons rose as much, but big retail jumps almost never follow for them: no warning
    assert not out["lemons"]["warning"] and out["lemons"]["shipping_point_change_pct"] == 60.0
    assert not out["tomatoes_field"]["warning"] and out["tomatoes_field"]["shipping_point_change_pct"] == 0
    assert RW.changes(sp, date(2027, 1, 20)) == {}                       # quotes too old: no warning
    # +30% is below the threshold (+49%): shown as a change, but no warning
    smaller = sp.assign(value=np.where(sp.value.isin([16.0, 32.0]), sp.value * 13 / 16, sp.value))
    out = RW.changes(smaller, date(2026, 12, 10))
    assert not out["strawberries"]["warning"] and out["strawberries"]["shipping_point_change_pct"] == 30.0


def test_rise_backtest_counts_alerts_and_jumps():
    from fso import rise_watch as RW
    weeks = pd.date_range("2025-11-02", "2026-03-29", freq="7D")
    # strawberries: shipping point +60% during January -> alert on Feb 1; BLS February +20%
    v = np.where(weeks >= pd.Timestamp("2026-01-18"), 16.0, 10.0)
    sp = pd.DataFrame({"series_code": "SP:strawberries:a", "obs_date": weeks, "value": v})
    months = pd.to_datetime(["2025-12-15", "2026-01-15", "2026-02-15", "2026-03-15"])
    bls = pd.DataFrame({"slug": "strawberries", "obs_date": months, "price": [3.0, 3.0, 3.6, 3.6]})
    res = RW.backtest(sp, bls, thresholds=(0.4,)).iloc[0]
    assert res.alerts == 1 and res.jumps_caught == 1 and res.jumps == 1 and res.then_up_10pct == 1.0
