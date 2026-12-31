"""The page says which day its fair prices are for, so /items must date them by the calendar predictions use."""
from datetime import date

import pytest

from fso import api


@pytest.mark.parametrize("made_for, age", [(date(2026, 12, 31), 0), (date(2026, 12, 30), 1), (date(2026, 12, 28), 3),
                                          (date(2027, 1, 1), 0)])
def test_items_say_how_old_the_prediction_is(monkeypatch, made_for, age):
    row = {"commodity": "bananas", "commodity_name": "Bananas", "category": "fruit", "unit": "lb", "region_code": "US",
           "p10": 0.6, "p50": 0.65, "p90": 0.7, "store_low": 0.5, "store_high": 0.8,
           "target_date": made_for, "anchor_date": date(2026, 11, 1)}
    monkeypatch.setattr(api.BB, "latest_rows", lambda region: {"bananas": row})
    monkeypatch.setattr(api.RW, "signals", dict)
    monkeypatch.setattr(api, "local_today", lambda: date(2026, 12, 31))
    [item] = api.items("US")
    assert (item["as_of"], item["age_days"]) == (made_for, age)
