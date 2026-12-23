"""What `fso daily --strict` reports, and merging items a USDA report lists twice in one week."""
import os
from datetime import date

import pytest

from fso.ingest.ams import merge_duplicates
from fso.pipeline import STALE_AFTER_DAYS, stale_sources


def _ad(price, n, low=None, high=None, region="US", variant="conventional|vine ripes|lb"):
    return dict(source="ams_3324", price_type="retail_advertised", slug="tomatoes_field", region_code=region,
                obs_date=date(2026, 12, 11), variant=variant, price=price, price_low=low, price_high=high,
                sample_n=n, raw={"p": price})


def test_two_prices_for_one_item_are_averaged_by_stores():
    # the national rows appear in two sections of the report: the repeats must not count twice
    rows = [_ad(2.0, 100), _ad(3.0, 300), _ad(2.0, 100, 1.5, 2.5), _ad(3.0, 300, 2.5, 3.5)]
    merged = merge_duplicates(rows)
    assert len(merged) == 1
    m = merged[0]
    assert m["price"] == 2.75 and m["sample_n"] == 400 and (m["price_low"], m["price_high"]) == (1.5, 3.5)
    # the report's order doesn't matter, so the stored price no longer flips on every run
    assert merge_duplicates(rows[::-1])[0]["price"] == 2.75


def test_other_rows_are_untouched():
    rows = [_ad(2.0, 100, 1.0, 3.0), _ad(2.5, 50, region="AMS_SOUTHEAST"), _ad(1.0, 5, variant="organic|vine ripes|lb")]
    assert merge_duplicates(rows) == rows
    same = merge_duplicates([_ad(2.0, 100), _ad(2.0, 100, 1.5, 2.5)])
    assert len(same) == 1 and same[0]["price"] == 2.0 and same[0]["sample_n"] == 100 and same[0]["price_low"] == 1.5


def test_quiet_source_is_reported_on_the_first_day_and_then_weekly():
    newest = date(2026, 1, 1)
    limit = STALE_AFTER_DAYS["ams_3324"]
    days = [d for d in range(60) if stale_sources({"ams_3324": newest}, date.fromordinal(newest.toordinal() + d))]
    assert days == [d for d in range(limit + 1, 60, 7)]
    assert stale_sources({}, newest) == []     # never fetched (no key): not reported


def test_strict_names_what_is_wrong(monkeypatch):
    from typer.testing import CliRunner

    from fso import pipeline
    from fso.cli import app

    result = {"failed_sources": [], "has_predictions_today": True, "accuracy_drift": [],
              "lost_predictions": ["lemons (US, W)"], "stale_sources": ["eia (newest data 2026-11-01)"]}
    monkeypatch.setattr(pipeline, "daily", lambda *a: result)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    got = CliRunner().invoke(app, ["daily", "--strict"])
    assert got.exit_code == 1
    assert "::error::no prediction today for lemons (US, W)" in got.output and "::error::no new data from eia" in got.output
    result.update(lost_predictions=[], stale_sources=[])
    assert CliRunner().invoke(app, ["daily", "--strict"]).exit_code == 0


@pytest.mark.skipif(os.getenv("FSO_TEST_DB") != "1", reason="set FSO_TEST_DB=1 to run")
def test_item_that_drops_out_is_reported_once():
    from sqlalchemy import text

    from fso.db import commodity_ids, init_db, tx
    from fso.pipeline import _lost_predictions, _newest_by_source

    init_db()
    days = [date(2001, 1, d) for d in (1, 2, 3)]
    clean = text("DELETE FROM prediction WHERE target_date < '2002-01-01'")
    with tx() as conn:
        conn.execute(clean)
        ids = commodity_ids(conn)
        for day, slug, region in [(days[0], "bananas", "US"), (days[0], "lemons", "US"), (days[0], "lemons", "W"),
                                  (days[1], "bananas", "US"), (days[2], "bananas", "US")]:
            conn.execute(text("""INSERT INTO prediction (commodity_id, region_code, target_date, p10, p50, p90)
                                 VALUES (:c, :r, :d, 1, 2, 3)"""), {"c": ids[slug], "r": region, "d": day})
    try:
        assert _lost_predictions(days[1]) == ["lemons (US, W)"]
        assert _lost_predictions(days[2]) == [] and _lost_predictions(days[0]) == []
        assert isinstance(_newest_by_source(), dict)
    finally:
        with tx() as conn:
            conn.execute(clean)
