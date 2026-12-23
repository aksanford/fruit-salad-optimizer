"""Local calendar day, and the extra width for anchors older than the model trains on."""
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from fso import config
from fso import features as F


def test_evening_run_after_midnight_utc_keeps_the_us_date(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 23, 0, 40, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(config, "datetime", Clock)
    assert config.local_today() == date(2026, 12, 22)


def test_old_anchor_widening_grows_with_the_gap_and_with_the_item():
    months = pd.date_range("2016-01-15", periods=120, freq=pd.DateOffset(months=1))
    rng = np.random.default_rng(0)
    walk = lambda sd: np.exp(np.cumsum(rng.normal(0, sd, len(months))))
    retail = pd.concat([pd.DataFrame(dict(commodity_id=c, region_code="US", obs_date=months, price=walk(sd)))
                        for c, sd in ((1, 0.02), (2, 0.10))])
    assert F.gap_sigma(retail, 1, 100) == 0.0
    assert 0 < F.gap_sigma(retail, 1, 101) <= F.gap_sigma(retail, 1, 170) < F.gap_sigma(retail, 2, 170)
    df = pd.DataFrame(dict(commodity_id=[1, 1], anchor_date=pd.to_datetime(["2026-09-15", "2026-11-15"]),
                           target_date=pd.Timestamp("2027-01-20")))
    lr = np.array([[-0.02, 0.0, 0.03], [-0.02, 0.0, 0.03]])
    out = F.widen_old(df, lr, retail)
    assert out[0, 0] < -0.02 and out[0, 2] > 0.03 and out[0, 1] == 0.0
    np.testing.assert_allclose(out[1], lr[1])
