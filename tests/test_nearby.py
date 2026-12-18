"""Region and nearest stores from a ZIP code or a location (fso.nearby), with Kroger's API faked."""
import pytest

from fso import nearby as NB


@pytest.mark.parametrize("zip_code,state", [("45202", "OH"), ("02108", "MA"), ("10001", "NY"), ("19901", "DE"),
                                            ("40202", "KY"), ("59601", "MT"), ("88510", "TX"), ("99501", "AK"),
                                            ("00901", None), ("4520", None), ("abcde", None)])
def test_zip_state(zip_code, state):
    assert NB.zip_state(zip_code) == state


def test_every_zip_state_has_a_region():
    from fso.catalog import STATE_REGION
    assert {st for _, _, st in NB._ZIP3_RANGES} <= set(STATE_REGION)


def _loc(lid, state, lat, lon, chain="KROGER", city="Cincinnati"):
    return {"locationId": lid, "chain": chain, "name": f"{chain.title()} {city}",
            "address": {"addressLine1": "1 Main St", "city": city, "state": state, "zipCode": "45202"},
            "geolocation": {"latitude": lat, "longitude": lon}}


class FakeClient:
    def __init__(self, locs):
        self.locs, self.calls = locs, []

    def stores(self, zip_code, n, lat_lon=None, radius_miles=10):
        self.calls.append((zip_code, lat_lon, radius_miles))
        return self.locs[:n]


def test_nearby_by_location_takes_region_from_nearest_store(monkeypatch):
    fake = FakeClient([_loc("01400376", "KY", 39.05, -84.51, city="Newport"), _loc("01400943", "OH", 39.2, -84.4)])
    monkeypatch.setattr(NB, "_client", lambda: fake)
    got = NB.nearby(lat=39.10, lon=-84.51)
    assert got["region"] == "S" and got["state"] == "KY"          # Northern Kentucky is in the South region
    assert [s["id"] for s in got["stores"]] == ["kroger:01400376", "kroger:01400943"]
    assert 3 < got["stores"][0]["distance_miles"] < 4
    assert fake.calls == [(None, (39.10, -84.51), NB.SEARCH_RADIUS_MILES)]


def test_nearby_zip_region_wins_and_works_without_kroger(monkeypatch):
    monkeypatch.setattr(NB, "_client", lambda: None)
    got = NB.nearby(zip_code="02108")
    assert got["region"] == "NE" and got["stores"] == [] and "keys" in got["note"]
    monkeypatch.setattr(NB, "_client", lambda: FakeClient([]))
    got = NB.nearby(zip_code="02108")
    assert got["region"] == "NE" and "No Kroger" in got["note"]


def test_nearby_survives_a_kroger_outage(monkeypatch):
    class Down(FakeClient):
        def stores(self, *a, **k):
            raise RuntimeError("503")
    monkeypatch.setattr(NB, "_client", lambda: Down([]))
    got = NB.nearby(zip_code="45202")
    assert got["region"] == "MW" and got["stores"] == [] and "didn't answer" in got["note"]


def test_nearby_sorts_by_distance_from_the_point(monkeypatch):
    fake = FakeClient([_loc("far", "OH", 39.2, -84.4), _loc("near", "OH", 39.1, -84.5)])
    monkeypatch.setattr(NB, "_client", lambda: fake)
    assert [s["id"] for s in NB.nearby(lat=39.1, lon=-84.5)["stores"]] == ["kroger:near", "kroger:far"]
