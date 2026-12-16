from datetime import date

import numpy as np
import pandas as pd

from fso import features as F
from fso import store_range as SR
from fso.ingest import kroger, terminal


def test_terminal_parse_keeps_matching_conventional_field_rows_and_averages_the_week():
    base = {"_section": "Report Details", "organic": "N", "environment": "N/A", "item_size": "N/A",
            "origin": "Mexico", "package": "40 lb cartons"}
    rows = [
        {**base, "report_date": "12/14/2026", "commodity": "Bananas", "variety": "N/A",
         "low_price": "20.00", "high_price": "24.00", "mostly_low_price": "21.00", "mostly_high_price": "23.00"},
        {**base, "report_date": "12/15/2026", "commodity": "Bananas", "variety": "N/A", "low_price": "24.00",
         "high_price": "24.00"},
        {**base, "report_date": "12/15/2026", "commodity": "Bananas", "variety": "MANZANO", "low_price": "30.00"},
        {**base, "report_date": "12/15/2026", "commodity": "Bananas", "variety": "N/A", "organic": "Y",
         "low_price": "30.00"},
        {**base, "report_date": "12/15/2026", "commodity": "Tomatoes", "variety": "VINE RIPES",
         "environment": "Greenhouse", "low_price": "30.00"},
    ]
    reasons = {}
    out = terminal.parse_rows(rows, "TM_CHICAGO", reasons)
    assert len(out) == 1
    r = out[0]
    # 12/14 (Monday) and 12/15 fall in the week ending Sunday 12/20; mostly-range midpoint 22 and 24 average to 23
    assert (r["slug"], r["obs_date"], r["price"], r["sample_n"]) == ("bananas", date(2026, 12, 20), 23.0, 2)
    assert r["variant"] == "|40 lb cartons||mexico"
    assert reasons["organic"] == 1 and reasons["greenhouse"] == 1


def test_terminal_query_quotes_names_with_commas():
    assert terminal._query_names(1) == '"Lettuce, Iceberg","Lettuce, Romaine",Tomatoes'


def test_wholesale_index_ignores_changes_in_which_series_are_quoted():
    weeks = pd.date_range("2026-01-04", periods=4, freq="W")
    rows = []
    for i, w in enumerate(weeks):
        rows.append(("a", w, 20.0 * 1.1 ** i))       # cheap series, rises 10% a week
        if i >= 2:
            rows.append(("b", w, 40.0 * 1.1 ** i))   # dear series appears in week 3: not a price jump
    p = pd.DataFrame(rows, columns=["variant", "obs_date", "price"]).assign(
        price_type="wholesale", commodity_id=1, region_code="TM_X", parent_code="MW")
    idx = F.wholesale_index(p)
    us = idx[idx.region_code == "US"].sort_values("obs_date").whl_idx.to_numpy()
    assert np.allclose(np.diff(us), np.log(1.1))


def test_kroger_pick_prefers_loose_then_usual_pack_and_promo_price():
    def prod(desc, size, sold, regular, promo=None, organic="NO"):
        return {"description": desc, "categories": ["Produce"], "organicClaimName": organic, "productId": desc,
                "items": [{"size": size, "soldBy": sold, "price": {"regular": regular, "promo": promo}}]}
    got = kroger.pick("strawberries", [prod("Fresh Strawberries - 2 LB Clamshell", "2 lb", "UNIT", 7.99),
                                       prod("Fresh Strawberries - 1 LB Clamshell", "1 lb", "UNIT", 4.79, 3.5),
                                       prod("Fresh Organic Strawberries", "1 lb", "UNIT", 5.99, organic="ORGANIC CLAIM")])
    assert got["pack"] == "1lb" and got["price"] == round(3.5 * 0.75, 4)   # per 12 oz, at the promo price
    got = kroger.pick("bananas", [prod("Fresh Bunch of Bananas", "1 lb", "WEIGHT", 0.55),
                                  prod("Fresh Plantain - Single", "1 ea", "UNIT", 0.75)])
    assert (got["pack"], got["price"]) == ("loose_lb", 0.55)
    assert kroger.pick("lemons", [prod("Fresh Large Lemon - Each", "1 each", "UNIT", 0.85)]) is None


def test_chain_check_counts_prices_inside_and_outside_the_range():
    spread = SR.StoreSpread(by_commodity={1: (0.2, 0.2)})
    shelf = pd.DataFrame({"commodity_id": [1, 1, 1], "variant": ["s1|lb", "s2|lb", "s3|lb"],
                          "obs_date": [date(2026, 12, 16)] * 3, "price": [1.0, 0.5, 2.0],
                          "p10": 0.99, "p50": 1.0, "p90": 1.01})
    out = SR.chain_check(shelf, spread, {1: "bananas"})
    assert (out["prices"], out["inside"], out["below"], out["above"], out["stores"]) == (3, 0.333, 0.333, 0.333, 3)
