"""Temporary, read-only: compare the store spread before and after pooling on the real data."""
import json

import numpy as np
import pandas as pd

from fso import features as F, model as M, store_range as SR
from fso.db import engine

frames = F.load_frames()
slug = dict(zip(frames["commodities"].commodity_id, frames["commodities"].slug))
spreads = SR.ad_spreads(frames["prices"])
print("ad rows", len(spreads), spreads.obs_date.min(), spreads.obs_date.max())
years, k, report = SR.choose_window(spreads)
print("HOLDOUT", json.dumps(report, indent=1, default=str))
old = SR.estimate(spreads, years if years else None, shrink_k=0)
new = SR.estimate(spreads, years, shrink_k=k)
print("chosen window", years, "K", k)
for c in sorted(new.fit):
    print(f"{slug[c]:18s} old sigma {old.fit[c]['sigma']:.3f}  new {new.fit[c]['sigma']:.3f}  "
          f"informative {new.fit[c]['informative_rows']}/{new.fit[c]['rows']} weight {new.fit[c]['own_weight']}  "
          f"old halves {np.round(old.by_commodity[c], 3)} new {np.round(new.by_commodity[c], 3)}")
print("pooled", np.round(new.pooled, 3))
# sensitivity of the holdout to K for the chosen window
for kk in SR.SHRINK_K:
    print("K", kk, report["by_shrink_k"].get(f"{report['chosen_window']} K={kk}"))
# per-item holdout error, own vs pooled, chosen window
cutoff = spreads.obs_date.max() - pd.DateOffset(years=1)
test = spreads[spreads.obs_date > cutoff]
for c in sorted(new.fit):
    t = test[test.commodity_id == c]
    e0 = SR._score(SR.estimate(spreads, years, cutoff, 0), t)
    e1 = SR._score(SR.estimate(spreads, years, cutoff, k), t)
    print(f"holdout {slug[c]:18s} rows {e0['rows']} err own {e0['error']:.4f} pooled {e1['error']:.4f} "
          f"obs/pred own {e0['median_obs_over_pred']} pooled {e1['median_obs_over_pred']}")
# Kroger chain check, old vs new
run_id, bundle = M.latest_model()
shelf = M._shelf_with_predictions(frames, bundle)
kro = shelf[shelf.source.isin(SR.SINGLE_CHAIN_SOURCES)]
for name, sp in (("old", old), ("new", new)):
    cc = SR.chain_check(kro, sp, slug)
    print("KROGER", name, json.dumps({kk: v for kk, v in cc.items() if kk != "by_item"}),
          json.dumps({i: (v["inside"], v["below"], v["above"], v["median_percentile"]) for i, v in cc.get("by_item", {}).items()}))
# today's US ranges
pred = pd.read_sql("SELECT commodity, region_code, p10, p50, p90, store_low, store_high FROM latest_prediction "
                   "WHERE region_code='US' AND target_date >= current_date - 7", engine())
cid = {v: kk for kk, v in slug.items()}
for r in pred.itertuples():
    lo, hi = SR.band(float(r.p10), float(r.p50), float(r.p90), *new.get(cid[r.commodity]))
    print(f"US {r.commodity:18s} fair {float(r.p50):.2f} now {float(r.store_low):.2f}-{float(r.store_high):.2f} "
          f"new {lo:.2f}-{hi:.2f}  (+6% pct now {M.rate_price(float(r.p50)*1.06, float(r.store_low), float(r.p50), float(r.store_high))['store_percentile']}"
          f", new {M.rate_price(float(r.p50)*1.06, lo, float(r.p50), hi)['store_percentile']})")
