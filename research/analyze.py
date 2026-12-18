"""Backtest every candidate group on top of the current model, and export the series for lead-lag analysis."""
import base64
import gzip
import pickle

import pandas as pd

from fso import features as F
from fso.model import backtest

pd.set_option("display.width", 200)
frames = F.load_frames()
df = F.training_rows(frames)
print("training rows", len(df), df.target_date.min(), df.target_date.max())
new = ["ppi", "shipping", "movement", "imports", "truck", "peso", "drought"]
for g in new:
    cols = F.OPTIONAL_GROUPS[g]
    print("NONNULL", g, {c: round(float(df[c].notna().mean()), 3) for c in cols})

# top series keys per item, to check the variety matching
cov = frames["cov"]
sp = cov[cov.series_code.str.startswith("SP:")]
top = sp.groupby("series_code").size().sort_values(ascending=False)
for item, g in top.groupby(top.index.str.split(":").str[1]):
    print("SPKEYS", item, len(g), "|", "; ".join(f"{k.split(':', 2)[2]}={n}" for k, n in g.head(8).items()))

kept = F.FEATURES
sets = {"kept (base+wholesale)": kept}
for g in new:
    sets[f"kept+{g}"] = kept + F.OPTIONAL_GROUPS[g]
sets["kept+all new"] = kept + [c for g in new for c in F.OPTIONAL_GROUPS[g]]
sets["base+shipping (no wholesale)"] = F.BASE_FEATURES + F.SHIPPING_FEATURES
sets["kept+shipping+movement"] = kept + F.SHIPPING_FEATURES + F.MOVEMENT_FEATURES
sets["kept+shipping+imports"] = kept + F.SHIPPING_FEATURES + F.IMPORT_FEATURES
res = backtest(df, sets, folds=5, seeds=5)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\n== Mean over test years")
print(res.groupby("features", sort=False)[["mape_p50", "mape_naive", "pinball", "coverage_raw"]].mean()
      .to_string(float_format=lambda v: f"{v:.4f}"))

prices = frames["prices"]
blob = {"df": df, "cov": cov[~cov.series_code.str.startswith(("WX_",))], "commodities": frames["commodities"],
        "retail": F.retail_series(prices), "adv": F._rollup(prices, "retail_advertised"),
        "whl": F.wholesale_index(prices)}
b = base64.b64encode(gzip.compress(pickle.dumps(blob), 9)).decode()
print("BLOB_LEN", len(b))
for i in range(0, len(b), 60000):
    print("BLOB", b[i:i + 60000])
