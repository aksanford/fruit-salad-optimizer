set +e
python - <<'PY'
import json, httpx
from datetime import date, timedelta
from fso.ingest.ams import list_reports, flatten
from fso.config import settings
reps = list_reports()
for r in reps:
    mt = r.get("market_types", [])
    if any(k in m for m in mt for k in ("Shipping", "Movement", "Truck", "Trend")):
        print("REP", r["slug_id"], r["slug_name"], "|", r["report_title"], "|", mt, r.get("report_date"))
def get(slug, q):
    r = httpx.get(f"{settings.ams_url}/{slug}", params={"q": q, "allSections": "true"},
                  auth=(settings.ams_api_key, ""), timeout=180)
    print("STATUS", slug, r.status_code, len(r.content))
    try:
        return flatten(r.json())
    except Exception as e:
        print("ERR", e, r.text[:300]); return []
end = date.today(); start = end - timedelta(days=10)
q = f"report_begin_date={start:%m/%d/%Y}:{end:%m/%d/%Y}"
for slug in ["1662", "2375", "3283", "3123", "3125", "2402"]:
    rows = get(slug, q)
    secs = {}
    for x in rows:
        secs.setdefault(x.get("_section"), []).append(x)
    for s, xs in secs.items():
        print("SECTION", slug, s, len(xs))
        for x in xs[:3]:
            print("ROW", slug, json.dumps(x)[:900])
    print("COMMODITIES", slug, sorted({str(x.get("commodity")) for x in rows})[:80])
print("1662 in 2016:", len(get("1662", "report_begin_date=01/01/2016:01/31/2016")))
print("3283 in 2016:", len(get("3283", "report_begin_date=01/01/2016:01/10/2016")))
PY
echo "=== census"
curl -s -m 60 "https://api.census.gov/data/timeseries/intltrade/imports/hs?get=CTY_CODE,CTY_NAME,GEN_VAL_MO,GEN_QY1_MO,UNIT_QY1&I_COMMODITY=080390&time=2026-09" | head -c 1500; echo
echo "=== FRED"
for s in DEXMXUS WPU01110102; do curl -s -m 30 "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s" | tail -2; sleep 3; done
