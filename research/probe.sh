set +e
echo "=== MARS report list"
fso ams-reports > /tmp/reports.jsonl; wc -l /tmp/reports.jsonl
grep -iE "shipping point|movement|shipment|truck|import|fob" /tmp/reports.jsonl | cut -c1-300
echo "=== drought"
curl -s -m 30 "https://usdmdataservices.unl.edu/api/StateStatistics/GetDroughtSeverityStatisticsByAreaPercent?aoi=06&startdate=1/1/2024&enddate=2/1/2024&statisticsType=1" -H "Accept: application/json" | head -c 600; echo
echo "=== FRED"
curl -s -m 30 "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXMXUS" | head -3
curl -s -m 30 "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WPU01110102" | tail -2
echo "=== census"
curl -s -m 30 "https://api.census.gov/data/timeseries/intltrade/imports/hs?get=GEN_VAL_MO,GEN_QY1_MO,CTY_CODE&I_COMMODITY=080390&time=2024-06&CTY_CODE=-" | head -c 600; echo
echo "=== NASS (no key)"
curl -s -m 30 -o /dev/null -w "%{http_code}\n" "https://quickstats.nass.usda.gov/api/api_GET/?commodity_desc=LETTUCE&format=JSON"
