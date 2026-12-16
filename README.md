# Fruit Salad Optimizer

Daily fair-market price predictions for produce, nationally and for each US census region, so a shopper can
check whether a shelf price is a good deal.

```
$ fso show --region NE
Bananas                      $  0.66/lb    normal $0.64-$0.69  (2026-12-15)
Strawberries                 $  4.53/12oz  normal $4.34-$4.63  (2026-12-15)
...
$ curl "localhost:8000/check?commodity=strawberries&price=3.99&region=W"
{"fair_price": 4.33, "normal_range": [4.18, 4.54], "verdict": "great deal", "vs_fair_price_pct": -7.9, ...}
```
(Numbers above are from the synthetic demo data, not real prices.)

## How it works

```
 BLS avg retail prices (monthly) ─┐
 BLS CPI fruit & veg (monthly) ───┤
 USDA AMS advertised retail (wkly)┤    ┌────────────┐   ┌──────────────┐   ┌─────────────┐
 USDA AMS wholesale (daily/wkly) ─┼──▶ │  Postgres  │──▶│ features.py  │──▶│ LightGBM    │──▶ prediction table
 EIA diesel (weekly) ─────────────┤    │ (upserts,  │   │ as-of joins, │   │ quantile    │      │
 Open-Meteo weather (daily) ──────┤    │ ingest_run │   │ no leakage   │   │ p10/p50/p90 │      ▼
 Your store prices (CSV) ─────────┘    │ log)       │   └──────────────┘   └─────────────┘   FastAPI /check
                                       └────────────┘
```

- **Target.** The BLS average retail price for each commodity and region. That is the closest public number
  to "what this item normally costs at a grocery store".
- **Model.** Predicts `log(price / last known retail price)` with three quantile LightGBM models (10th, 50th,
  90th percentile). One model is pooled across all commodities and regions. Each training example is anchored
  1 to 3 months back, because BLS publishes about two weeks after month end. That means the model has to
  "nowcast" across a gap. Wholesale, advertised and weather signals are what move the estimate inside that gap.
- **Calibration.** The p10-p90 band (uncertainty about the regional *average*) is widened on the first half of a
  12-month holdout until it covers 80%. The second half reports the coverage on months it was not tuned on.
- **Store-level normal range.** How far one store's price normally sits from the average, measured from the
  lowest and highest prices in USDA's weekly ad report and combined with the band above. It is checked
  against your own shelf prices once you have 30 or more. See [docs/methodology.md](docs/methodology.md).
- **Verdict.** Your price's percentile among stores: under the 10th is "great deal", 10th-25th "good price",
  25th-75th (the middle half) "typical", 75th-90th "above average", over the 90th "overpriced".
- **No stale anchors.** Items whose last BLS price is more than 100 days old get no prediction
  (BLS has discontinued some series). `fso diagnose` lists every series and whether it is current.
- **Fallback.** With fewer than 300 training rows the model falls back to "last price ± historical spread".
- **Schedule.** The worker ingests every source twice a day. If any row was new or changed (tracked in
  `ingest_run.rows_changed`), it writes fresh predictions. It retrains every Sunday. A failing source is logged
  and does not block the others.

## Data sources

| Source | What | Frequency | Key | Status in code |
|---|---|---|---|---|
| [BLS Average Price](https://www.bls.gov/cpi/additional-resources/average-price-publication-list.htm) via API v2 | Retail $/lb for ~10 items, US + 4 census regions | Monthly | Free | Implemented; parser tested against the documented response format |
| BLS CPI (`CUUR####SAF113`, `SAF11`) | Fruit & veg CPI and food-at-home CPI by region | Monthly | Same | Implemented |
| [USDA AMS MyMarketNews](https://mymarketnews.ams.usda.gov/mars-api), report 3324 [National Retail Report](https://mymarketnews.ams.usda.gov/viewReport/3324) | Advertised supermarket prices by AMS region, 270+ retailers | Weekly (Fri) | Free | Implemented. Varieties and pack sizes parsed; `fso ams-audit` shows kept and dropped rows |
| USDA AMS terminal-market reports | Wholesale prices by city | Daily | Same | Plumbing is ready. Add report slugs to `catalog.AMS_REPORTS` (find them with `fso ams-reports --search terminal`) |
| [Open-Meteo archive](https://open-meteo.com/) | Temp/precip at 11 growing areas (Salinas, Yuma, Immokalee, Culiacán, Guayaquil…) | Daily | None | Implemented |
| EIA | Retail diesel, US + PADD regions | Weekly | Free | Implemented |
| Your own CSV | Shelf prices you or users record | Any | n/a | `fso import-csv` |

USDA NASS (crop yields) and ERS (annual fruit and vegetable prices) are good next additions as slow-moving
features. Grocery-store scraping is deliberately left out. Most retailers' terms forbid it. Kroger has an official
[developer API](https://developer.kroger.com/) with store-level prices, which is the cleaner route.

## Run it

**With Docker Desktop (Windows/Mac/Linux):**
```
copy .env.example .env      # then paste in your API keys
docker compose up -d --build
```
Compose starts Postgres; the worker creates tables, does the first backfill, trains, predicts and then stays on schedule.
The API runs at http://localhost:8000/docs.

**Without Docker** (Python 3.11+ and a local Postgres 16):
```
pip install -e .[dev]
set DATABASE_URL=postgresql+psycopg://fso:fso@localhost:5432/fso
fso init-db
fso seed-demo          # optional: synthetic data to try everything without keys
fso train && fso predict && fso show
fso serve              # API on :8000
fso worker             # scheduler
```
Run `fso seed-demo --clear` before training on real data.

**Tests:** `pytest` runs the parser and unit tests. `FSO_TEST_DB=1 pytest` also runs the end-to-end test
against `DATABASE_URL`. It wipes demo rows and predictions.

## Layout

```
fso/schema.sql       tables: region, commodity, price_observation, covariate_observation, ingest_run, model_run, prediction
fso/catalog.py       commodities, regions, series IDs, growing areas: edit here to add items
fso/ingest/*.py      one module per source; pure parse() functions + fetch/upsert
fso/features.py      as-of feature building (shared by training and prediction)
fso/model.py         train / backtest / calibrate / predict / rate_price
fso/pipeline.py      ingest all -> re-predict if changed
fso/scheduler.py     APScheduler jobs
fso/api.py           FastAPI: /prices, /check, /commodities, /regions, /health
fso/demo.py          synthetic data generator
```

## Known gaps / next steps

1. **First live run.** Get keys and run `fso ingest`. Then check `fso ams-audit` and `fso diagnose` against the field lists
   at the top of `fso/ingest/ams.py`, and confirm which BLS regional series exist for each item. Missing ones
   are just skipped.
2. **Store-to-store spread.** The band is uncertainty about the *regional average*. A single store's normal
   range is wider. The AMS low/high columns (already stored) can widen the band to a store-level range.
3. **Finer geography.** BLS publishes a few metro-area average prices. AMS has 6 retail regions. Both fit the
   `region` table (`level='metro'`).
4. **More items.** Add a `Commodity` to `catalog.py` with its BLS item code and AMS names.
5. **Front end.** A phone-friendly page that calls `/check` (pick item, type price, get a verdict).
