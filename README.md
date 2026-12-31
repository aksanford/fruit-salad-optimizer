# Fruit Salad Optimizer

Daily fair-market price predictions for produce, nationally and for each US census region, so a shopper can
tell whether a store is overcharging, whether an item is pricey everywhere right now, and which items at a store
are the best buys today.

```
$ fso best-buys bananas=0.59 oranges_navel=1.49 lemons=2.49 strawberries=2.99 --category fruit
== Best buys
  Strawberries           $2.99/12oz  good value       store: good price (21st pct), item: usual, -19% vs usual
  Bananas                $0.59/lb    good value       store: good price (22nd pct), item: usual, -12% vs usual
  Oranges, navel         $1.49/lb    fair             store: typical (39th pct), item: usual, -9% vs usual
  Lemons                 $2.49/lb    fair             store: above average (81st pct), item: usual, +13% vs usual
                         -> this store charges more than most: it's likely cheaper elsewhere
```

```
$ fso show
Lettuce, iceberg       $ 1.97/lb    normal $1.52-$2.68  +12.7% vs usual (pricier than usual)     (BLS month 2026-10-15)
Potatoes, white        $ 0.94/lb    normal $0.72-$1.14   -5.3% vs usual (cheaper than usual)     (BLS month 2026-11-15)
...
```
(From a run on real BLS data to November 2026. Strawberries are priced per 12 oz, as BLS does.)

## How it works

```
 BLS avg retail prices (monthly) ─┐
 BLS CPI fruit & veg (monthly) ───┤
 USDA AMS advertised retail (wkly)┤    ┌────────────┐   ┌──────────────┐   ┌─────────────┐
 USDA AMS wholesale (daily/wkly) ─┤
 USDA AMS shipping point (daily) ─┼──▶ │  Postgres  │──▶│ features.py  │──▶│ LightGBM    │──▶ prediction table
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
- **Vs. usual.** Today's fair price against the item's usual price for this time of year, in today's money
  (food-at-home CPI). The usual price is the median of recent years, with the window chosen by a holdout test.
  The verdict runs from "unusually cheap" to "unusually pricey".
- **Best buys.** Shelf prices at one store, ranked by one percentile that combines both questions (store spread
  and year-to-year spread add in quadrature). The top 5 are the fruit salad. Items that are dear get advice
  instead: try another store, or skip it.
- **Items.** Only produce that every source covers: bananas, navel oranges, lemons, grapefruit, strawberries,
  white potatoes, iceberg and romaine lettuce, field tomatoes. BLS stopped the rest (apples, grapes, peppers...).
- **No stale anchors.** When BLS skips an item for a while, its last price is used for up to 180 days. After 100
  days the range gets wider and the page says "older data". Past 180 days the item gets no prediction
  (BLS has discontinued some series). `fso diagnose` lists every series and whether it is current.
- **Fallback.** With fewer than 300 training rows the model falls back to "last price ± historical spread".
- **Schedule.** The worker ingests every source twice a day: the morning run only collects data, and the evening
  run, when most of the day's USDA reports are in, also writes fresh predictions. It retrains every Sunday. A failing source is logged
  and does not block the others.

## Running it unattended

`.github/workflows/daily.yml` runs the daily job on GitHub Actions against a hosted Postgres (Neon or Supabase),
so it doesn't depend on your laptop being on. It skips itself until set up: see [docs/deploy.md](docs/deploy.md).

`render.yaml` hosts the web page on Render's free plan, behind a password, so it works on your phone away from
home. Setup steps are in the same file, under "Hosting the web page".

## Data sources

| Source | What | Frequency | Key | Status in code |
|---|---|---|---|---|
| [BLS Average Price](https://www.bls.gov/cpi/additional-resources/average-price-publication-list.htm) via API v2 | Retail $/lb for ~10 items, US + 4 census regions | Monthly | Free | Implemented; parser tested against the documented response format |
| BLS CPI (`CUUR####SAF113`, `SAF11`) | Fruit & veg CPI and food-at-home CPI by region | Monthly | Same | Implemented |
| [USDA AMS MyMarketNews](https://mymarketnews.ams.usda.gov/mars-api), report 3324 [National Retail Report](https://mymarketnews.ams.usda.gov/viewReport/3324) | Advertised supermarket prices by AMS region, 270+ retailers | Weekly (Fri) | Free | Implemented. Varieties and pack sizes parsed; `fso ams-audit` shows kept and dropped rows |
| USDA AMS terminal-market reports | Wholesale prices in 11 city markets (14 with closed ones) | Daily | Same | Implemented (`ams_terminal`). Stored weekly; the model uses a chained wholesale index |
| BLS Producer Price Index | What growers are paid, per item | Monthly | Same as BLS | Ingested (`bls_ppi`); tested and not used by the model (it didn't help) |
| USDA AMS shipping-point reports (6 field offices) | What packers and importers charge, F.O.B. | Daily | Same as AMS | Implemented (`ams_shipping_point`); used by the model as a chained index |
| USDA AMS movement reports | Weekly domestic shipments and imports, million lb | Daily | Same as AMS | `fso ingest --source ams_movement`; tested, not used (methodology section 2) |
| USDA AMS truck rate report | $ per load from growing districts to cities | Weekly | Same as AMS | `--source ams_truck`; tested, not used |
| [U.S. Drought Monitor](https://droughtmonitor.unl.edu/) | Drought severity index in the growing states | Weekly | None | `--source drought_monitor`; tested, not used |
| FRED `DEXMXUS` | Mexican pesos per dollar | Daily | None | `--source fred`; tested, not used |
| [Kroger developer API](https://developer.kroger.com/) | Shelf prices at ~46 Kroger-family stores | Daily | Free (client id and secret) | Implemented (`kroger`). Checks the store range; see methodology section 4 |
| [Open-Meteo archive](https://open-meteo.com/) | Temp/precip at 11 growing areas (Salinas, Yuma, Immokalee, Culiacán, Guayaquil…) | Daily | None | Implemented |
| EIA | Retail diesel, US + PADD regions | Weekly | Free | Implemented |
| Your own CSV | Shelf prices you or users record | Any | n/a | `fso import-csv` |

USDA NASS (crop yields) and ERS (annual fruit and vegetable prices) are good next additions as slow-moving
features. Grocery-store scraping is deliberately left out, because most retailers' terms forbid it. Kroger's
official API is used instead.

`fso backtest` scores the model with and without each optional group of inputs over four test years. An input is
used only if it helps (`features.KEPT_GROUPS`).

## Run it

**With Docker Desktop (Windows/Mac/Linux):**
```
copy .env.example .env      # then paste in your API keys
docker compose up -d --build
```
Compose starts Postgres; the worker creates tables, does the first backfill, trains, predicts and then stays on schedule.
Open **http://localhost:8000** for the web page, or http://localhost:8000/docs for the API.

### The web page

Use it at any store: type the shelf prices you see. Optionally pick a comparison store (the nearest Kroger, any
Kroger store the daily job priced in the last two weeks, or a store from your own `fso import-csv` files). Its
prices show in their own column as a reference point, with their verdicts; they don't replace yours. If you are
at that store, *I'm shopping here* copies its prices into yours. The page shows, for every item:

- the fair price and the normal range of store prices,
- whether the item is pricey right now compared with its usual price for the time of year,
- the store verdict for your shelf price (great deal ... overpriced) and the combined value verdict, with advice
  when an item is dear,

and at the top, which day the fair prices are for (yesterday's until the evening run has predicted; amber when an
evening update was missed), and the five best-value buys at that store. With no prices
entered, the top 5 are the items that are cheapest right now compared with their usual price.

The page needs predictions in the database. To try it on synthetic data first (PowerShell):
```
docker compose up -d db
docker compose run --rm api fso init-db
docker compose run --rm api fso seed-demo
docker compose run --rm api fso train
docker compose run --rm api fso predict
docker compose up -d api          # then open http://localhost:8000
```
**On your phone.** The page is built for phones: each item is a card, the top 5 scroll sideways, and the price
boxes bring up the number keypad (Enter jumps to the next item). While the api container runs on your computer,
a phone on the same Wi-Fi can open it:

1. In PowerShell, run `ipconfig` and note the IPv4 Address of your Wi-Fi adapter, e.g. 192.168.1.23.
2. On the phone, open http://192.168.1.23:8000 (your address). If it doesn't load, allow Docker Desktop through
   Windows Defender Firewall on private networks.
3. To keep it one tap away: Share > Add to Home Screen (iPhone) or menu > Add to Home screen (Android).

Away from home Wi-Fi, the phone can't reach your computer; that needs the API hosted somewhere, which is a later step.

**Your region and nearest store, found for you.** Type your ZIP code and tap *Find stores*, or tap *Use my
location*. The page sets your region (from the ZIP code, or from the nearest store's state) and lists the
nearest Kroger-family stores (Kroger, Ralphs, Fry's, King Soopers, Harris Teeter...) within 50 miles. It picks
the nearest one as the comparison store and shows today's shelf prices there, including that store's weekly-ad
sale prices. A store the
daily job doesn't sample is priced on the spot through Kroger's API (about 7 calls, once a day per store; the
prices are saved and feed the shelf-price check too). This needs your Kroger keys in `.env`, which the api
container already reads. The page remembers your choice and does it again on your next visit.

**Prices other shoppers saw.** After typing prices you can save them with the store's name. Others in your
region see them next to each item for two weeks, marked *user-reported · unconfirmed*; they never feed the model.

*Use my location* only works on an HTTPS page or on the computer itself (http://localhost:8000): browsers
don't share location with a plain `http://192.168...` address, so on the phone over Wi-Fi the button is greyed
out and the ZIP code does the same job. Once the API is hosted with HTTPS, the button works on the phone too.

After a rebuild (`docker compose up -d --build api`) the page picks up code changes. Run
`docker compose run --rm api fso seed-demo --clear` before going back to real data.

**Without Docker** (Python 3.11+ and a local Postgres 16):
```
pip install -e .[dev]
set DATABASE_URL=postgresql+psycopg://fso:fso@localhost:5432/fso
fso init-db
fso seed-demo          # optional: synthetic data to try everything without keys
fso train && fso predict && fso show
fso best-buys bananas=0.59 strawberries=3.99 --region MW   # rank shelf prices at a store
fso best-buys --category fruit                             # no prices: what's cheap vs usual right now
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
fso/store_range.py   how far one store's price sits from the average (USDA ad ranges)
fso/seasonal.py      usual price for the time of year, and how far a normal year strays from it
fso/history.py       24 months of prices with the usual range, for the web page charts
fso/best_buys.py     combine store and vs-usual percentiles, rank, advise
fso/pipeline.py      ingest all -> re-predict if changed
fso/scheduler.py     APScheduler jobs
fso/api.py           FastAPI: / (web page), /items, /history, /prices, /check, /best-buys, /stores, /nearby, /reports, /commodities, /regions, /health
fso/nearby.py        region and nearest Kroger-family stores from a ZIP code or location; live store prices
fso/region_scale.py  regional fair price from the national one with USDA regional ads, where BLS has no regional price
fso/reports.py       prices shoppers report on the web page (unconfirmed)
fso/stores.py        stores with recent shelf prices (Kroger, CSV imports), for the web page's store picker
fso/web/             the web page (index.html, one file, no build step) and its home-screen manifest and icon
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
4. **More items.** Add a `Commodity` to `catalog.py` with its BLS item code and AMS names. Then run
   `fso ingest --source ams --full` once. If it stops partway, resume with `--since` and the last date it logged.
   BLS and weather backfill new series by themselves; AMS can't, because one report holds every item.
5. **Front end.** A phone-friendly page that calls `/check` (pick item, type price, get a verdict).
