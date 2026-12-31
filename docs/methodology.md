# How the Fruit Salad Optimizer decides what a fair price is

This page explains every number the app shows, where it comes from, and how we check it. The aim is that
nothing is a guess dressed up as a fact: each step is either measured from public data or checked against
data the model did not see.

## 1. What the app answers

You stand in a store and see bananas at $0.69/lb. The app answers:

1. **What do bananas cost on average around here right now?** This is the *fair price* (sections 2 and 3).
2. **Is this store overcharging me?** Is $0.69 a normal price for one store, or unusually high or low? For this
   we use the *normal range* and the store percentile (section 4).
3. **Are bananas pricey right now, at every store?** Today's fair price compared with what bananas usually cost
   at this time of year, after inflation (section 5).
4. **Which items are the best buys here today?** Given the prices at one store, the five best-value items: the
   "fruit salad optimizer" (section 6).

Questions 2 and 3 lead to different decisions. If the store is dear, go to another store. If the item is dear
everywhere, skip it or swap it for something else.

Question 1 is about an average across thousands of stores, which we can know quite precisely. Question 2 is
about how much one store differs from another, and the gap between stores is much larger than our uncertainty
about the average.

**Which items.** Only produce that every data source covers: a current BLS average price (the model's target)
and USDA advertised prices (its weekly signal). In December 2026 that is nine items. The fruit are bananas,
navel oranges, lemons, grapefruit and strawberries. The vegetables are white potatoes, iceberg lettuce, romaine
lettuce and field-grown tomatoes. BLS has stopped publishing Red Delicious apples (2017), Anjou pears and
cherries (2019), sweet peppers, peaches and broccoli (2020), and Thompson grapes (2021), so they are left out
even though USDA still reports their ads. Several of the nine are current nationally but not in every region.
Bananas, lemons and potatoes are current everywhere, but strawberries, iceberg, romaine and grapefruit are mostly
national only. Where a region's series has ended, the app scales the national price with USDA's regional ads
(section 2b), or, if that doesn't pass its test, uses the national figures and says so. `fso diagnose` lists every series and whether it is current.

## 2. The fair price (p50)

**Source.** The U.S. Bureau of Labor Statistics (BLS) *Average Price* series. Every month, BLS price
collectors record what each item costs in thousands of stores (sale prices included). BLS publishes one
average for the nation and one for each of four census regions (Northeast, Midwest, South, West). This is
the closest public number to "what this item normally costs at a grocery store".

**The problem.** BLS publishes each month about two weeks after it ends. So on December 15 the newest
figure is for November, and it is the November *average*. Prices may have moved since then.

**The model.** We predict how much the price has changed since the last BLS month, as a ratio
`log(price today / last BLS price)`. These inputs are what tell us about the change:

| Input | Why it matters | Source |
|---|---|---|
| USDA advertised prices this week vs. the last BLS month | Ads change weekly, so they show a move before BLS does | USDA AMS report 3324 |
| Trend in advertised prices over the last 4 weeks | Shows which way prices are moving | same |
| Time of year | Seasonal items (oranges, strawberries) have regular yearly cycles | calendar |
| Last BLS price vs. the same month last year | Whether this year is running high or low | BLS |
| Fruit and vegetable CPI, year on year | General produce inflation | BLS CPI |
| Diesel price, year on year | Most produce moves by truck | EIA |
| Rain, heat and frost at the main growing areas | Weather shocks cut supply weeks later | Open-Meteo |
| Wholesale prices now vs. the last BLS month | Stores reprice after their own costs move, so a wholesale move shows up on the shelf a few weeks later | USDA AMS terminal markets |
| Trend in wholesale prices over the last 4 weeks | Which way costs are heading | same |
| Shipping-point prices now vs. the last BLS month, and their 4-week trend | What packers and importers charge, one step before wholesale | USDA AMS shipping-point reports |

One model is shared by all items and regions (a gradient-boosted tree model, LightGBM), so items with less
history learn from items with more.

**Wholesale prices (added December 2026).** USDA reports what wholesalers in big-city produce markets charge
grocers and restaurants, every working day: Atlanta, Baltimore, Boston, Chicago, Columbia SC, Detroit, Los
Angeles, Miami, New York, Philadelphia and Asheville, plus Dallas, San Francisco and Saint Louis until they
closed. Each market quotes many versions of one item, for example bananas from Mexico in 40 lb cartons and
bananas from Costa Rica in 40 lb cartons. We keep the conventional, field-grown versions of what BLS prices
(navel oranges only, russet and round white potatoes, whole romaine rather than hearts, and so on), and average
each version's daily price into a weekly one.

Which versions are quoted changes with the season. In winter more tomatoes come from Mexico, and in summer more
from Florida and the eastern states. A plain average of all quotes would move when that mix changes, even if no
price did. So we build a *chained index* instead. For each version, we take its price change since it was last
quoted. The middle (median) change across all versions of the item that week is the market's change for the
week. Adding up the weekly changes gives the index. Only changes are ever used, never price levels, so the
package size never needs converting. The model gets two inputs from it:

- how far the index has moved between the last BLS month and the last two weeks, and
- the last four weeks against the four weeks before them.

**Check: does it help?** `fso backtest` trains the model as of four different dates, a year apart, and scores
each on the following year, which it never saw. Each version of the model is fitted three times with different
random seeds and averaged, so a lucky fit can't decide the result. A single test year is not enough, because a
produce shock hits every item at once and makes one year behave like a handful of tests.

| Test year from | Without wholesale | With wholesale | "No change since last BLS month" |
|---|---|---|---|
| Nov 2022 | 3.64% | **3.48%** | 5.01% |
| Nov 2023 | 3.94% | **3.57%** | 4.93% |
| Nov 2024 | 3.99% | **3.91%** | 5.56% |
| Nov 2025 | 5.37% | **4.66%** | 5.95% |
| **Average** | 4.24% | **3.90%** | 5.36% |

*Typical error of the fair price (mean absolute percentage error against the BLS price that was later published).*

Wholesale prices made the fair price more accurate in all four years, by 8% on average, and the band's quantile
(pinball) loss fell by 9% as well. So they are kept. The biggest gain was in the most recent and most volatile
year.

**Tried and left out: grower prices (Producer Price Index).** BLS also publishes what growers are paid for most
of these items (navel oranges, lemons, grapefruit, strawberries, potatoes, lettuce and tomatoes, but not
bananas, which are imported). It seemed a natural early signal. In the same test it made the fair price slightly
*worse* in three of the four years (4.27% on average, against 4.24% without it). The reason is timing. The PPI
for a month comes out about when the BLS retail price for that month does, so by the time we can use it, the
retail price has already caught up with it. The wholesale reports are daily, so they cover exactly the weeks the
retail data has not reached yet. The PPI is still downloaded (`fso ingest --source bls_ppi`), and `fso backtest`
re-tests it at any time, but the model does not use it.

**Shipping-point prices (added December 2026).** USDA field offices also report what packing sheds and importers
charge buyers at the point of shipment (F.O.B.): Fresno (California citrus, strawberries, lettuce), Phoenix
(Arizona and Imperial Valley lettuce, Mexican lemons and tomatoes crossing at Nogales and Texas), Orlando (Florida
citrus, strawberries, tomatoes), Miami (imports through Florida ports), Idaho Falls and Benton Harbor (potatoes).
They are turned into a chained national index per item exactly like wholesale prices, and give the model the same
two inputs. There are no usable banana quotes before September 2026, so bananas rely on wholesale prices alone.

**Tested in December 2026: every other free supply signal.** Each was fetched for ten years, added to the current
model one at a time, and scored with `fso backtest` over five test years (November 2021 to November 2026), each
model fitted five times with different seeds:

| Input added to the current model | Typical error | Better in | Kept? |
|---|---|---|---|
| (current model: retail, ads, wholesale, weather, CPI, diesel) | 3.93% | | |
| **Shipping-point prices** (USDA field offices) | **3.85%** | 3 of 5 years (1 tie) | **yes** |
| Grower prices (BLS Producer Price Index) | 3.93% | 2 of 5 | no |
| Shipment volumes (USDA movement reports, vs. a year earlier and vs. 4 weeks earlier) | 3.93% | 2 of 5 (1 tie) | no |
| Import volumes and import share (USDA movement reports) | 3.97% | 0 of 5 (1 tie) | no |
| Truck rates from growing districts (USDA truck rate report; only from April 2021) | 3.97% | 0 of 5 (1 tie) | no |
| Mexican peso per dollar (Federal Reserve, via FRED) | 3.95% | 2 of 5 (1 tie) | no |
| Drought in the growing states (U.S. Drought Monitor severity index) | 3.96% | 1 of 5 (1 tie) | no |
| Shipping-point prices and shipment volumes together | 3.85% | 3 of 5 | no (volumes add nothing) |
| All seven together | 3.92% | 2 of 5 | no |

*Typical error as above, averaged over the five test years. "Better in": test years with a lower error than the current model (a tie is within 0.01 points).*

The pattern is the one the PPI showed. Anything that moves prices (a freeze, a drought, a weak peso, fewer trucks)
shows up in grower and wholesale prices first, and those prices are already inputs. Volumes, freight, currency and
drought only tell the model *why* those prices moved. Shipping-point prices help because they are one step earlier
than wholesale, and the gain is small: about 2% of the error, mostly in years with big swings (2021, 2024, 2025).

The fetchers stay in the code (`fso ingest --source ams_movement`, `ams_truck`, `drought_monitor`, `fred`) and
`fso backtest` re-tests them once fetched, but the daily run skips them: each extra source is one more way for
the daily job to fail. USDA NASS crop progress was not tried: its weekly reports cover field crops rather than these
items, and its API needs another key.

**Can shipping-point prices warn of a retail price jump?** Yes, about two to four weeks ahead, and not further.
Over 2016-2026 (8 items, bananas excluded), a national BLS price rose 10% or more from one month to the next 45
times out of 853 (5%), mostly lettuce, strawberries and tomatoes. We compared each month's change with how much the
shipping-point index had moved over four weeks, ending some number of weeks before the middle of that month:

| Shipping-point move ending this many weeks before mid-month | 0 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| Correlation with the month's retail change | 0.50 | 0.54 | 0.30 | 0.06 | -0.07 |
| How well it ranks jump months above the rest (AUC, 0.5 = no better than chance) | 0.85 | 0.88 | 0.66 | 0.52 | 0.43 |

Two weeks before mid-month (about the 1st of the month) is the sweet spot, and slightly better than wholesale
prices at the same point (AUC 0.81). By six weeks ahead there is no signal left. The analysis used the national
index and BLS national prices; advertised (sale) prices react much less (correlation 0.16 at a one- to two-week lead).

The web page turns this into a "Price may increase soon" warning (`fso/rise_watch.py`, the `price_rise` field of
`/items`). Only lettuce, strawberries and tomatoes get it: they had 41 of the 42 jumps, while oranges, grapefruit
and potatoes had none in ten years (lemons one), so for them it would be a false alarm. The page doesn't quote
odds, because they differ by item.

**How big a rise triggers the warning (tuned December 2026).** The first version warned at a 4-week rise of 20 log
points (+22%). Most of those warnings were false alarms. `fso rise-backtest` replays the warning on the 1st of
every month, 2017-2026, for the four warned items (388 item-months, 43 of them with a 10%+ jump in the national
BLS price):

| Warn when shipping-point prices rose this much in 4 weeks | +22% | +28% | +35% | +42% | **+49%** | +65% |
|---|---|---|---|---|---|---|
| Warnings | 115 | 99 | 90 | 73 | **66** | 47 |
| Jumps warned of (of 43) | 31 | 30 | 28 | 26 | **26** | 18 |
| Store price then rose 10%+ that month | 27% | 30% | 31% | 36% | **39%** | 38% |
| Store price then rose 5%+ | 48% | 53% | 53% | 59% | **62%** | 64% |
| Store price then fell | 20% | 18% | 18% | 15% | **14%** | 13% |

*For comparison, in any month the price rose 10% or more 11% of the time, and 5% or more 22% of the time.*

The warning now needs +49% (40 log points). It fires 43% less often, and when it does, the store price goes on to
rise at least 5% about three times in five, instead of half the time. The cost is 5 of the 31 jumps it used to
catch. Above +49% it stops getting more precise and misses many more jumps. The result held in both halves of
the decade: 34% then 43% of warnings were followed by a 10%+ jump (2017-21, 2022-26), against 25% and 29% before.

Combinations were also tried, and none beat the plain higher threshold: requiring wholesale prices to rise too
(at best 35% followed by a 10% jump, catching 25), requiring the rise to still be going on in the last 2 weeks
(34%, catching 27), only warning when advertised prices had not moved yet (worse: a sale-price rise means the
shelf is already moving), comparing the rise with the usual rise for that time of year (worse: seasonal rises
reach the shelf too), and scaling the rise by each item's usual volatility (about the same as +49%). By item,
the warning is most reliable for iceberg lettuce and strawberries (about 6 in 10 warnings followed by a 10%
jump) and weakest for romaine and tomatoes (1 or 2 in 10, though tomatoes then rose 5%+ 6 times in 10), whose
national prices rarely jump 10% in a month at all (4 and 6 times in ten years).

**Rule: no stale anchors.** If the last BLS price for an item and region is more than 180 days old, we
don't predict it. BLS has stopped publishing some series, for example most regional strawberry series in
2020. A "fair price" anchored on a 2020 price would be fiction. Where a region's series has ended but the national one is current, `/check`
uses the national price and says so in the `region` field. 

**Older data (100 to 180 days).** The newest BLS month is normally 30 to 75 days old. Anything over 100 days means
a gap, not a delay: too few stores stocked the item for BLS to publish a price, as with navel oranges and
grapefruit in autumn 2026. The model never trains on such gaps, but the last price is still the best starting
point, so it is used with a wider range, and the page labels the item "older data". The extra width is measured
per item: how much further its BLS prices have drifted over that many months than over 3 months (the 80% spread
of past log changes), added to the model's band as squares. For grapefruit after 5 months that is about 8% each way, for
strawberries about 25%. A region with an old price of its own uses the national one when that is newer. Each
retrain scores these predictions on the last year as well (`older_data` in the metrics).

**Check.** The model is trained on everything up to a year ago and then scored on the last year, which it
never saw. We compare it with the simplest alternative, "the price hasn't changed since the last BLS
month". The model is only worth using if it beats that. Both errors are stored with every training run
(`mape_p50` against `mape_naive_anchor` in `fso diagnose`).

## 2b. Regions without their own BLS price

For an item whose regional BLS series has ended, the regional fair price is the national one scaled by how far
that region's USDA ads sit from the national ads (`fso/region_scale.py`):

    regional = national x exp(k x median over the last W weeks of log(regional ad / national ad))

Ads are sale prices, so their regional gap need not match the shelf-price gap. `fso train` tests every window W
(4, 8, 13, 26, 52, 104 weeks) and shrinkage k (0.1 to 1) on every month that has both a regional and a national BLS
price (current items, and every item before BLS ended its regional series): predict the regional gap from the
ads of the weeks before, and score the mean absolute error. The baseline is k = 0, the national price as is.
The best (W, k) is used only if it beats the baseline; the model run's `region_scaling` metrics show the
result. The spread of the test errors is added to the scaled rows' band and store range (in quadrature), since a
scaled price is less certain than a measured one. Scaled rows carry `scaled_from = 'US'` and `region_factor`,
and the web page says "national price +6% for this region (from regional ads)".

## User-reported prices

Shoppers can save the prices they typed on the web page, with a store name (`POST /reports`). They are shown
next to each item for two weeks as **user-reported · unconfirmed**. They are never used to calibrate anything
(the store range is checked only against your CSV imports, and Kroger only as a chain check), and are not
offered as comparison stores. A price under a fifth or over five times the fair price is refused as a likely
typo or wrong unit.

## 3. How sure we are about the fair price (p10 to p90)

The model also predicts the 10th and 90th percentiles of the price change. If these are right, the true
BLS average should land between them 80% of the time.

**Check and correction.** Models are often overconfident, so we test this on the held-out last year:

- **First half of that year:** we find the smallest widening factor (`band_scale`) that makes the band
  cover 80% of outcomes.
- **Second half:** we report how often the widened band actually covers the outcome
  (`coverage_p10_p90_calibrated_unseen`). These months played no part in choosing the factor, so this is an
  honest measure. (Version 0.1 chose and scored the factor on the same months, so it reported 80% by
  construction.)

This band is narrow, often ±1% to ±3%. That is correct for what it measures, which is the *average*. But
it is the wrong yardstick for one store's price, and that is why version 0.1 called bananas at $0.69
"overpriced" when the fair price was $0.65.

## 3b. Accuracy over time

The checks above run once, when the model is trained. To see whether the fair price stays right as months go by,
the app keeps score (`fso/accuracy.py`, `fso accuracy`, the `/accuracy` endpoint, and "How accurate is this?" on
the web page).

**Live scores.** Every daily prediction is stored. When BLS publishes a month, that month's daily fair prices
(and bands) for each item and region are averaged, because the BLS figure is a monthly average too, and compared
with it. Only predictions made before that month's BLS price was known count. Regions shown with a scaled national
price have no BLS price of their own, so they aren't scored. Three numbers per month:

- **Off by:** mean `|fair price - BLS| / BLS`.
- **Last month's price off by:** the same for last month's BLS price, the forecast you'd make with no model.
  If the model can't beat it, it isn't adding anything.
- **In range:** how often the BLS price landed inside p10-p90. It should be about 80%.

**Replayed scores.** Live scores take a while to build up: the first is for the first full month the app ran,
and it arrives about two weeks after that month ends. So after each retrain the last 12 months are also
*replayed*: for each month, a model trained only on data from before it predicts it from the inputs it would
have had in mid-month, and its band width is calibrated on the 6 months before the replay. They show how the
model would have done, not what the app showed, and are labelled that way. Live predictions early in a month
are sometimes anchored two months back (before the last BLS release), so live scores can run a little worse than
replayed ones.

**Drift.** Each newly scored live month is checked. A warning goes up when:

- the error is more than 1.5 times what the model's own holdout test expects (`mape_p50`), or
- the model did worse than last month's BLS price, or
- over the last 3 months, the BLS price landed inside the band less than 60% of the time, or
- an item and region did worse than last month's BLS price 3 months running.

The warning shows on the web page and fails that day's `fso daily --strict` run, so GitHub emails you. A drift
warning usually means it's time to retrain or to look at a source that changed (`fso diagnose`).

## 4. The normal range for one store

**Source.** USDA's weekly National Retail Report (AMS report 3324). USDA reads the ads and digital
promotions of over 270 grocery chains. For each item, pack and region (Northeast, Southeast, Midwest,
South Central, Southwest, Northwest), it reports:

- the **price range**, from the lowest to the highest advertised price,
- the **weighted average** price, and
- **how many stores** carried the ad.

**Why we can't just use the lowest-to-highest range.** The more stores advertise, the further apart the
cheapest and dearest are, just by chance. It's like asking for the shortest and tallest person in a room:
in a room of 300 they are further apart than in a room of 10, even though people are no more varied.
The real data shows exactly this. For bananas, weeks with few advertising stores have a median
lowest-to-highest gap of about 2%, while weeks with many stores have a gap of about 57%. So the raw range
would make the normal range depend on how busy ad week was.

**Step 1: measure the spread for one store, allowing for the number of stores.** Statistics has a standard
result for this. If one store's price varies with spread σ (a standard deviation, on a log scale so it
means a percentage), then the expected gap between the cheapest and dearest of *m* independent prices is
σ × d2(*m*). Here d2 is a textbook constant: about 1.13 for 2 prices, 2.33 for 5 and 3.08 for 10 (it is
also used in factory quality control). Stores of one chain usually share one ad, so 300 stores are not 300
independent prices. We write *m* = stores ÷ *c*, where *c* is "stores per independent price". For each
item, the app tries values of *c* from 1 to 100 and keeps the *c* and σ that best explain the gaps seen
in every region and week, both quiet weeks and busy ones. "Best" means the smallest total error, measured
as absolute differences so a few odd weeks don't dominate. Nothing is set by hand: σ and *c* both come out
of the data.

*Example from the first real run (USDA data through December 2022, 1-year window). `fso diagnose` shows the current values:*

| Item | σ (one store) | Stores per independent price |
|---|---|---|
| Bananas | 14.7% | 38 |
| Potatoes, white | 17.6% | 38 |
| Field tomatoes | 12.9% | 22 |
| Lemons | 20.5% | 10 |
| Strawberries | 19.6% | 22 |

**Step 1b: let thin items borrow from the others.** A week where only one chain advertised an item has a
lowest price equal to its highest. That says nothing about how far stores spread; it only says one ad ran. For
romaine lettuce that is 4 weeks in 5, and in December 2026 its own fit came out at σ = 0, which made romaine's
normal range just the fair-price uncertainty ($3.14–$3.96): a store 6% above average was called "above average"
and one 11% above "overpriced". Every item is therefore pulled toward the spread of all items together, more
strongly the less it has to go on:

```
σ = (k × σ_item + K × σ_all) / (k + K)        k = the item's weeks with two or more different prices
```

The same is done for the below/above split. K, how much the all-items spread counts, is chosen by the same
holdout test as the window (step 3), from 100, 200, 400 or 1,000. "No pooling" (K = 0) is not on the list, because
the holdout can't tell the choices apart: it scores the items with plenty of data, where K hardly matters. On
December 19, 2026 it preferred K = 400 (error 0.2711 vs 0.2754 for K = 0). On December 27 it preferred K = 0
(0.2746 vs 0.2765 for K = 100), and romaine's range shrank back to $3.16–$3.82. With K = 100 that same run gives
romaine σ = 16.5% and about $2.78–$4.40. So pooling protects thin items from a σ near zero rather than reshaping the
others. With K = 400 (December 19):

| Item | Weeks with 2+ prices | σ own | σ used |
|---|---|---|---|
| Romaine | 24 of 99 | 0.0% | 18.6% |
| Grapefruit | 58 of 137 | 15.0% | 19.2% |
| Field tomatoes | 97 of 227 | 13.4% | 18.5% |
| Bananas | 110 of 222 | 11.7% | 18.0% |
| Potatoes, white | 291 of 385 | 19.8% | 19.8% |
| Lemons | 202 of 286 | 20.6% | 20.1% |

As a check, Kroger's shelf prices (662 prices, 46 stores; one chain, so they check but never set the range)
fall inside the range 87% of the time with pooling, against 80.5% without. Kroger's loose bananas were below the
range 38% of the time before and 13% after. For comparison, a large study of US grocery scanner data found that
the same product's price differs across stores in one market and quarter with a standard deviation of about 19%
of its mean (Kaplan and Menzio, "The Morphology of Price Dispersion", International Economic Review, 2015).

**Step 2: turn σ into an 80% range.** If store prices spread out like a bell curve, 80% of stores are
within ±1.28 σ of the average (1.28 is the 90th percentile of the standard normal distribution). Store
prices are lopsided, though: sales pull prices further below the average than prices rise above it. So
the total width (2 × 1.28 σ) is split between below and above the average in the same proportion as the
typical gap from the average to the cheapest ad versus to the dearest ad.

**Step 3: choose how much history (and pooling) to learn from, by testing.** Spreads change over time. The app fits
σ and *c* using 1, 2 or 3 years of history, or all of it, ending a year before the newest data. It then
measures how well each version predicts the gaps actually seen in that last year, and uses the window
that predicted best. In the first real run, the 1-year window predicted best: its typical predicted gap was within
8% of what happened. Using all history was off by 14%, because spreads have narrowed over time.

**Step 4: combine with the fair-price uncertainty.** The range has to allow for both "we don't know the
average exactly" and "stores differ from the average". These are two independent sources of variation, so
their sizes add as squares (the same rule as for adding independent errors):

```
store_low  = fair price * exp( - sqrt(below^2 + log(p50/p10)^2) )
store_high = fair price * exp( + sqrt(above^2 + log(p90/p50)^2) )
```

**Rows without a store range.** A prediction always carries a store range; the narrow p10–p90 band is never
shown as the normal range. If a regional row has none (for example a row from before the store range existed),
it borrows the national row's range as a ratio to the fair price, since stores spread about the same in every
region. With no national range either, the all-items spread is combined with the row's own band as in step 4.
`/items` and the best-buys answers then carry `store_range_from` ("US" or "all items").

*Result in the first real run (December 2026):* the fair price for bananas (US) is $0.65/lb, with a normal range of $0.55 to $0.80. So
$0.69 is now "typical" rather than "overpriced". In the Northeast the fair price is $0.68 and the range is
$0.58 to $0.85.

Note what this range means: about 80% of stores charge something in it. It describes what is *common*,
not what is *fair*. A store at $0.80 is normal for a pricey store, but it is still 23% above the average
and a worse deal than most. That is why the verdict below is graded.

**Verdict: where your price sits among stores.** The app turns your price into a percentile: the share of
stores in your region that would charge less. The fair price is the 50th percentile, and the ends of the
normal range are the 10th and 90th. In between, log prices are treated as a bell curve. Its spread below
the fair price is set by `store_low` and its spread above by `store_high`, so the lopsidedness measured in
step 2 carries through. The tiers use only those standard landmarks:

| Your price is... | Percentile among stores | Verdict |
|---|---|---|
| below the normal range | under 10th | **great deal** |
| in the cheapest quarter of stores | 10th to 25th | **good price** |
| in the middle half of stores (between the quartiles) | 25th to 75th | **typical** |
| in the dearest quarter, but inside the normal range | 75th to 90th | **above average** |
| above the normal range | over 90th | **overpriced** |

The 25th and 75th percentiles (the quartiles) are the usual statistical definition of "the middle half",
so "typical" means what half of all stores charge. No percentage is picked by hand: every boundary comes
from the fair price and the measured store spread. `/check` returns your percentile
(`store_percentile`) and the dollar boundaries of every tier (`tiers`).

*Bananas, US, first real run:* great deal under $0.55, good price $0.55–$0.60, typical $0.60–$0.73,
above average $0.73–$0.80, overpriced over $0.80. So $0.69 is at the 64th percentile ("typical"), and
$0.76 is "above average".

**Step 5: check against real shelf prices.** This is the check that matters most. The USDA figures are
*advertised* prices, which are mostly sale prices, and sale prices spread out differently from regular
shelf prices. So the store spread is a measured starting point, not the final answer. Once you've recorded
30 or more real shelf prices (`fso import-csv`, with columns date, commodity, region, price and store), each
training run:

1. pairs each shelf price with the model's prediction for that day and region, made only from data before
   that day;
2. reports how many of those shelf prices fell inside the range (`coverage_before`);
3. finds a single factor *k* that stretches or shrinks the store spread until 80% of shelf prices fall
   inside it, and uses that *k* from then on (`scale`, `coverage_after`).

Until there are 30 shelf prices, `fso diagnose` shows `"verified": false`. 30 is the point at which an 80%
coverage estimate is accurate to about ±7 percentage points, which is good enough to tell a range that is
far too narrow from one that is about right. With 100 prices it is about ±4 points.

**Kroger shelf prices (added December 2026).** Kroger's free developer API gives the current shelf price of every
product in each of its stores. Every day the app looks up the two stores nearest each of 24 ZIP codes in the
South, Midwest and West (Kroger, Smith's, Ralphs, King Soopers, Dillons, Mariano's, Fred Meyer, Fry's, QFC
and others; Kroger has almost no stores in the Northeast). For each item it keeps one price, in the BLS unit: the
item sold loose by the pound if the store has it, otherwise the package with its weight on the label that is
closest to the common size (a 1 lb clamshell of strawberries, a 4 lb bag of navel oranges). The sale price is used
when one is running, since that's what you pay. Lettuce is sold by the head with no weight, so it can't be
converted and isn't collected.

**Why Kroger prices check the range but don't rescale it.** The range answers "what do most stores, of every
chain, charge?". Kroger is one chain, and a chain prices most of its stores alike: its 4 lb bag of navel oranges
was $5.00 in 38 of the 44 stores that had it. Rescaling the range to fit one chain's prices would measure
where Kroger sits, not how far stores in general spread. So Kroger prices are reported as a check
(`kroger_check` in `fso diagnose`). Only shelf prices from many different stores (`fso import-csv`) can rescale
the range.

*First check, 16 December 2026: 218 prices from 44 stores, one day.*

| Item (pack) | Prices | Inside the range | Below | Above | Kroger's median percentile |
|---|---|---|---|---|---|
| Bananas (loose) | 44 | 61% | 39% | 0% | 23rd |
| Navel oranges (4 lb bag) | 28 | 100% | 0% | 0% | 23rd |
| Lemons (2 lb bag) | 44 | 89% | 0% | 11% | 46th |
| Grapefruit (5 lb bag) | 15 | 73% | 27% | 0% | 18th |
| Strawberries (1 lb) | 15 | 87% | 13% | 0% | 56th |
| Potatoes, white (loose) | 44 | 91% | 5% | 5% | 59th |
| Tomatoes, field (loose) | 24 | 100% | 0% | 0% | 72nd |
| **All** | **218** | **85%** | **12%** | **3%** | **37th** |

What this shows:

- **The range is about the right width.** 85% of Kroger prices fall inside it, against 80% if Kroger were a
  typical store. Only 3% are above it, so the range does not call ordinary prices "overpriced".
- **Bags are cheaper per pound than the average.** Kroger's oranges, lemons and grapefruit came in bags, and bags
  cost less per pound than loose fruit. That is why they sit low in the range (18th to 23rd percentile). The BLS
  average mixes loose and bagged, so this is expected and is not a sign the range is wrong.
- **Bananas are the one to watch.** Kroger sells loose bananas for $0.49 to $0.75/lb. With a fair price of
  $0.61, 39% of its banana prices fall below the range. Either Kroger prices bananas unusually low (it often uses
  them to draw shoppers in), or the range is too narrow below the fair price for bananas. The banana range comes
  from USDA ads, where its spread was the narrowest of all items (11% for one store). A month of daily checks
  will tell the two apart: if Kroger stays this far below every day, it is the chain, and a check against prices
  from other chains (`fso import-csv`) is the next step.
- **One day is one data point per store.** Prices within a chain and a day move together, so these 218 prices
  are worth far fewer independent checks. The check reruns at every training as the daily history grows.

## 5. Is the item pricey right now? (vs. usual)

The store percentile says whether *this store* is dear. It can't say whether strawberries are dear
*everywhere* this month. And strawberries always cost more in winter than in spring, so comparing December with
the yearly average would call every December "expensive". The fair question is: **is this December dearer
than a usual December?**

**Step 1: take out general inflation.** Groceries cost more each year, so a 2019 price can't be compared with
today's as it stands. Each past BLS price is divided by the BLS food-at-home price index (CPI) for its month and
region. That gives a "real" price, in today's money. Without this step almost every item would look pricier
than usual, simply because of inflation.

**Step 2: the usual price.** For the target's calendar month, the usual price is the median real price over the
last *K* years that have a price for that month, converted back to today's money with the latest CPI. BLS
sometimes skips a month when too few stores stock an item, so "the last *K* years" means the last *K* with data.
We use the median so that one freak year (a freeze, a strike) does not move what counts as usual.

**Step 3: choose *K* by testing.** A short window follows real changes in an item's price level, and a long one
averages out noise. Which matters more is decided by the data, as for the store spread. For every BLS price in
the last year, we compute the usual price from the *K* years before it, for *K* = 3, 5 or 7 years or all
history, and measure how far off each was. All candidates are scored on the same prices, and the smallest
average error wins.

*First real run (your data to November 2026, 280 prices in the test year):*

| Window | Typical miss (mean absolute error, log ≈ %) |
|---|---|
| **3 years** | **9.6%** (chosen) |
| 5 years | 11.0% |
| 7 years | 12.5% |
| All (up to 10 years) | 13.0% |

Shorter windows predicted better, so real produce prices have shifted over the decade by more than general
inflation explains. "Usual" therefore means "usual for the last three years".

**Step 4: how far a normal year strays from usual.** We replay history. For every past BLS price, we note how far
it landed from the usual price computed from the *K* years before it. That is the surprise a shopper would have
seen that month. The spread is set so that 80% of those surprises fall within ±1.28 spreads. Those are the
10th and 90th percentiles, the same landmarks as the store range. Measuring the 80% band directly, instead of
using a standard deviation, matters here: produce has occasional big shocks, and a bell-curve formula
understates them. The spread is measured per item and region when there are 12 or more surprises, otherwise per
item, otherwise across all items.

*First real run, national:*

| Item | Fair price now | Usual for December | Spread | Verdict |
|---|---|---|---|---|
| Bananas | $0.65 | $0.67 | 6.9% | usual (−2%) |
| Navel oranges | $1.61 | $1.64 | 5.7% | usual (−2%) |
| Lemons | $2.17 | $2.21 | 13.4% | usual (−2%) |
| Strawberries (12 oz) | $3.58 | $3.70 | 9.0% | usual (−3%) |
| White potatoes | $0.94 | $1.00 | 5.9% | cheaper than usual (−5%) |
| Iceberg lettuce | $1.97 | $1.75 | 17.4% | pricier than usual (+13%) |
| Field tomatoes | $2.38 | $2.13 | 10.9% | pricier than usual (+12%) |

**Step 5: percentile and verdict.** `usual_percentile` is the share of years in which this time of year was
cheaper than today's fair price. It treats log prices as a bell curve with the spread from step 4. The tiers
use the same landmarks as the store verdict:

| Today's fair price is... | Percentile among years | Verdict |
|---|---|---|
| below the usual 80% band | under 10th | **unusually cheap** |
| in the cheapest quarter of years | 10th to 25th | **cheaper than usual** |
| in the middle half of years | 25th to 75th | **usual** |
| in the dearest quarter, inside the band | 75th to 90th | **pricier than usual** |
| above the usual 80% band | over 90th | **unusually pricey** |

**Check.** The spreads are measured only on years before the test year, and then we count how many test-year
prices land inside the 10th-to-90th band. This should be about 80%. With all nine items, the last year came out
at **64%** (`coverage_10_90_unseen` in `fso diagnose`). The same check on earlier years, run on the seven older
items, gave 59% (2022–23), 73% and 88%. So the band is too narrow in jumpy years and about right or too wide in
calm ones. The reason is that a whole year tends to move together: when produce inflation hits, it hits every
item at once, so a single year is effectively a handful of independent tests, not hundreds. We also tried
widening the band by a factor learned from earlier test years. That gave 78% to 95% coverage, which was no closer
to 80% on average, so it was left out. Read percentiles near the 10th and 90th as approximate. The check is
rerun at every training.

**Regions.** Where a region's BLS series has too little history for its own usual price, the app uses the
national ratio of fair price to usual price (`usual_from: "US"`). A ratio carries over between regions even when
price levels differ.

**The price history chart.** Each item's chart shows the last 24 months of BLS average prices. The shaded range is
the usual price for each month from steps 1 and 2, using only the years before it, plus and minus the 80% band from
step 4. A price above the shading is one the app would call "unusually pricey". The width of the band is measured
once, on all the history to date, so it is the same percentage in every month. Regions without a current BLS price
of their own show the national history (`GET /history`, `fso/history.py`).

## 6. Best buys: the fruit salad optimizer

Give the app the shelf prices of the items you're considering at one store (`fso best-buys` or
`POST /best-buys`). It returns them best value first, and the top five are your fruit salad.

**One number for both questions.** Each item gets a `value_percentile`. It is where your shelf price sits among
what you'd pay at a random store, in a typical year, at this time of year. In log terms that price is

```
usual price  +  this year's deviation from usual  +  this store's deviation from the average
```

The two deviations are independent: one is about the market, the other about the store. So their spreads add
as squares, the same rule as in section 4, step 4. Below the usual price the store's downward spread is used,
and above it the upward one, so the lopsidedness of store prices carries through:

```
spread_below = sqrt(store_down^2 + year_spread^2)
spread_above = sqrt(store_up^2   + year_spread^2)
value_percentile = Φ( log(shelf / usual) / spread_below or spread_above )
```

**Why a percentile and not "% off".** Items differ a lot in how much their prices move. Bananas barely move,
while lemons and lettuce swing widely. A 10% discount on bananas is rare and a real find. A 10% discount on
iceberg lettuce happens all the time. Ranking by percentile makes those comparable. The app also reports the
plain `vs_usual_price_pct`, because that is what you save.

**Verdicts and the ranking.** The same landmarks again: under the 10th percentile is **excellent value**, 10th
to 25th **good value**, 25th to 75th **fair**, 75th to 90th **poor value**, and over the 90th **skip it**.
Items are ranked by `value_percentile`. An item dearer than three quarters of stores-and-years (over the 75th) is
never listed as a best buy, even if that leaves fewer than five. It goes under "others", with advice instead:

| Store percentile | Vs. usual percentile | Advice |
|---|---|---|
| over 75th | 75th or under | this store charges more than most: it's likely cheaper elsewhere |
| 75th or under | over 75th | pricey everywhere right now: another store won't help much, consider skipping or swapping it |
| over 75th | over 75th | pricey everywhere and dearer here: skip it or swap it |

With no shelf prices (`GET /best-buys`), the app ranks items by how cheap they are compared with their usual
price this time of year. That is a shopping list of what's in season and cheap right now.

**Units.** Prices must be in each item's BLS unit (`/commodities`): per lb for most items, per 12 oz for
strawberries. Stores sell grapefruit and romaine by the each, so for those you have to weigh one or use the
per-lb shelf tag.

**Example, first real run, national, fruit only:**

| Item | Shelf price | Store | Vs. usual | Value |
|---|---|---|---|---|
| Strawberries | $2.99 / 12 oz | good price (21st) | −19% | good value |
| Bananas | $0.59 / lb | good price (22nd) | −12% | good value |
| Navel oranges | $1.49 / lb | typical (39th) | −9% | fair |
| Lemons | $2.49 / lb | above average (81st) | +13% | fair. Advice: likely cheaper elsewhere |

## 7. Making sure the USDA data is read correctly

USDA's report lists every pack separately (per lb, 3 lb bag, 5 lb bag, each). Version 0.1 matched "LB"
anywhere in the pack name, so a 5 lb bag of potatoes at $3.49 went in as $3.49/lb. Now:

- **Weight-based packs are converted** to the item's unit: a 5 lb bag at $3.49 becomes $0.698/lb, and a
  1 lb package of strawberries becomes a price per 12 oz. Packs measured by volume or count ("1 pint",
  "3 count") are skipped, because their weight isn't exact.
- **Packs are never averaged together.** Bagged produce is cheaper per pound than loose, so mixing packs
  would turn a change in which packs were on sale into a fake price move. For each item, the model uses the
  pack with the most observations.
- **Varieties are matched to what BLS prices.** Oranges mean navel only, potatoes mean russet and round
  white, tomatoes mean vine-ripe slicers, and romaine means whole heads (romaine hearts are a different,
  dearer product). Grapefruit of any color counts, as it does for BLS.
- Organic ads are kept but excluded from the model, because BLS prices conventional produce.
- USDA's report has two copies of each regional row. Only the "Report by Region" copy carries the price
  range, so that is the one we keep. The other section is used only for its national rows.

`fso ams-audit` shows exactly which USDA rows were kept and why each of the others was dropped.

## 8. What is not in here yet

- Shipment volumes (USDA movement reports), see section 2.
- Shelf prices from chains other than Kroger, which are what can actually rescale the store range (section 4,
  step 5).
- Items whose BLS series has ended (apples, grapes, pears, peaches, cherries, peppers, broccoli) are left out.
  A later version could anchor them on USDA advertised prices instead, with their own checks. That would
  roughly double the list.
- The value percentile uses the fair-price model's uncertainty as part of the store spread (it is 1% to 3%,
  small next to the store spread). It can only be checked against real shelf prices once you have logged some,
  as in section 4, step 5.
