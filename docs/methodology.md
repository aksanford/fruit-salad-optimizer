# How the Fruit Salad Optimizer decides what a fair price is

This page explains every number the app shows, where it comes from, and how we check it. The aim is that
nothing is a guess dressed up as a fact: each step is either measured from public data or checked against
data the model did not see.

## 1. What the app answers

You stand in a store and see bananas at $0.69/lb. The app answers two questions:

1. **What do bananas cost on average around here right now?** This is the *fair price*.
2. **Is $0.69 a normal price for one store, or unusually high or low?** For this we use the *normal range*.

These are different questions. Question 1 is about an average across thousands of stores, which we can know
quite precisely. Question 2 is about how much one store differs from another, and the gap between stores is
much larger than our uncertainty about the average.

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

One model is shared by all items and regions (a gradient-boosted tree model, LightGBM), so items with less
history learn from items with more.

**Rule: no stale anchors.** If the last BLS price for an item and region is more than 100 days old, we
don't predict it. BLS has stopped publishing some series. Red Delicious apples ended in 2017, sweet peppers
in 2020, Thompson grapes in 2021, and most regional strawberry series in 2020. A "fair price" anchored on a
2017 price would be fiction. Where a region's series has ended but the national one is current, `/check`
uses the national price and says so in the `region` field. The 100-day limit comes from the publication
schedule: the newest BLS month is normally 30 to 75 days old. Anything older than that means a gap, not a
delay.

**Check.** The model is trained on everything up to a year ago and then scored on the last year, which it
never saw. We compare it with the simplest alternative, "the price hasn't changed since the last BLS
month". The model is only worth using if it beats that. Both errors are stored with every training run
(`mape_p50` against `mape_naive_anchor` in `fso diagnose`).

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

**Step 2: turn σ into an 80% range.** If store prices spread out like a bell curve, 80% of stores are
within ±1.28 σ of the average (1.28 is the 90th percentile of the standard normal distribution). Store
prices are lopsided, though: sales pull prices further below the average than prices rise above it. So
the total width (2 × 1.28 σ) is split between below and above the average in the same proportion as the
typical gap from the average to the cheapest ad versus to the dearest ad.

**Step 3: choose how much history to learn from, by testing.** Spreads change over time. The app fits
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

## 5. Making sure the USDA data is read correctly

USDA's report lists every pack separately (per lb, 3 lb bag, 5 lb bag, each). Version 0.1 matched "LB"
anywhere in the pack name, so a 5 lb bag of potatoes at $3.49 went in as $3.49/lb. Now:

- **Weight-based packs are converted** to the item's unit: a 5 lb bag at $3.49 becomes $0.698/lb, and a
  1 lb package of strawberries becomes a price per 12 oz. Packs measured by volume or count ("1 pint",
  "3 count") are skipped, because their weight isn't exact.
- **Packs are never averaged together.** Bagged produce is cheaper per pound than loose, so mixing packs
  would turn a change in which packs were on sale into a fake price move. For each item, the model uses the
  pack with the most observations.
- **Varieties are matched to what BLS prices.** Apples mean Red Delicious only, oranges mean Navel only,
  grapes mean white seedless (Thompson), potatoes mean russet and round white, tomatoes mean vine-ripe
  slicers, and peppers mean green bell.
- Organic ads are kept but excluded from the model, because BLS prices conventional produce.
- USDA's report has two copies of each regional row. Only the "Report by Region" copy carries the price
  range, so that is the one we keep. The other section is used only for its national rows.

`fso ams-audit` shows exactly which USDA rows were kept and why each of the others was dropped.

## 6. What is not in here yet

- Wholesale (terminal market) prices: the plumbing exists, but no report slugs have been added yet.
- Store-level prices from a retailer API (for example Kroger's), which would give many shelf prices for Check 2
  without manual logging.
- Items whose BLS series has ended (Red Delicious apples, sweet peppers, Thompson grapes) get no
  prediction. A later version could anchor them on USDA advertised prices instead, with their own check.
