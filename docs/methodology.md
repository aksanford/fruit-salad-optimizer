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
national only. Where a region's series has ended, the app uses the national figures and says so in the `region`
field. `fso diagnose` lists every series and whether it is current.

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
don't predict it. BLS has stopped publishing some series, for example most regional strawberry series in
2020. A "fair price" anchored on a 2020 price would be fiction. Where a region's series has ended but the national one is current, `/check`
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

- Wholesale (terminal market) prices: the plumbing exists, but no report slugs have been added yet.
- Store-level prices from a retailer API (for example Kroger's), which would give many shelf prices for Check 2
  without manual logging.
- Items whose BLS series has ended (apples, grapes, pears, peaches, cherries, peppers, broccoli) are left out.
  A later version could anchor them on USDA advertised prices instead, with their own checks. That would
  roughly double the list.
- The value percentile uses the fair-price model's uncertainty as part of the store spread (it is 1% to 3%,
  small next to the store spread). It can only be checked against real shelf prices once you have logged some,
  as in section 4, step 5.
