---
title: Freight Rate Prediction - Approach Report
geometry: margin=2cm
---

# Summary

The model has two parts, both fitted on `log(posted_rate)`:

- **Market part (linear):** log `market_index`, a time trend, and a quarter-end ramp.
- **Load part (gradient-boosted trees):** distance, equipment, weight, and pickup/delivery coordinates.

On the September-October holdout (train January-August only) it scores **MAE \$43.28 on normal-rate loads** and **\$99.27 on all loads**. The gap is the 1.4% of loads with corrupted rates (about 0.3x or 3.6x). Those cannot be predicted: they occur at the same rate for every equipment, distance, month and missing-value pattern. Their counts are symmetric (low vs high), so predicting the normal rate is still the MAE-optimal choice for them.

All numbers in this report come from the pinned `requirements.txt` (Python 3.13, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.5.5). Other library builds can shift predictions by a few dollars.

# Data findings and cleaning

| Issue | Rows | Action |
|---|---|---|
| `posted_rate` about 0.3x or 3.6x the normal rate per mile for similar loads (clear gap, nothing between 0.6x and 1.5x) | 677 (1.4%) | Dropped from training only; holdout keeps them |
| Negative `weight` (same magnitude as normal weights) | 292 | Sign error: take absolute value |
| Missing `weight` | 300 | Left missing; trees handle it natively |
| Missing `market_index`; the December inputs have none | 374 | Filled with that day's mean `market_index` |
| `quote_signal` tracks the rate closely in Jan/Feb/Mar/Jun/Sep, is inverted in Apr/May/Jul/Oct, and is pure noise in Aug, Nov and Dec | all | Not used: it carries no information in the months we must predict |
| 8 cities in validation never appear in training | 12% of validation rows | Use coordinates instead of city names |

After removing what the load explains, the daily rate level has three parts:

1. **Market index.** Rate moves with `market_index`, with an elasticity of about 0.15. This holds row by row, across days of the week, and across market shifts.
2. **Slow upward trend.** About +0.6% per month over the year.
3. **Quarter-end ramp.** In March, June and September, rates climb about 4% from the 1st to the 30th and reset at the start of the next month.

`market_index` hurts when it is given to the trees directly (MAPE 4.4%). The trees mix it up with the seasonal level and cannot extrapolate. As a linear term next to the trend, it helps.

# Train/validation split

Validation loads are dated November-December, after all training data (January-October). A random split would leak the same dates into both sides, so the splits are by time. Each split trains on data before its cutoff and tests on everything after it.

Leakage checks:

- The outlier filter runs inside `fit`, so it only sees rows the model trains on. Holdout rows are never filtered by their own labels. The "normal rates" MAE uses the label only to split the reported error, never as model input.
- No feature uses `posted_rate`. The only cross-row feature is the day's mean `market_index`, which fills missing values and the December inputs. It uses `market_index` only, a feature that is known on that date.
- `quote_signal` is not used.
- The final model is refit on January-October only. The validation file provides features, never labels.
- Caveat: the trend and quarter-end shapes were found by exploring all of January-October. The ramp was already clear in March and June, before the September holdout.

| Model: MAE normal-rate loads / all loads | Train Jan-Jul, test Aug-Oct | Train Jan-Aug, test Sep-Oct | Train Jan-Sep, test Oct |
|---|---|---|---|
| Trees only (load features + day of week) | 42.52 / 96.58 | 43.84 / 99.86 | 41.25 / 101.85 |
| **Linear market part + trees (final)** | **38.32 / 92.43** | **43.28 / 99.27** | **39.15 / 99.76** |

Values are MAE in dollars. A lower bound, using the true daily rate level, is about \$36 on the Sep-Oct split. The rest of the error comes from market jumps that cannot be seen ahead of time (for example, early October). Giving `market_index` to the trees, using absolute-error loss, or adding day of week to the trees all made the holdout worse. The final model is refit on all January-October data, after the same outlier filter.

# Model

1. `LinearRegression` of `log(posted_rate)` on `log(market_index)`, the day number, and the quarter-end day (the day of the month in Mar/Jun/Sep/Dec, otherwise 0).
2. `HistGradientBoostingRegressor` (300 iterations, learning rate 0.05) fitted to what is left, using the load features.

The prediction is `exp(linear + trees)`.

# December prediction chart

The fixed inputs are Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes, so the chart shows only the market part:

- the weekly `market_index` cycle (peaking Thursday);
- the quarter-end ramp, the same as in March, June and September;
- the trend.

Predictions rise from about \$815 to \$881. Holiday effects such as Christmas are not modelled, because the training data has no November or December.

![](../scorer_results/candidate_december.png)
