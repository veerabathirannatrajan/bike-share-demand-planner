# Bike-share demand planner

## Forecast protocol and model choice

The app produces rolling hourly forecasts one calendar day ahead. The split is fixed: training ends November 5, 2012; validation is November 6-December 3; and the final test is December 4-31. Each test day has 24 forecast rows; 670 of 672 actuals are observed. Validation alone determines selection; test metrics are report-only.

| Model | Validation MAE | Test MAE | Test RMSE | 28-day runtime |
|---|---:|---:|---:|---:|
| CatBoost (selected) | 45.81 | 43.73 | 70.07 | 6.87 s |
| Seasonal Profile | 62.22 | 67.82 | 117.64 | 0.79 s |
| LightGBM | 50.79 | 45.66 | 75.19 | 2.64 s |
| SARIMAX | 82.16 | 71.02 | 107.85 | 4.82 s |
| Oracle weather (unusable) | 47.92 | 35.94 | 56.85 | 6.70 s |

CatBoost is retained because it had the lowest validation MAE among selectable operational models, with better accuracy than the transparent Seasonal Profile and runtime well inside the ten-minute limit. It uses full training history, all lag features, depth 8, 900 iterations, and no weather.

Validation experiments included alternative losses and targets, recency weights, daily/weekly refitting, seed averaging, a Christmas feature, LightGBM, a blend, and assumed-weather scenarios. None improved validation MAE with a paired daily-error 95% interval wholly below zero. The best synthetic-weather result was 1x noise: validation MAE 44.40 versus 45.81, but its interval (-6.32 to +3.69) included zero. The predeclared 2x scenario scored 46.88. The 2011 Christmas backtest covered 8 days and its interval also included zero; production and the split were unchanged.

## Inputs, explanations, and reliability

The best model and simple baseline use no weather measurements. Weather appears only in reliability as the latest observation before forecasting. No same-day or future weather enters an operational forecast. The Oracle uses same-day observed weather for diagnosis only. Assumed-weather results use a fixed-seed external table with documented noise, but no real historical 2012 forecasts exist, so those rows are hypothetical and not selectable.

CatBoost explanations compare a forecast with its average output on the prior eight eligible same-weekday, non-holiday days. Grouped contributions add to the forecast difference; operator text uses plain language. Seasonal Profile is explained from its actual four-week same-hour average and ignores holidays, weather, and trends. Explanation check tests cited reasons individually and together, deletion, and future-data poisoning. Attributions are model signals, not proven causes.

Validation planning-band coverage was 84.48% overall and 84.52% at predicted peaks. Final-test report-only coverage was 82.84% overall and 76.19% at peaks. Eight earlier-2012 public holidays had 19.5% mean absolute daily-total error, +8.6% signed total bias, and +40.6% signed peak-hour bias. Same-day weather appears only in the collapsed after-the-fact review.

## Limitations

Attributions are not causal; one-at-a-time and all-at-once what-ifs differ because factors interact. Training includes 18 public-holiday dates, and the data is city-wide without station IDs. No real historical weather forecasts are available. December 22-31 contributes 49.0% of CatBoost's and 65.4% of Seasonal Profile's total absolute test error. Historical scores and uncertainty bands are not guarantees.
