# Bike-share demand planner: final write-up

## Forecast protocol

The app forecasts hourly Capital Bikeshare demand one calendar day ahead. The chronological windows are fixed: training ends November 5, 2012; validation runs November 6-December 3; and the final test runs December 4-31. Selection and tuning use validation only. The final test has 672 forecast rows and 670 observed actuals; missing observations are excluded from error scores. Operational forecasts use only information known before the target date. The best model uses no weather measurements, and the simple baseline also uses no weather measurements. Weather appears only in the reliability check as the latest observation before the forecast; no same-day or future weather is used. Same-day weather appears in the collapsed after-the-fact review, and the comparison's Oracle row uses future weather for diagnosis only and is not selectable.

## Model results and choice

| Model | Practice MAE | Final MAE | Final RMSE | Final WAPE | 28-day runtime |
|---|---:|---:|---:|---:|---:|
| CatBoost (selected) | 45.81 | 43.73 | 70.07 | 27.22% | 6.87 s |
| Seasonal Profile | 62.22 | 67.82 | 117.64 | 42.21% | 0.79 s |
| Same time last week | 82.83 | 62.88 | 110.18 | 39.14% | 0.78 s |
| Ridge | 54.08 | 53.97 | 92.24 | 33.59% | 0.80 s |
| SARIMAX | 82.16 | 71.02 | 107.85 | 44.21% | 4.82 s |
| Oracle weather (not usable) | 47.92 | 35.94 | 56.85 | 22.37% | 6.70 s |

CatBoost remains selected because it had the lowest usable practice-period MAE. Its 6.87-second 28-day runtime is within the 10-minute limit. Validation-only tuning keeps full history, all lag features, no target-day weather, depth 8, and 900 iterations: past climatology scored 45.34 versus 45.81, but the paired 95% difference interval (-1.44, +0.46) included zero. The apparent gain is within noise.

## Reliability and operator guidance

Practice-period daily MAE was 57.97 rentals on unusual days (n=13), versus 35.18 on ordinary days (n=15). Bands scale with each hourly forecast and are calibrated by day reliability and peak/off-peak status. Validation coverage was 84.48% overall, 84.52% at peak hours, 79.89% on ordinary hours, and 89.74% on unusual hours. Final-test coverage is report-only: 82.84% overall and 76.19% at peak hours (83.06% ordinary, 82.58% unusual). December 4 was High reliability; its band covered 15 of 24 hours, including 2 of 3 predicted peaks. Eight complete earlier-2012 public holidays had 19.5% mean absolute daily-total error, +8.6% signed daily bias, and +40.6% signed peak-hour bias. December 22 is Medium reliability; December 24, 26, 27, 29, and 31 are Low because of the known holiday season combined with other forecast-time risk signals. The app advises a smaller later holiday top-up, an extra buffer, and a 7 AM re-check.

## Explanations and review

The CatBoost comparison is against its mean forecast on the previous eight eligible same-weekday, non-holiday, non-abnormal days. Operator text rounds rentals to tens, cites material reasons only, and labels them as signals rather than proven causes. The Explanation check reports additivity, per-reason direction/correlation/size checks, an all-cited-reasons-at-once reference error, and a top-reason deletion comparison with a random group. Seasonal Profile is explained as a four-week same-hour average that ignores holidays, weather, and trends. Explanations are not proven causes.

On December 11, CatBoost forecast 4,820 rentals against 5,501 actual; on December 21 it forecast 4,275 against 3,623; and on December 25 it forecast 2,088 across the 23 observed hours against 1,013. Switching December 25 to Seasonal Profile changes the forecast to 5,402 and changes the period error card and explanation. Across December 22-31, those dates contributed 49.0% of CatBoost's and 65.4% of Seasonal Profile's total final-test absolute hourly error. These are artifact-derived examples, not guarantees of future performance.

## Reproducibility

Create a fresh Python 3.14 environment and follow the setup and verification commands in [README.md](README.md). Automated checks cover AppTest rendering, model switching, operator text, counterfactual explanations, fixed splits, artifact values, and future-data poisoning.
