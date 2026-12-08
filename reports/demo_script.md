# Demo video script

Target length: 3 to 5 minutes. Record the running Streamlit app at a readable resolution. The figures below are from the current generated artifacts; all scores use 670 observed hours.

## 1. Forecast and operator text

Start on Forecast with the default Final test period and CatBoost. Show the selected-day total, typical comparable day, forecast peaks, reliability badge, and the 24-hour forecast. Read the day summary: it compares against the model's average output for the previous eight available non-holiday days with the same weekday and names the three strongest positive and two strongest negative plain-language reasons. Point out that reasons below 15 rentals are omitted and the short note says SHAP is not causal.

For the three peak hours, show the model-based grouped explanations. The Audit view reports an explanation mismatch below 0.000001 rentals when reasons add exactly to the forecast difference. Explain that this check uses peak hours and that raw SHAP output is distinct from nonnegative-clipped operational counts at very low demand.

## 2. Reliability and recommendation

Choose a holiday or another unusual date. Read the reliability level and evidence. On validation, unusual days had daily MAE 66.48 rentals (n=10) versus 34.25 (n=18), 94.1% higher. Validation bands covered 83.6% of observed hours overall, 80.0% of ordinary hours (n=430), and 90.0% of unusual hours (n=240); the unusual-day half-width was 173.36 rentals versus 53.42.

Show how the recommendation is derived from the forecast peaks, reliability, and comparison with the typical day. Mention the 7 AM re-check on unusual days and that tomorrow's weather is unknown.

## 3. Model switch and comparison

Switch to Seasonal Profile and then SARIMAX; keep the date fixed. Explain the faithful mechanisms: Seasonal Profile averages the previous four same-hour weeks and ignores holidays/weather; SARIMAX uses weekly/daily Fourier terms and known-ahead calendar regressors, not weather. The selector changes the forecast and explanation.

Open Compare and show test MAE/RMSE/WAPE plus 28-day runtime:

| Usable model | Test MAE | Test RMSE | Test WAPE | Runtime |
|---|---:|---:|---:|---:|
| CatBoost | 43.73 | 70.07 | 27.22% | 6.87 s |
| Seasonal Profile | 67.82 | 117.64 | 42.21% | 0.79 s |
| Same hour last week | 62.88 | 110.18 | 39.14% | 0.78 s |
| Ridge | 53.97 | 92.24 | 33.59% | 0.80 s |
| SARIMAX | 71.02 | 107.85 | 44.21% | 4.82 s |

CatBoost remains selected because it had the lowest usable validation MAE (45.81). It is considerably faster than SARIMAX; Seasonal Profile is simpler to inspect. Show the Oracle weather row (test MAE 35.94) and its explicit warning: it uses the target day's observed weather, is not leakage-safe, and is never selectable.

## 4. Tuning and audit

Point out that validation-only tuning includes full/365/180/90-day training windows, four lag sets, four weather modes, and depth/iteration choices. Production remains full history, all lags, no weather, depth 8, 900 iterations. Past climatology's validation MAE was 45.34 versus 45.81, but the paired daily-MAE interval (-1.44, +0.46) includes zero, so that apparent difference is within noise.

Open Audit and show that the date follows the sidebar. Demonstrate a what-if: the text's claimed effect, the re-predicted effect, and whether their directions agree. Explain that counterfactual magnitudes can differ because model factors interact. Optionally click the live future-poisoning test; it confirms that altering future counts/weather does not change inputs available at forecast time.

## 5. Leakage statement

Close by saying that a daily forecast uses calendar fields and demand history available before that day. Same-day target values, `casual`/`registered`, and target-day weather are excluded from the operational models. The future-weather Oracle is diagnostic only. All 24 hours are forecast; missing actual timestamps remain unknown and are excluded from error scores.
