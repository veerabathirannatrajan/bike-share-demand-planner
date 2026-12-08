# Project handoff

This note records the current implementation and verified artifact state. The user-facing overview and run instructions are in [README.md](README.md).

## Protected forecast protocol

The split boundaries are fixed and checked by `scripts/verify_submission.py`:

- Training: 2011-01-01 00:00 through 2012-11-05 23:00.
- Validation: 2012-11-06 00:00 through 2012-12-03 23:00.
- Final test: 2012-12-04 00:00 through 2012-12-31 23:00.

Forecasting is rolling, one day at a time, with 24 output rows per date. Features are built from history strictly before the target day. Target components (`casual`, `registered`) are excluded. The deployed model uses no weather; the validation-only tuner can evaluate past-only weather features but never target-day weather. Missing actual hours remain missing and are excluded from metrics. Future-poisoning checks verify that future counts and weather cannot alter forecast inputs.

## Current selected model and comparison

CatBoost is selected from validation MAE only. The final settings are 900 iterations, depth 8, learning rate 0.04, L2 regularization 10, full history, all lag features, and no weather.

Artifact-backed comparison (670 observed hours in both windows):

| Model | Validation MAE | Validation RMSE | Validation WAPE | Test MAE | Test RMSE | Test WAPE | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 45.81 | 73.87 | 21.71% | 43.73 | 70.07 | 27.22% | 6.83 s |
| Seasonal Profile | 62.22 | 105.01 | 29.48% | 67.82 | 117.64 | 42.21% | 0.60 s |
| Same hour last week | 82.83 | 130.65 | 39.25% | 62.88 | 110.18 | 39.14% | 0.60 s |
| Ridge | 54.08 | 89.67 | 25.62% | 53.97 | 92.24 | 33.59% | 0.61 s |
| SARIMAX | 82.16 | 124.46 | 38.93% | 71.02 | 107.85 | 44.21% | 4.83 s |

SARIMAX uses weekly Fourier terms and known-ahead calendar regressors; it does not use weather. The test period is report-only and does not determine the selected model.

The 12 one-factor validation tuning trials cover training window length, lag feature set, weather input mode, depth, and iteration count. The lowest validation MAE (45.81) is the selected depth-8 trial. Ties are resolved by runtime.

## Explanations, reliability, and operations

- CatBoost uses model-native SHAP values, grouped into operator-facing driver categories. The selected-day reference is the model's average output over its prior eight complete same-weekday, non-holiday days. Grouped driver effects are additive to forecast minus reference.
- Seasonal Profile is explained from its actual four-week same-hour averaging mechanism; it has no weather or holiday model.
- SARIMAX is explained from its weekly Fourier/calendar-regression mechanism and is not described as having CatBoost-style feature attribution.
- Explanation Check follows the sidebar date, checks additivity, audits each cited group across the test-day peaks, supports labeled what-ifs, and can run a live future-poisoning test.
- Reliability uses known-ahead holiday proximity, rarity of latest observed weather in prior-year history, abnormal recent demand, and the number of comparable prior training days. Validation unusual-day MAE was 66.48 (n=10) versus 34.25 (n=18), 94.1% higher.
- Empirical validation planning-band coverage was 83.6% overall (670 observations), 80.0% on ordinary hours (n=430), and 90.0% on unusual hours (n=240). Band half-widths were 53.42 rentals for ordinary days and 173.36 for unusual days.
- Recommendations reflect forecast peak hours, demand versus typical, and reliability; unusual days call for a 7 AM re-check.
- Error cards compare the selected model with the Seasonal Profile on the same selected window and show selected-day MAE/RMSE.

## Important files and artifacts

- `src\forecasting.py` — split-safe feature engineering and rolling forecasts.
- `src\run_pipeline.py` — model training, validation-only tuning, comparisons, and artifact generation.
- `src\explanations.py` and `src\explanation_audit.py` — grouped explanations, counterfactual checks, and leakage test.
- `src\reliability.py` and `src\recommendations.py` — forecast-time reliability and operator actions.
- `app\streamlit_app.py` — Streamlit dashboard.
- `outputs\model_comparison.csv` — validation/test metrics and selection rationale.
- `outputs\tuning_results.csv` — validation-only tuning evidence.
- `outputs\final_test_forecasts.csv` — 672 rows, including 670 observed test outcomes.
- `outputs\catboost_validation.csv` — validation forecast used for reliability evidence.
- `outputs\pipeline_metadata.json` — split boundaries, settings, model selection, and counts.
- `models\catboost_model.cbm` — final CatBoost model fit on pre-test labels.

## Validation commands

From the project root:

```powershell
venv\Scripts\python.exe -m pytest -q tests
venv\Scripts\python.exe scripts\verify_submission.py
```

Rebuild artifacts with `venv\Scripts\python.exe src\run_pipeline.py`. Do not change the protected split dates or tune against final test scores.
