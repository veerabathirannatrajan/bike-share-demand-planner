# Bike-share demand planner

This project forecasts hourly Capital Bikeshare rentals one calendar day at a time. The Streamlit app has Forecast, Compare, and Explanation check views. The operational selector offers Best model (CatBoost) and Simple baseline (Seasonal Profile); other models remain diagnostic comparisons.

## Forecast protocol and leakage safety

The chronological splits are fixed:

| Split | Dates |
|---|---|
| Training | 2011-01-01 through 2012-11-05 |
| Validation | 2012-11-06 through 2012-12-03 |
| Final test | 2012-12-04 through 2012-12-31 |

Model comparisons and tuning use validation only. Test metrics are post-selection reporting. Each test date has 24 forecast rows; the final test includes 670 observed hourly targets out of 672 possible hours, and missing actuals remain unknown and are omitted from error metrics.

Each day is forecast using information available before that day. Observed counts are revealed only after the daily forecast; a missing historical hour is represented by its prior forecast. Target components (`casual`, `registered`) are excluded. The best model uses no weather measurements, and the simple baseline also uses no weather measurements. Weather appears only in the reliability check as the latest observation before the forecast; no same-day or future weather is used. A separate oracle row intentionally uses the target day's observed weather for diagnosis only; it is marked unusable, leakage-unsafe, and cannot be selected.

The submission verifier checks split boundaries and output contracts, and runs a future-poisoning test to confirm future counts and weather cannot change forecast inputs.

## Models and measured results

Each score uses the same 670 observed hourly targets. Runtime is measured fit-plus-28-day forecast time. Test scores are evaluation results only.

| Model | Validation MAE | Validation RMSE | Validation WAPE | Test MAE | Test RMSE | Test WAPE | 28-day runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost (selected) | 45.81 | 73.87 | 21.71% | 43.73 | 70.07 | 27.22% | 6.87 s |
| Seasonal Profile | 62.22 | 105.01 | 29.48% | 67.82 | 117.64 | 42.21% | 0.79 s |
| Same hour last week | 82.83 | 130.65 | 39.25% | 62.88 | 110.18 | 39.14% | 0.78 s |
| Ridge | 54.08 | 89.67 | 25.62% | 53.97 | 92.24 | 33.59% | 0.80 s |
| SARIMAX | 82.16 | 124.46 | 38.93% | 71.02 | 107.85 | 44.21% | 4.82 s |
| Oracle weather (not usable) | 47.92 | 77.62 | 22.71% | 35.94 | 56.85 | 22.37% | 6.70 s |

CatBoost remains selected: it has the lowest validation MAE among usable models, with a much faster runtime than SARIMAX and a simpler transparent alternative in Seasonal Profile. Production settings remain full training history, all lag features, no weather, depth 8, and 900 iterations. The comparison also reports weather use, leakage safety, selectability, the selected marker, and this accuracy/speed/simplicity rationale.

### Validation-only tuning

One-factor tables cover full/365/180/90-day training windows; all, compact, recent-demand, and weekly-profile lag sets; no weather, last-observed weather, trailing-week weather, and past climatology; depth 4/6/8; and 600/900/1200 iterations. Every table marks the unchanged production setting. Differences are assessed with paired bootstrap intervals over daily validation MAE.

Past climatology had the lowest measured trial MAE (45.34 versus 45.81 for production), but the paired 95% interval for the difference was -1.44 to +0.46 rentals and included zero. It is within validation noise, so production stays on the existing no-weather configuration. No test score participates in tuning.

### Reliability and planning bands

Reliability uses forecast-time signals: known holiday proximity, rarity of the latest observed weather condition in prior-year history, abnormal recent demand, and the number of comparable prior training days. Validation daily MAE was 57.97 rentals on unusual days (n=13) versus 35.18 on ordinary days (n=15), or 64.8% higher on unusual days.

Bands scale with the hourly forecast and are calibrated separately for ordinary/unusual days and peak/off-peak hours. The validation rolling forecasts covered 84.48% of 670 observed hours overall and 84.52% of peak hours; coverage was 79.89% on ordinary hours and 89.74% on unusual hours. The corresponding hourly scales are 0.27/0.44 of the forecast for ordinary peak/off-peak hours and 0.68/0.82 for unusual peak/off-peak hours. On the final test, report-only coverage was 82.84% overall and 76.19% at peak hours (83.06% ordinary, 82.58% unusual). December 4 was High reliability; its ordinary band covered 15 of 24 hours, including 2 of its 3 forecast peaks. These are measured coverages, not guarantees of future coverage.

The same-weekday demand check uses only training history available by the forecast date. On October 29 and 30, the latest complete day (October 28) made the recent-demand signal unusual, so both dates receive Medium reliability; neither prior week was unusually low. For November 6, October 30 had 1,096 rentals versus a 4,687-rental Tuesday training baseline (23.4%), flagging a low prior-week signal. October 29 and 30 are excluded from November 6's reference; the eight eligible Tuesdays run from September 4 through October 23.

The calendar-based holiday season is December 24-January 1. December 22 is Medium reliability; December 24, 26, 27, 29, and 31 are Low. Eight complete earlier-2012 public holidays provide out-of-sample evidence: mean daily-total absolute error was 19.5%, signed bias was +8.6% (overprediction), and predicted-peak-hour signed bias was +40.6%. These figures describe a small historical sample, not a guarantee.

## Explanations and operator workflow

- The CatBoost typical-day reference is the model's average output on the previous eight available non-holiday days with the same weekday. Operator text cites only effects of at least 15 rentals and uses plain-language driver groups. Peak-hour group effects are checked for additivity. SHAP describes raw model output before nonnegative clipping; attributions are not causal.
- The day summary compares its forecast total with that reference and lists the three largest positive and two largest negative drivers.
- Seasonal Profile is explained from its actual mechanism: the average for the same hour over the previous four weeks. It ignores holidays, weather, and trends.
- SARIMAX is explained from its weekly/daily Fourier terms and known-ahead calendar regressors; it does not use weather or provide CatBoost-style feature attributions.
- Explanation check follows the sidebar date, reports additivity and cited-reason counterfactuals, checks all cited reasons together and top-reason deletion against a random group, and offers a live future-poisoning check. Counterfactual sizes may differ from text because model factors interact.
- Recommendations use forecast peaks, comparison with a typical day, and the reliability badge. Unusual days prompt a 7 AM re-check.
- Forecast error cards compare the selected model with Seasonal Profile over the same selected window and show selected-day MAE/RMSE. The default window is Final test period.
- A collapsed after-the-fact review is the only dashboard section that shows same-day weather. Compare includes daily selected-model and baseline errors across the 28-day final test: December 22-31 accounts for 49.0% of CatBoost's and 65.4% of Seasonal Profile's total absolute test error.

## Dashboard appearance and screenshots

The dashboard uses a single Clean appearance: a warm cream canvas, white cards, teal headings, and system font fallbacks so it remains usable offline.

![Forecast dashboard in the Clean appearance](docs/dashboard-clean.png)

The sidebar's small Vino scooter model is by minghauLoh, sourced from [Sketchfab](https://sketchfab.com/3d-models/vino-2205f4e69bc64df3aab03c71ab9d7492), and distributed under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The recording flow is in the [demo video script](reports/demo_script.md).

## Setup and commands

Create a fresh Python 3.14 environment from the project root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_submission.py
.\.venv\Scripts\python.exe -m pytest -q tests\test_explanation_check_app.py
```

Rebuild forecasts and model artifacts when changing the pipeline:

```powershell
.\.venv\Scripts\python.exe src\run_pipeline.py
```

Run the dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

## Main artifacts

- `outputs\model_comparison.csv` — validation/test scores, runtime, model flags, and selection rationale.
- `outputs\tuning_results.csv` — validation-only one-factor tuning table and noise intervals.
- `outputs\final_test_forecasts.csv` — 672 hourly forecasts with actual-availability flags.
- `outputs\catboost_validation.csv` — rolling validation forecasts used for reliability calibration.
- `outputs\holiday_backtest.csv` — earlier-2012 out-of-sample public-holiday evidence.
- `outputs\pipeline_metadata.json` — fixed split dates, selected settings, metrics, and test coverage counts.
- `models\catboost_model.cbm` — final selected model, fit only on labels available before the test period.

## Data provenance

The source is the public Bike Sharing Dataset released by Hadi Fanaee-T and Joao Gama. See `data\Readme.txt` for dataset details and citation.
