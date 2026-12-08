# Bike-share demand planner

A leakage-safe, one-day-ahead forecasting and planning app for hourly Capital Bikeshare demand. It combines rolling forecasts with operator-friendly explanations, uncertainty signals, and model comparisons. The Streamlit dashboard has Forecast, Compare, and Explanation check views. Operators can select CatBoost or the Seasonal Profile baseline; the remaining models are included for comparison.

## Local setup and run

Use Windows PowerShell from the project root. The following commands create an isolated Python environment and install the pinned application and development dependencies:

```powershell
Set-Location E:\vs_code\bike-share-demand-planner
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### Start or restart the dashboard

After the first setup, start the app with:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
~~~

The app opens in a browser. Use the sidebar to choose a model, forecast date, and evaluation window. The default evaluation window is the final test period.

If port 8501 is already in use, start the dashboard on port 8502:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.port 8502
~~~

To run the checks before submission:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_submission.py
```

The test period and final-test scores are for evaluation only; neither is used to tune or select the production model. The checked-in data, model, and output artifacts allow the app and verifier to run without rebuilding the pipeline.

## Deploy on Streamlit Community Cloud

The app entry point is `app/streamlit_app.py`; its dependencies are declared in the repository-root `requirements.txt`. To create a Community Cloud deployment:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Choose **Create app** and select `veerabathirannatrajan/bike-share-demand-planner`.
3. Select branch `main` and set the main file path to `app/streamlit_app.py`.
4. In **Advanced settings**, choose Python 3.14 to match the tested environment, then deploy.

Pushing a commit to the selected branch updates an existing deployment. If the repository is not listed, connect or authorize the correct GitHub account in Community Cloud settings first; pushing code to GitHub does not by itself create or link a Community Cloud app. No app secrets are required by this project.

## Forecast protocol and leakage safety

The chronological splits are fixed:

| Split | Dates |
|---|---|
| Training | 2011-01-01 through 2012-11-05 |
| Validation | 2012-11-06 through 2012-12-03 |
| Final test | 2012-12-04 through 2012-12-31 |

Model selection and tuning use validation only. Test metrics are read after selection and are reporting-only. Each test date has 24 forecast rows; the final test includes 670 observed hourly targets out of 672 possible hours, and missing actuals remain unknown and are omitted from error metrics.

Each day is forecast using information available before that day. Observed counts are revealed only after the daily forecast; a missing historical hour is represented by its prior forecast. Target components (`casual`, `registered`) are excluded. The best model uses no weather measurements, and the simple baseline also uses no weather measurements. Weather appears only in the reliability check as the latest observation before the forecast; no same-day or future weather is used. A separate oracle row intentionally uses the target day's observed weather for diagnosis only; it is marked unusable, leakage-unsafe, and cannot be selected.

The submission verifier checks split boundaries and output contracts, and runs a future-poisoning test to confirm future counts and weather cannot change forecast inputs.

## Models and measured results

Each score uses the same 670 observed hourly targets. Runtime is measured fit-plus-28-day forecast time. Test scores are evaluation results only.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE | 28-day runtime |
|---|---:|---:|---:|---:|---:|
| CatBoost (selected) | 45.81 | 73.87 | 43.73 | 70.07 | 6.87 s |
| Seasonal Profile | 62.22 | 105.01 | 67.82 | 117.64 | 0.79 s |
| Same hour last week | 82.83 | 130.65 | 62.88 | 110.18 | 0.78 s |
| Ridge | 54.08 | 89.67 | 53.97 | 92.24 | 0.80 s |
| SARIMAX | 82.16 | 124.46 | 71.02 | 107.85 | 4.82 s |
| LightGBM | 50.79 | 79.03 | 45.66 | 75.19 | 2.64 s |
| Assumed weather 1x (scenario only) | 44.40 | 70.53 | 39.84 | 62.53 | 8.26 s |
| Assumed weather 2x (scenario only) | 46.88 | 73.41 | 43.80 | 67.40 | 7.68 s |
| Assumed weather 3x (scenario only) | 46.07 | 72.71 | 44.33 | 68.72 | 7.84 s |
| Oracle weather (not usable) | 47.92 | 77.62 | 35.94 | 56.85 | 6.70 s |

CatBoost remains selected: it has the lowest validation MAE among usable models, with a much faster runtime than SARIMAX and a simpler transparent alternative in Seasonal Profile. Production settings remain full training history, all lag features, no weather, depth 8, and 900 iterations. The comparison also reports weather use, leakage safety, selectability, the selected marker, and this accuracy/speed/simplicity rationale.

Final-test scores are reporting only. LightGBM is comparison-only. Assumed-weather results are hypothetical external-input scenarios, not real forecasts: the dataset has no historical 2012 weather forecasts. At 1x, the fixed-seed generator targets 2 C temperature, 10 percentage-point humidity, and 5 km/h wind error, with about 70% weather-category accuracy; shared daily offsets create day-correlated errors. The model consumes only the generated weather table, and a poisoning check confirms that changing other target-day facts does not change its inputs. None of the scenarios was selected: the best validation MAE was the 1x run at 44.40, but its paired daily-MAE 95% interval versus CatBoost was -6.32 to +3.69 and included zero. The 2x scenario is the predeclared headline level. On the final test, 1x retained 50.0% of the oracle MAE gain, while 2x and 3x retained -0.8% and -7.7%; these test results did not affect selection.

The other validation-only experiments also left production unchanged: MAE, Huber, Poisson, log1p, ratio-target, and recency-weighted CatBoost, daily/weekly rolling refits, three-seed averaging, LightGBM, the CatBoost/LightGBM/Ridge blend, and the Christmas calendar feature did not meet the paired-uncertainty adoption rule. The Christmas feature's separate 2011 holiday backtest had 8 days; its paired daily-MAE interval was -2.93 to +3.15 rentals and included zero. Full candidate results and intervals are in `outputs\validation_experiments.csv` and `outputs\validation_experiment_selection.json`.

### Validation-only tuning

One-factor tables cover full/365/180/90-day training windows; all, compact, recent-demand, and weekly-profile lag sets; no weather, last-observed weather, trailing-week weather, and past climatology; depth 4/6/8; and 600/900/1200 iterations. Every table marks the unchanged production setting. Differences are assessed with paired bootstrap intervals over daily validation MAE.

Past climatology had the lowest measured trial MAE (45.34 versus 45.81 for production), but the paired 95% interval for the difference was -1.44 to +0.46 rentals and included zero. It is within validation noise, so production stays on the existing no-weather configuration. No test score participates in tuning.

### Reliability and planning bands

Reliability uses forecast-time signals: known holiday proximity, rarity of the latest observed weather condition in prior-year history, abnormal recent demand, and the number of comparable prior training days. Validation daily MAE was 57.97 rentals on unusual days (n=13) versus 35.18 on ordinary days (n=15), or 64.8% higher on unusual days.

Bands scale with the hourly forecast and are calibrated separately for ordinary/unusual days and peak/off-peak hours. The validation rolling forecasts covered 84.48% of 670 observed hours overall and 84.52% of peak hours; coverage was 79.89% on ordinary hours and 89.74% on unusual hours. The corresponding hourly scales are 0.27/0.44 of the forecast for ordinary peak/off-peak hours and 0.68/0.82 for unusual peak/off-peak hours. On the final test, report-only coverage was 82.84% overall and 76.19% at peak hours (83.06% ordinary, 82.58% unusual). December 4 was High reliability; its ordinary band covered 15 of 24 hours, including 2 of its 3 forecast peaks. These are measured coverages, not guarantees of future coverage.

The same-weekday demand check uses only training history available by the forecast date. On October 29 and 30, the latest complete day (October 28) made the recent-demand signal unusual, so both dates receive Medium reliability; neither prior week was unusually low. For November 6, October 30 had 1,096 rentals versus a 4,687-rental Tuesday training baseline (23.4%), flagging a low prior-week signal. October 29 and 30 are excluded from November 6's reference; the eight eligible Tuesdays run from September 4 through October 23.

The calendar-based holiday season is December 24-January 1. December 22 is Medium reliability; December 24, 26, 27, 29, and 31 are Low. Eight complete earlier-2012 public holidays provide out-of-sample evidence: mean daily-total absolute error was 19.5%, signed bias was +8.6% (overprediction), and predicted-peak-hour signed bias was +40.6%. There were 18 public-holiday dates in training. These figures describe a small historical sample, not a guarantee.

## Explanations and operator workflow

- The CatBoost typical-day reference is the model's average output on the previous eight available non-holiday days with the same weekday. Operator text cites only effects of at least 15 rentals and uses plain-language driver groups. Peak-hour group effects are checked for additivity. SHAP describes raw model output before nonnegative clipping; attributions are not causal.
- The day summary compares its forecast total with that reference and lists the three largest positive and two largest negative drivers.
- Seasonal Profile is explained from its actual mechanism: the average for the same hour over the previous four weeks. It ignores holidays, weather, and trends.
- SARIMAX is explained from its weekly/daily Fourier terms and known-ahead calendar regressors; it does not use weather or provide CatBoost-style feature attributions.
- Explanation check follows the sidebar date, reports additivity and cited-reason counterfactuals, checks all cited reasons together and top-reason deletion against a random group, and offers a live future-poisoning check. Counterfactual sizes may differ from text because model factors interact.
- Recommendations use forecast peaks, comparison with a typical day, and the reliability badge. Unusual days prompt a 7 AM re-check.
- Forecast error cards compare the selected model with Seasonal Profile over the same selected window and show selected-day MAE/RMSE. The default window is Final test period.
- A collapsed after-the-fact review is the only dashboard section that shows same-day weather. Compare includes daily selected-model and baseline errors across the 28-day final test: December 22-31 accounts for 49.0% of CatBoost's and 65.4% of Seasonal Profile's total absolute test error.

### Limitations

Attributions are not causal. One-at-a-time and all-at-once what-ifs can differ because model factors interact. Training contains only 18 public-holiday dates, and the UCI data is city-wide without station IDs. No real historical weather forecasts exist, so assumed-weather rows are hypothetical and cannot be selected. The Christmas-week collapse dominates test error: December 22-31 contributes 49.0% of CatBoost and 65.4% of baseline total absolute error.

## Dashboard appearance and screenshots

The dashboard uses a single Clean appearance: a warm cream canvas, white cards, teal headings, and system font fallbacks so it remains usable offline.

![Forecast dashboard in the Clean appearance](docs/dashboard-clean.png)

The sidebar's small Vino scooter model is by minghauLoh, sourced from [Sketchfab](https://sketchfab.com/3d-models/vino-2205f4e69bc64df3aab03c71ab9d7492), and distributed under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/).

## Online app and demo video

- Deployed dashboard: [Open the live Bike-share Demand Planner](https://veerabathirannatrajan-bike-share-demand-appstreamlit-app-tn1o2p.streamlit.app/)
- Demo video folder: [Open the Google Drive demo folder](https://drive.google.com/drive/folders/1861JPYuStRoLSB0nJHLu97IYPqHzEE7X?usp=sharing)

The project demo video is available in the [Google Drive demo folder](https://drive.google.com/drive/folders/1861JPYuStRoLSB0nJHLu97IYPqHzEE7X?usp=sharing).

## Rebuild artifacts

Rebuild forecasts and comparison artifacts only when changing the pipeline. This takes longer than starting the app and rewrites generated files under `outputs\` and `models\`:

```powershell
.\.venv\Scripts\python.exe src\run_pipeline.py
.\.venv\Scripts\python.exe scripts\run_validation_experiments.py
.\.venv\Scripts\python.exe scripts\run_validation_experiments.py --weather-test-report
.\.venv\Scripts\python.exe scripts\verify_submission.py
```

## Main artifacts

- `outputs\model_comparison.csv` — validation/test scores, runtime, model flags, and selection rationale.
- `outputs\tuning_results.csv` — validation-only one-factor tuning table and noise intervals.
- `outputs\final_test_forecasts.csv` — 672 hourly forecasts with actual-availability flags.
- `outputs\catboost_validation.csv` — rolling validation forecasts used for reliability calibration.
- `outputs\holiday_backtest.csv` — earlier-2012 out-of-sample public-holiday evidence.
- `outputs\pipeline_metadata.json` — fixed split dates, selected settings, metrics, and test coverage counts.
- `outputs\validation_experiments.csv` and `outputs\validation_experiment_selection.json` — validation-only candidate scores, paired intervals, and frozen selection.
- `outputs\assumed_weather_test_report.csv` — report-only hypothetical-weather test metrics and oracle-gain share.
- `models\catboost_model.cbm` — final selected model, fit only on labels available before the test period.

## Project layout

- `app\` — Streamlit dashboard and theme.
- `src\` — data preparation, forecasting, evaluation, explanation, reliability, and recommendation logic.
- `tests\` — unit and app-level regression tests.
- `scripts\` — submission verifier and validation-experiment runners.
- `data\` — source dataset and generated chronological split/features.
- `models\` and `outputs\` — selected model and measured forecast, comparison, audit, and tuning artifacts.
- `docs\` and `reports\` — dashboard screenshot and forecast audit.

The `.gitignore` excludes local environments, caches, credentials, and transient OS/editor files. It intentionally does not ignore the supplied data, trained models, or generated evaluation artifacts: those are needed to reproduce and inspect this submission.

## Data provenance

The source is the public Bike Sharing Dataset released by Hadi Fanaee-T and Joao Gama. See `data\Readme.txt` for dataset details and citation.
