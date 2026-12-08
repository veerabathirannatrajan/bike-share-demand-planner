# Project status

## Protected protocol

The split is unchanged: training through 2012-11-05, validation 2012-11-06 through 2012-12-03, and final test 2012-12-04 through 2012-12-31. Forecasts are rolling and one day ahead. No test score was used to tune or select a model.

## Current model and evidence

CatBoost remains selected with full training history, all lag features, no weather, depth 8, and 900 iterations. Artifact comparison: validation MAE/RMSE 45.81/73.87; final-test MAE/RMSE 43.73/70.07; 28-day runtime 6.87 seconds. Seasonal Profile remains the selectable simple baseline (62.22/105.01 validation MAE/RMSE; 67.82/117.64 final-test). The selector offers only these two models.

Phase B tested alternate losses/targets, rolling refits, recency weights, seed averaging, a Christmas feature, LightGBM, a blend, and assumed-weather scenarios. No candidate satisfied the preregistered validation MAE and paired-bootstrap rule. Assumed weather is comparison-only because the dataset has no real 2012 forecasts; its fixed-seed external table and poisoning results are saved under `outputs\`.

The band report measures 84.48% validation coverage overall and 84.52% at predicted peaks. Final-test report-only coverage is 82.84% overall and 76.19% at peaks. December 22-31 accounts for 49.0% of CatBoost and 65.4% of baseline total absolute test error.

## Verification

The latest complete run passed 43 pytest tests, `scripts\verify_submission.py`, and AppTest across Forecast, Compare, and Explanation check. The checked-in experiment runner can regenerate validation evidence and the report-only weather comparison after `src\run_pipeline.py`.

## Remaining manual submission steps

- Record the four-minute screen demo using `reports\demo_script.md`.
- Replace `Demo video: <link>` in README with the submitted video link.
- Push the final commits to GitHub.
