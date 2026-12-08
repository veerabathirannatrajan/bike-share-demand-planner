# Bike-share demand planner: final write-up

## Goal and protocol

The planner forecasts Capital Bikeshare demand one calendar day at a time and presents an hourly operating plan. Chronological training, practice, and final-check windows remain fixed; all model selection and tuning use the practice period only. The final-check period is reported after selection and does not influence tuning. Two final-check hours have no observed target and remain excluded from error calculations.

At each forecast origin, only history available before the target day is used. Operational models do not use target-day weather or the target's observed rental counts. A separate oracle-weather comparison is diagnostic only and cannot be selected.

## Selected model and evidence

CatBoost remains selected with full training history, all existing lag inputs, no weather, depth 8, and 900 iterations. Its final-check MAE is 43.73 rentals per hour, RMSE is 70.07, and WAPE is 27.22%, measured on the same 670 observed hours as the other models. The same-hour-last-week baseline has MAE 62.88 and RMSE 110.18; Seasonal Profile has MAE 67.82 and RMSE 117.64.

The validation-only one-factor tuning covered four training windows, four lag sets, four weather input modes, and CatBoost depth and iteration choices. Past climatology's MAE was 45.34 compared with 45.81 for the selected no-weather setting, but its paired daily-MAE interval (-1.44, +0.46) included zero. The measured difference is within noise, so the simpler no-weather production configuration is retained.

## Reliability and planning uncertainty

Validation daily MAE was 57.97 rentals for 13 unusual days versus 35.18 for 15 ordinary days, 64.8% higher on unusual days. Planning-band coverage was 84.48% overall, 89.74% on unusual days, and 79.89% on ordinary days, using 670 observed validation hours. The corresponding half-widths are 156.26 and 56.36 rentals. Coverage is measured evidence, not a promise of future performance. The interface says tomorrow's weather is unknown.

The November 6, 2012 forecast is flagged Medium because the same weekday a week earlier was unusually quiet: October 30 had 1,096 observed rentals, 23.4% of the 4,687-rental Tuesday training baseline. October 29 and 30 are excluded from the eight-day Tuesday reference, which ends October 23. Forecast-time signals on October 29 and 30 also showed unusually low recent demand, so those dates were Medium reliability; their own prior-week weekday signals were not abnormally low.

## Explanations and operator use

The selected model's day summary compares the forecast with its mean output on the previous eight eligible non-holiday days of the same weekday, excluding dates flagged as abnormal. Peak-hour descriptions first compare with that day's average hour, then with the model's typical same-weekday hour. They show only cited reasons of at least 15 rentals and round rental amounts to tens. Their grouped effects are checked for additivity, and the short caveat makes clear they are not proven causes.

Seasonal Profile and SARIMAX receive separate descriptions tied to their actual forecasting mechanisms. Seasonal Profile does not account for holidays or weather; SARIMAX uses calendar regressors and Fourier terms but no weather. The recommendation merges adjacent forecast peaks into rebalancing windows, adds extra buffer when needed, and calls for a 7 AM re-check on unusual days.

## Dashboard and reproducibility

The Streamlit dashboard has Forecast, Compare, and Audit views with Clean and Glass appearances. Its overview prioritizes tomorrow's total, comparison with a typical weekday, the busiest hour, confidence, the hourly plan, and a concise operator recommendation. Detailed reliability and audit evidence remains available below the main summary.

Reproduce the automated checks from the project root:

```powershell
venv\Scripts\python.exe -m pytest -q
venv\Scripts\python.exe scripts\verify_submission.py
```

See [README.md](README.md) for setup, artifact locations, screenshots, and the scooter asset attribution.
