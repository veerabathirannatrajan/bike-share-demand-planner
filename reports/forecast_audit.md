# Forecast audit

## Leakage audit

The forecast features are constructed by `src/forecasting.py`. For target day `D`, history is filtered to timestamps before `D`; target-day counts never enter its lag or rolling features. The operational models exclude `cnt`, `casual`, `registered`, and weather measurements. A separate Oracle weather comparison is intentionally diagnostic, uses target-day observed weather, and is flagged unusable, leakage-unsafe, and unselectable.

The chronological boundaries are fixed: training 2011-01-01 through 2012-11-05, validation 2012-11-06 through 2012-12-03, and test 2012-12-04 through 2012-12-31. The final model is fit on labels available before the test period. Future poisoning verifies that future counts and weather cannot affect operational forecast inputs.

## Coverage audit

The final test period is a calendar window, not just the rows present in the source data. The pipeline emits 28 x 24 = 672 forecast rows. `actual_available` identifies source rows that exist. Missing actual timestamps remain unknown and do not contribute to accuracy metrics; the artifacts contain 670 observed test hours.

## Reliability and unusual-date check

Validation daily MAE is 57.97 rentals on 13 unusual days and 35.18 on 15 ordinary days (64.8% higher on unusual days). Planning-band coverage is 84.48% overall, 89.74% unusual, and 79.89% ordinary, over 670 observed hours. The validation-calibrated half-width is 156.26 rentals on unusual days and 56.36 on ordinary days.

For October 29 and 30, the latest complete demand day known at forecast time was unusually low, so both receive Medium reliability; their same weekdays one week earlier were not abnormally low. Before the November 6 forecast, October 30's observed demand of 1,096 rentals was only 23.4% of the 4,687-rental Tuesday training baseline. November 6 is therefore Medium reliability. October 29 and 30 are excluded from the eight-Tuesday reference, which ends October 23.

## Model comparison and tuning audit

The rolling comparison includes CatBoost, Seasonal Profile, same hour last week, Ridge, SARIMAX, and a clearly marked Oracle weather diagnostic. Production CatBoost remains fixed at full history, all lags, no weather, depth 8, and 900 iterations. One-factor validation trials cover training-window lengths, lag sets, weather modes, depth, and iterations. Paired bootstrap intervals over daily validation MAE mark whether trial differences are within observed noise. Test scores do not participate in selection or tuning.

## Explanation audit

CatBoost operator text uses grouped SHAP effects, with cited reasons limited to effects of at least 15 rentals. The typical-day reference is the model's average output over the previous eight available non-holiday days of the same weekday. Grouped attributions explain raw model output before operational nonnegative clipping; this distinction matters for very low night predictions. Attributions are directional, not causal.

Seasonal Profile is explained as the average of the previous four same-hour weeks and does not model holidays or weather. SARIMAX is described using its weekly/daily Fourier and calendar-regression mechanism; it does not use weather or provide CatBoost-style named feature attributions. Group counterfactuals re-predict after replacing one group with comparable reference values, so their magnitude can differ from the claimed effect when factors interact.

## Operational caveat

When an actual hour is missing, its prior forecast is used in the next day's history to keep the rolling process defined. This is an explicit imputation policy, not a claim that missing demand was observed. Tomorrow's weather is unknown; operational forecasts do not rely on target-day weather.
