# Four-minute demo script

Use the running app at readable screen resolution. The Forecast, Compare, and Explanation check tabs and all model labels below match the app. Figures are from the checked-in forecast artifacts; totals compare the 24 predicted hours with available actual hours.

**Leakage statement:** The best model and simple baseline use no weather measurements. Weather appears only in the reliability check as the latest observation before the forecast. No same-day or future weather is used. Actual same-day weather appears only in the collapsed after-the-fact review.

## 0:00-0:45 — Forecast tab: normal day, December 11, 2012

Choose Final test period and Best model (CatBoost). Show the forecast-at-a-glance cards, hourly chart, planning range, busiest hours, and plain-language reasons. The predicted daily total is about 4,820 rentals versus 5,501 actual; the predicted busiest hour is 5 PM, while the actual busiest hour is 8 AM. Explain that listed drivers are model signals, not proven causes.

## 0:45-1:25 — Holiday, December 25, 2012

Keep CatBoost and select December 25. Point out the known holiday-season flag and Low reliability. The predicted total is about 2,088 rentals versus 1,013 actual over the 23 observed hours; the predicted peak is 8 AM and actual peak is 2 PM. Show the earlier-holiday evidence: 8 out-of-sample holiday dates, 19.5% average absolute daily-total error, +8.6% signed total bias, and +40.6% peak-hour bias. Describe the smaller, later top-ups, extra buffer, and 7 AM re-check.

Open **After the fact (uses hindsight, not part of the forecast)**. This is the only section that shows actual same-day weather.

## 1:25-1:50 — Switch to the simple baseline

Without changing the date, select Simple baseline (Seasonal Profile). Its predicted total is about 5,402 rentals versus the same actual total. Show that the forecast, error cards, and explanation change. Explain that it averages the previous four same-hour observations and ignores holidays, weather, and trends.

## 1:50-2:25 — Weather example, December 21, 2012

Switch back to CatBoost and select December 21. The predicted total is about 4,275 rentals versus 3,623 actual; both predicted and actual busiest hours are 8 AM. Open the after-the-fact review to see the recorded weather mix: 6 clear hours, 14 mist/cloudy hours, and 4 light rain/snow hours. Emphasize that this weather is hindsight.

## 2:25-2:45 — Weather-miss example, December 4, 2012

Select December 4. The predicted total is about 5,161 rentals versus 6,606 actual. Use the reliability explanation and the after-the-fact review to discuss the miss without implying same-day weather was available to the forecast.

## 2:45-3:25 — Compare tab

CatBoost's final-test MAE/RMSE are 43.73/70.07 rentals per hour; Seasonal Profile is 67.82/117.64. CatBoost was selected on validation MAE (45.81) and took 6.87 seconds for the 28-day forecast. Point out LightGBM as comparison-only. Assumed-weather rows are hypothetical and not selectable because the dataset has no real 2012 forecasts; the predeclared 2x scenario did not beat CatBoost beyond validation noise. Oracle weather is not usable because it consumes future weather.

## 3:25-4:00 — Explanation check and close

Show the exact-additivity result, a cited-reason what-if, the all-reasons and deletion checks, and the live future-data safety check. Mention that individual what-ifs can differ from changing all reasons together because factors interact. Show the green PASS result for the selected model; switch to the baseline if time permits and show its PASS too.

Close by restating the forecast-time weather policy and that final-test results were report-only. Setup and verification commands are in [README.md](../README.md).
