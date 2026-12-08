# Demo video script

Target length: 3-5 minutes. Use the Clean dashboard at 1920x1080. All displayed values below come from the checked-in forecast and comparison artifacts; hourly totals use observed hours only.

The best model uses no weather measurements, and the simple baseline also uses no weather measurements. Weather appears only in the reliability check as the latest observation before the forecast; no same-day or future weather is used.

## 1. Normal day: December 11, CatBoost

Start on Forecast with Final test period and Best model (CatBoost). Set the date to December 11, 2012. Point out the expected total of about 4,820 rentals versus 5,501 actual rentals, the predicted 5 PM peak versus the actual 8 AM peak, and the reliability badge. Show the hourly planning band and compact peak cards. Read the day summary's typical-day reference and its plain-language reasons. Remind viewers once that these are model signals, not proven causes.

## 2. Holiday: December 25

Keep CatBoost selected and change the date to December 25. The holiday-season flag is known in advance and the reliability is Low. The forecast total is about 2,090 over the 23 observed hours, versus 1,013 actual rentals; the forecast's busiest hour is 8 AM and the actual peak is 2 PM. Show the earlier-holiday evidence (eight complete out-of-sample days: 19.5% average absolute daily error, +8.6% signed daily bias, and +40.6% peak-hour bias). The recommendation uses smaller, later top-ups, an extra buffer, and a 7 AM re-check.

Open **After the fact (uses hindsight, not part of the forecast)**. This is the only dashboard section that reports the day's actual weather. Explain that this review uses hindsight and does not feed the forecast.

## 3. Switch to the simple baseline

Without changing the date, switch to Simple baseline (Seasonal Profile). Its forecast is about 5,402 rentals versus the same 1,013 actual rentals. Show that the total, final-period average-miss card, and explanation all change. Its explanation is faithful to the mechanism: it averages the previous four same-hour observations and ignores holidays, weather, and trends.

## 4. Bad-weather example: December 21

Switch back to CatBoost and set December 21. The forecast is about 4,275 rentals versus 3,623 actual; both the forecast and actual busiest hour are 8 AM. Open the after-the-fact review for the recorded weather mix (14 mist/cloudy hours, four light rain/snow hours, and six clear/partly cloudy hours). Reiterate that actual weather is hindsight, not a forecast-time input.

## 5. Compare and Explanation check

Open Compare. CatBoost's final-test MAE/RMSE/WAPE are 43.73/70.07/27.22%, compared with 67.82/117.64/42.21% for Seasonal Profile. It was chosen using practice MAE (45.81), and its 28-day runtime was 6.87 seconds, well within the 10-minute limit. The Oracle weather row is marked unusable: it had practice MAE 47.92 versus CatBoost 45.81, but final-test MAE 35.94 versus 43.73. The practice period had 23 light rain/snow hours, compared with 69 in the final-check period, which had more extreme weather.

Open Explanation check. Show that its date follows the sidebar, cited reasons are re-predicted, and all cited inputs are also changed together to compare with the reference. Demonstrate the top-reason deletion comparison with a randomly selected group. Click **Run future-data safety check** and show the green PASS result and the list of inputs available before the forecast.

## Closing

End by noting that the production models do not use same-day or future weather, the Oracle is diagnostic only, and the final test remains untouched by tuning. The fresh-environment setup, tests, and artifact verifier are documented in [README.md](../README.md).
