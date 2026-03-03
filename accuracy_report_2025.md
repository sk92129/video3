# Weather Model Accuracy Report (2025)

- Total rows in evaluation year: **365**
- Predictions output CSV: `accuracy_predictions_2025.csv`

## Date-Driven Prediction Model (User enters date)

### Regression metrics (actual vs predicted)

| Metric | Count | MAE | RMSE | R2 |
|---|---:|---:|---:|---:|
| temperature_c | 239 | 1.4314 | 2.0325 | 0.7223 |
| humidity_pct | 239 | 5.9510 | 7.7582 | 0.0702 |
| rain_mm | 239 | 26.0162 | 46.4738 | 0.0506 |
| wind_speed_mps | 239 | 0.9258 | 1.1708 | 0.1642 |
| wind_direction_deg | 239 | 59.1637 | 80.2266 | 0.0480 |

### Hurricane probability/classification metrics

- Count: **365**
- Actual hurricane-watch positive days: **0**
- Accuracy @ 0.5 threshold: **0.6932**
- Precision @ 0.5: **0.0000**
- Recall @ 0.5: **0.0000**
- F1 @ 0.5: **0.0000**
- Brier score (probability calibration): **0.1898**

## Rain/Hurricane Regression Model (uses actual same-day weather features as inputs)

- No rows available for this model evaluation in the selected year.
