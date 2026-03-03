# Weather Model Accuracy Report (2020-2024)

- Total rows in evaluation year: **1827**
- Predictions output CSV: `accuracy_predictions_2020_2024.csv`

## Date-Driven Prediction Model (User enters date)

### Regression metrics (actual vs predicted)

| Metric | Count | MAE | RMSE | R2 |
|---|---:|---:|---:|---:|
| temperature_c | 1827 | 1.5945 | 2.1441 | 0.6194 |
| humidity_pct | 1827 | 6.4234 | 8.1605 | 0.0653 |
| rain_mm | 1827 | 35.0306 | 65.8287 | 0.0419 |
| wind_speed_mps | 1827 | 1.0812 | 1.3705 | 0.0479 |
| wind_direction_deg | 1827 | 68.4679 | 86.6819 | 0.0328 |

### Hurricane probability/classification metrics

- Count: **1827**
- Actual hurricane-watch positive days: **19**
- Accuracy @ 0.5 threshold: **0.6995**
- Precision @ 0.5: **0.0318**
- Recall @ 0.5: **0.9474**
- F1 @ 0.5: **0.0615**
- Brier score (probability calibration): **0.1879**

## Rain/Hurricane Regression Model (uses actual same-day weather features as inputs)

- Rows evaluated: **180**
- Rain level mm: MAE=27.8814, RMSE=43.6881, R2=0.6153
- Hurricane numeric: MAE=0.1661, RMSE=0.2181, R2=0.4963
