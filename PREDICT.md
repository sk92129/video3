## Prediction Setup and Usage

### 1) Create local environment with uv

```bash
uv venv .venv
```

### 2) Install dependencies

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` includes:

- `joblib`
- `numpy`
- `pandas`
- `scikit-learn`

### 3) Train the model

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python predict_weather.py train \
  --csv miami_weather_2020_2025_noaa_daily.csv \
  --model-out miami_weather_models.joblib
```

### 4) Predict weather for any date

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python predict_weather.py predict \
  --date YYYY-MM-DD \
  --model miami_weather_models.joblib
```

Example:

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python predict_weather.py predict \
  --date 2026-08-15 \
  --model miami_weather_models.joblib
```

### Outputs returned by prediction

- Predicted temperature (C)
- Predicted humidity (%)
- Predicted rain level (mm)
- Predicted wind speed (m/s)
- Predicted wind direction (degrees)
- Predicted hurricane probability (0 to 1)
