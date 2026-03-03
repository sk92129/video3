## Weather Service API Guide

`service.py` exposes a REST API with two main endpoints:

- `POST /api/predict` -> predicts weather for a given date
- `GET /api/accuracy` -> returns model accuracy reports in JSON

---

## 1) Start the service

### Activate the uv virtual environment

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Windows (cmd):

```cmd
.venv\Scripts\activate.bat
```

After activation, your shell prompt usually shows `(.venv)`.

To deactivate later:

```bash
deactivate
```

### Run the service

From the project directory:

```bash
.venv/bin/python service.py
```

Default:

- Host: `0.0.0.0`
- Port: `8000`

Optional environment variables:

- `HOST`
- `PORT`
- `MODEL_PATH`
- `ACCURACY_2025_PATH`
- `ACCURACY_2020_2024_PATH`
- `ACCURACY_SUMMARY_PATH`

---

## 2) API: Predict Weather

### Endpoint

- Method: `POST`
- URL: `/api/predict`
- Content-Type: `application/json`

### Request body

```json
{
  "date": "YYYY-mm-dd"
}
```

Example:

```json
{
  "date": "2025-08-15"
}
```

### Success response (`200`)

```json
{
  "ok": true,
  "prediction": {
    "date": "2025-08-15",
    "predicted_temperature_c": 29.19,
    "predicted_humidity_pct": 75.01,
    "predicted_rain_mm": 41.0,
    "predicted_wind_speed_mps": 2.93,
    "predicted_wind_direction_deg": 127.01,
    "predicted_hurricane_probability": 0.6478
  }
}
```

### Error response (`400`)

```json
{
  "ok": false,
  "error": "Invalid date format. Use YYYY-mm-dd."
}
```

---

## 3) API: Accuracy Report

### Endpoint

- Method: `GET`
- URL: `/api/accuracy`

### Success response (`200`)

Returns:

- `accuracy_summary_markdown` from `ACCURACY.md`
- Parsed + raw report payloads from:
  - `accuracy_report_2025.md`
  - `accuracy_report_2020_2024.md`

Response shape:

```json
{
  "ok": true,
  "accuracy_summary_markdown": "...",
  "reports": {
    "report_2025": {
      "path": "accuracy_report_2025.md",
      "exists": true,
      "parsed": {
        "title": "...",
        "regression_metrics": {},
        "hurricane_metrics": {},
        "rain_hurricane_regression": {}
      },
      "raw_markdown": "..."
    },
    "report_2020_2024": {
      "path": "accuracy_report_2020_2024.md",
      "exists": true,
      "parsed": {
        "title": "...",
        "regression_metrics": {},
        "hurricane_metrics": {},
        "rain_hurricane_regression": {}
      },
      "raw_markdown": "..."
    }
  }
}
```

---

## 4) Health Check

- Method: `GET`
- URL: `/health`

Response:

```json
{
  "ok": true
}
```

---

## 5) Example curl commands

Predict:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"date":"2025-08-15"}'
```

Accuracy:

```bash
curl http://localhost:8000/api/accuracy
```
