#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""
REST service for weather prediction and model accuracy reports.

APIs:
1) POST /api/predict
   Body: { "date": "YYYY-mm-dd" }
   Returns: predicted weather metrics and hurricane probability.

2) GET /api/accuracy
   Returns: accuracy reports in JSON format.
"""

from __future__ import annotations

import datetime as dt
import importlib
import os
import re
from pathlib import Path
from typing import Any, Dict

flask = importlib.import_module("flask")
joblib = importlib.import_module("joblib")
np = importlib.import_module("numpy")
pd = importlib.import_module("pandas")

Flask = flask.Flask
jsonify = flask.jsonify
request = flask.request

MODEL_PATH = Path(os.getenv("MODEL_PATH", "miami_weather_models.joblib"))
ACCURACY_2025_PATH = Path(os.getenv("ACCURACY_2025_PATH", "accuracy_report_2025.md"))
ACCURACY_2020_2024_PATH = Path(
    os.getenv("ACCURACY_2020_2024_PATH", "accuracy_report_2020_2024.md")
)
ACCURACY_SUMMARY_PATH = Path(os.getenv("ACCURACY_SUMMARY_PATH", "ACCURACY.md"))

app = Flask(__name__)
_MODEL_CACHE: Dict[str, Any] = {}


def date_to_feature_row(d: dt.date) -> Dict[str, float]:
    doy = float(d.timetuple().tm_yday)
    month = float(d.month)
    return {
        "year": float(d.year),
        "month": month,
        "day": float(d.day),
        "dayofweek": float(d.weekday()),
        "dayofyear": doy,
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
        "month_sin": np.sin(2.0 * np.pi * month / 12.0),
        "month_cos": np.cos(2.0 * np.pi * month / 12.0),
    }


def load_model() -> dict:
    cache_key = str(MODEL_PATH.resolve())
    if cache_key not in _MODEL_CACHE:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        _MODEL_CACHE[cache_key] = joblib.load(MODEL_PATH)
    return _MODEL_CACHE[cache_key]


def predict_for_date(date_str: str) -> Dict[str, float]:
    try:
        target_date = dt.datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("Invalid date format. Use YYYY-mm-dd.") from exc

    payload = load_model()
    art = payload["date_weather_model"]
    feature_cols = art["feature_cols"]
    target_cols = art["target_cols"]
    target_models = art["target_models"]
    hurricane_model = art["hurricane_probability_model"]

    feats = date_to_feature_row(target_date)
    X = pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)

    result: Dict[str, float] = {}
    for t in target_cols:
        result[t] = float(target_models[t].predict(X)[0])
    hurricane_probability = float(hurricane_model.predict_proba(X)[0][1])

    return {
        "date": target_date.isoformat(),
        "predicted_temperature_c": round(result["avg_temperature_c"], 2),
        "predicted_humidity_pct": round(result["avg_relative_humidity_pct"], 2),
        "predicted_rain_mm": round(max(0.0, result["rain_level_mm"]), 2),
        "predicted_wind_speed_mps": round(max(0.0, result["avg_wind_speed_mps"]), 2),
        "predicted_wind_direction_deg": round(
            (result["avg_wind_direction_deg"] + 360.0) % 360.0, 2
        ),
        "predicted_hurricane_probability": round(hurricane_probability, 4),
    }


def parse_accuracy_report_markdown(md_text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "title": "",
        "regression_metrics": {},
        "hurricane_metrics": {},
        "rain_hurricane_regression": {},
    }
    lines = md_text.splitlines()
    if lines and lines[0].startswith("# "):
        out["title"] = lines[0][2:].strip()

    table_row_re = re.compile(
        r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|$"
    )
    for line in lines:
        m = table_row_re.match(line.strip())
        if not m:
            continue
        metric_name = m.group(1).strip()
        out["regression_metrics"][metric_name] = {
            "count": int(m.group(2)),
            "mae": float(m.group(3)),
            "rmse": float(m.group(4)),
            "r2": float(m.group(5)),
        }

    bullet_patterns = {
        "count": r"- Count:\s+\*\*(\d+)\*\*",
        "actual_positive_days": r"- Actual hurricane-watch positive days:\s+\*\*(\d+)\*\*",
        "accuracy_at_0_5": r"- Accuracy @ 0\.5 threshold:\s+\*\*([-\d.]+)\*\*",
        "precision_at_0_5": r"- Precision @ 0\.5:\s+\*\*([-\d.]+)\*\*",
        "recall_at_0_5": r"- Recall @ 0\.5:\s+\*\*([-\d.]+)\*\*",
        "f1_at_0_5": r"- F1 @ 0\.5:\s+\*\*([-\d.]+)\*\*",
        "brier_score": r"- Brier score \(probability calibration\):\s+\*\*([-\d.]+)\*\*",
    }
    for key, pat in bullet_patterns.items():
        m = re.search(pat, md_text)
        if m:
            value = m.group(1)
            out["hurricane_metrics"][key] = int(value) if value.isdigit() else float(value)

    m_rows = re.search(r"- Rows evaluated:\s+\*\*(\d+)\*\*", md_text)
    if m_rows:
        out["rain_hurricane_regression"]["rows_evaluated"] = int(m_rows.group(1))

    m_rain = re.search(
        r"- Rain level mm:\s+MAE=([-\d.]+),\s+RMSE=([-\d.]+),\s+R2=([-\d.]+)",
        md_text,
    )
    if m_rain:
        out["rain_hurricane_regression"]["rain_mm"] = {
            "mae": float(m_rain.group(1)),
            "rmse": float(m_rain.group(2)),
            "r2": float(m_rain.group(3)),
        }

    m_hu = re.search(
        r"- Hurricane numeric:\s+MAE=([-\d.]+),\s+RMSE=([-\d.]+),\s+R2=([-\d.]+)",
        md_text,
    )
    if m_hu:
        out["rain_hurricane_regression"]["hurricane_numeric"] = {
            "mae": float(m_hu.group(1)),
            "rmse": float(m_hu.group(2)),
            "r2": float(m_hu.group(3)),
        }

    return out


def read_accuracy_payload(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False, "error": "File not found"}
    text = path.read_text(encoding="utf-8")
    return {
        "path": str(path),
        "exists": True,
        "parsed": parse_accuracy_report_markdown(text),
        "raw_markdown": text,
    }


@app.route("/api/predict", methods=["POST"])
def api_predict() -> Any:
    payload = request.get_json(silent=True) or {}
    date_str = payload.get("date")
    if not date_str:
        return jsonify({"error": "Missing required field 'date' in YYYY-mm-dd format."}), 400
    try:
        prediction = predict_for_date(date_str)
        return jsonify({"ok": True, "prediction": prediction})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Prediction failed: {exc}"}), 500


@app.route("/api/accuracy", methods=["GET"])
def api_accuracy() -> Any:
    summary_text = ""
    if ACCURACY_SUMMARY_PATH.exists():
        summary_text = ACCURACY_SUMMARY_PATH.read_text(encoding="utf-8")

    return jsonify(
        {
            "ok": True,
            "accuracy_summary_markdown": summary_text,
            "reports": {
                "report_2025": read_accuracy_payload(ACCURACY_2025_PATH),
                "report_2020_2024": read_accuracy_payload(ACCURACY_2020_2024_PATH),
            },
        }
    )


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"ok": True})


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    app.run(host=host, port=port, debug=False)
