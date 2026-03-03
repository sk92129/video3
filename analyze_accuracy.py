#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""
Evaluate model accuracy against actual 2025 weather observations.

Uses:
- Trained model artifact: miami_weather_models.joblib
- Actual weather CSV: miami_weather_2020_2025_noaa_daily.csv

Outputs:
- accuracy_report_2025.md
- accuracy_predictions_2025.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
from pathlib import Path
from typing import Dict, List

joblib = importlib.import_module("joblib")
np = importlib.import_module("numpy")
pd = importlib.import_module("pandas")
metrics = importlib.import_module("sklearn.metrics")

mean_absolute_error = metrics.mean_absolute_error
mean_squared_error = metrics.mean_squared_error
r2_score = metrics.r2_score
accuracy_score = metrics.accuracy_score
precision_score = metrics.precision_score
recall_score = metrics.recall_score
f1_score = metrics.f1_score
brier_score_loss = metrics.brier_score_loss

DEFAULT_MODEL = "miami_weather_models.joblib"
DEFAULT_CSV = "miami_weather_2020_2025_noaa_daily.csv"
DEFAULT_REPORT = "accuracy_report_2025.md"
DEFAULT_PREDICTIONS_CSV = "accuracy_predictions_2025.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze model accuracy for 2025 dates.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to trained joblib model")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to actual weather CSV")
    parser.add_argument("--year", type=int, default=None, help="Single year to evaluate")
    parser.add_argument("--start-year", type=int, default=None, help="Start year (inclusive)")
    parser.add_argument("--end-year", type=int, default=None, help="End year (inclusive)")
    parser.add_argument("--report-out", default=DEFAULT_REPORT, help="Markdown report path")
    parser.add_argument(
        "--predictions-out",
        default=DEFAULT_PREDICTIONS_CSV,
        help="CSV with per-date predictions vs actuals",
    )
    return parser.parse_args()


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


def load_eval_dataframe(csv_path: Path, year: int) -> "pd.DataFrame":
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["dayofyear"] / 365.25)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["hurricane_watch_numeric"] = (df["hurricane_watch_proxy"] == "YES").astype(int)

    numeric_cols = [
        "avg_temperature_c",
        "avg_relative_humidity_pct",
        "rain_level_mm",
        "avg_wind_speed_mps",
        "avg_wind_direction_deg",
        "avg_wind_speed_mph",
        "rain_likelihood_pct",
        "distance_from_hurricane_km",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["year"] == year].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_eval_dataframe_range(csv_path: Path, start_year: int, end_year: int) -> "pd.DataFrame":
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["dayofyear"] / 365.25)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["hurricane_watch_numeric"] = (df["hurricane_watch_proxy"] == "YES").astype(int)

    numeric_cols = [
        "avg_temperature_c",
        "avg_relative_humidity_pct",
        "rain_level_mm",
        "avg_wind_speed_mps",
        "avg_wind_direction_deg",
        "avg_wind_speed_mph",
        "rain_likelihood_pct",
        "distance_from_hurricane_km",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


def regression_metrics(y_true: "pd.Series", y_pred: "np.ndarray") -> Dict[str, float]:
    return {
        "count": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_date_driven_model(df_2025: "pd.DataFrame", payload: dict) -> tuple[dict, "pd.DataFrame"]:
    art = payload["date_weather_model"]
    feature_cols: List[str] = art["feature_cols"]
    target_cols: List[str] = art["target_cols"]
    target_models = art["target_models"]
    hurricane_model = art["hurricane_probability_model"]

    eval_rows = []
    for _, row in df_2025.iterrows():
        d = row["date"].date()
        feats = date_to_feature_row(d)
        X = pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)

        pred = {t: float(target_models[t].predict(X)[0]) for t in target_cols}
        pred_prob = float(hurricane_model.predict_proba(X)[0][1])
        eval_rows.append(
            {
                "date": d.isoformat(),
                "actual_temperature_c": row.get("avg_temperature_c"),
                "pred_temperature_c": pred["avg_temperature_c"],
                "actual_humidity_pct": row.get("avg_relative_humidity_pct"),
                "pred_humidity_pct": pred["avg_relative_humidity_pct"],
                "actual_rain_mm": row.get("rain_level_mm"),
                "pred_rain_mm": max(0.0, pred["rain_level_mm"]),
                "actual_wind_speed_mps": row.get("avg_wind_speed_mps"),
                "pred_wind_speed_mps": max(0.0, pred["avg_wind_speed_mps"]),
                "actual_wind_direction_deg": row.get("avg_wind_direction_deg"),
                "pred_wind_direction_deg": (pred["avg_wind_direction_deg"] + 360.0) % 360.0,
                "actual_hurricane_watch": int(row.get("hurricane_watch_numeric", 0)),
                "pred_hurricane_probability": pred_prob,
                "pred_hurricane_watch_label_0_5": int(pred_prob >= 0.5),
            }
        )

    pred_df = pd.DataFrame(eval_rows)
    valid = pred_df.dropna(
        subset=[
            "actual_temperature_c",
            "actual_humidity_pct",
            "actual_rain_mm",
            "actual_wind_speed_mps",
            "actual_wind_direction_deg",
        ]
    )

    metrics_out = {
        "temperature_c": regression_metrics(valid["actual_temperature_c"], valid["pred_temperature_c"]),
        "humidity_pct": regression_metrics(valid["actual_humidity_pct"], valid["pred_humidity_pct"]),
        "rain_mm": regression_metrics(valid["actual_rain_mm"], valid["pred_rain_mm"]),
        "wind_speed_mps": regression_metrics(valid["actual_wind_speed_mps"], valid["pred_wind_speed_mps"]),
        "wind_direction_deg": regression_metrics(
            valid["actual_wind_direction_deg"], valid["pred_wind_direction_deg"]
        ),
    }

    h_valid = pred_df.dropna(subset=["actual_hurricane_watch", "pred_hurricane_probability"])
    if len(h_valid) > 0:
        y_true = h_valid["actual_hurricane_watch"].astype(int)
        y_prob = h_valid["pred_hurricane_probability"].astype(float)
        y_hat = h_valid["pred_hurricane_watch_label_0_5"].astype(int)
        metrics_out["hurricane"] = {
            "count": int(len(h_valid)),
            "accuracy_at_0_5": float(accuracy_score(y_true, y_hat)),
            "precision_at_0_5": float(precision_score(y_true, y_hat, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_true, y_hat, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_true, y_hat, zero_division=0)),
            "brier_score": float(brier_score_loss(y_true, y_prob)),
            "actual_positive_days": int(y_true.sum()),
        }
    else:
        metrics_out["hurricane"] = {"count": 0}

    return metrics_out, pred_df


def evaluate_rain_hurricane_regression(df_2025: "pd.DataFrame", payload: dict) -> dict:
    art = payload["rain_hurricane_regression"]
    feature_cols: List[str] = art["feature_cols"]
    target_cols: List[str] = art["target_cols"]
    model = art["model"]

    needed = feature_cols + target_cols
    eval_df = df_2025.dropna(subset=needed).copy()
    if len(eval_df) == 0:
        return {"count": 0}

    X = eval_df[feature_cols]
    y = eval_df[target_cols]
    pred = model.predict(X)

    return {
        "count": int(len(eval_df)),
        "rain_mm": regression_metrics(y["rain_level_mm"], pred[:, 0]),
        "hurricane_numeric": regression_metrics(y["hurricane_watch_numeric"], pred[:, 1]),
    }


def write_report(
    report_path: Path,
    period_label: str,
    date_metrics: dict,
    rain_hu_metrics: dict,
    total_rows: int,
    prediction_csv_path: Path,
) -> None:
    lines = [
        f"# Weather Model Accuracy Report ({period_label})",
        "",
        f"- Total rows in evaluation year: **{total_rows}**",
        f"- Predictions output CSV: `{prediction_csv_path}`",
        "",
        "## Date-Driven Prediction Model (User enters date)",
        "",
        "### Regression metrics (actual vs predicted)",
        "",
        "| Metric | Count | MAE | RMSE | R2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["temperature_c", "humidity_pct", "rain_mm", "wind_speed_mps", "wind_direction_deg"]:
        m = date_metrics[name]
        lines.append(
            f"| {name} | {m['count']} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} |"
        )

    h = date_metrics["hurricane"]
    lines += [
        "",
        "### Hurricane probability/classification metrics",
        "",
        f"- Count: **{h.get('count', 0)}**",
        f"- Actual hurricane-watch positive days: **{h.get('actual_positive_days', 0)}**",
    ]
    if h.get("count", 0) > 0:
        lines += [
            f"- Accuracy @ 0.5 threshold: **{h['accuracy_at_0_5']:.4f}**",
            f"- Precision @ 0.5: **{h['precision_at_0_5']:.4f}**",
            f"- Recall @ 0.5: **{h['recall_at_0_5']:.4f}**",
            f"- F1 @ 0.5: **{h['f1_at_0_5']:.4f}**",
            f"- Brier score (probability calibration): **{h['brier_score']:.4f}**",
        ]

    lines += [
        "",
        "## Rain/Hurricane Regression Model (uses actual same-day weather features as inputs)",
        "",
    ]
    if rain_hu_metrics.get("count", 0) == 0:
        lines.append("- No rows available for this model evaluation in the selected year.")
    else:
        r = rain_hu_metrics["rain_mm"]
        hu = rain_hu_metrics["hurricane_numeric"]
        lines += [
            f"- Rows evaluated: **{rain_hu_metrics['count']}**",
            f"- Rain level mm: MAE={r['mae']:.4f}, RMSE={r['rmse']:.4f}, R2={r['r2']:.4f}",
            f"- Hurricane numeric: MAE={hu['mae']:.4f}, RMSE={hu['rmse']:.4f}, R2={hu['r2']:.4f}",
        ]

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    csv_path = Path(args.csv)
    report_path = Path(args.report_out)
    pred_out_path = Path(args.predictions_out)

    payload = joblib.load(model_path)

    if args.start_year is not None or args.end_year is not None:
        if args.start_year is None or args.end_year is None:
            raise SystemExit("Provide both --start-year and --end-year.")
        if args.start_year > args.end_year:
            raise SystemExit("--start-year must be <= --end-year.")
        df_eval = load_eval_dataframe_range(csv_path, args.start_year, args.end_year)
        period_label = f"{args.start_year}-{args.end_year}"
    else:
        year = args.year if args.year is not None else 2025
        df_eval = load_eval_dataframe(csv_path, year)
        period_label = str(year)

    date_metrics, pred_df = evaluate_date_driven_model(df_eval, payload)
    rain_hu_metrics = evaluate_rain_hurricane_regression(df_eval, payload)

    pred_df.to_csv(pred_out_path, index=False)
    write_report(
        report_path=report_path,
        period_label=period_label,
        date_metrics=date_metrics,
        rain_hu_metrics=rain_hu_metrics,
        total_rows=len(df_eval),
        prediction_csv_path=pred_out_path,
    )

    print(f"Wrote predictions: {pred_out_path}")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
