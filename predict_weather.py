#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""
Train and run weather prediction models from miami_weather_2020_2025_noaa_daily.csv.

Models built:
1) Rain/Hurricane regression model (Linear Regression):
   - Outputs: rain_level_mm, hurricane_watch_numeric (0/1)
   - Inputs: all other available weather/date features
2) Date-driven weather prediction model:
   - Input: any date
   - Outputs: predicted temperature, humidity, rain, wind, hurricane probability
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import math
from pathlib import Path
from typing import Dict, List

joblib = importlib.import_module("joblib")
np = importlib.import_module("numpy")
pd = importlib.import_module("pandas")
linear_model = importlib.import_module("sklearn.linear_model")
model_selection = importlib.import_module("sklearn.model_selection")
metrics = importlib.import_module("sklearn.metrics")
multioutput = importlib.import_module("sklearn.multioutput")

Ridge = linear_model.Ridge
LogisticRegression = linear_model.LogisticRegression
train_test_split = model_selection.train_test_split
mean_absolute_error = metrics.mean_absolute_error
r2_score = metrics.r2_score
accuracy_score = metrics.accuracy_score
MultiOutputRegressor = multioutput.MultiOutputRegressor

DEFAULT_DATASET = "miami_weather_2020_2025_noaa_daily.csv"
DEFAULT_MODEL_FILE = "miami_weather_models.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and run Miami weather models.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="Train models from CSV")
    train_cmd.add_argument("--csv", default=DEFAULT_DATASET, help="Input weather CSV")
    train_cmd.add_argument("--model-out", default=DEFAULT_MODEL_FILE, help="Saved model path")
    train_cmd.add_argument("--seed", type=int, default=42, help="Random seed")

    predict_cmd = sub.add_parser("predict", help="Predict weather for a date")
    predict_cmd.add_argument("--date", required=True, help="Date in YYYY-MM-DD")
    predict_cmd.add_argument("--model", default=DEFAULT_MODEL_FILE, help="Saved model path")

    return parser.parse_args()


def load_dataframe(csv_path: Path) -> "pd.DataFrame":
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

    num_cols = [
        "avg_temperature_c",
        "avg_relative_humidity_pct",
        "avg_wind_direction_deg",
        "avg_wind_speed_mps",
        "avg_wind_speed_mph",
        "rain_likelihood_pct",
        "rain_level_mm",
        "distance_from_hurricane_km",
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def date_to_feature_row(d: dt.date) -> Dict[str, float]:
    doy = float(d.timetuple().tm_yday)
    month = float(d.month)
    return {
        "year": float(d.year),
        "month": month,
        "day": float(d.day),
        "dayofweek": float(d.weekday()),
        "dayofyear": doy,
        "doy_sin": math.sin(2 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2 * math.pi * doy / 365.25),
        "month_sin": math.sin(2 * math.pi * month / 12.0),
        "month_cos": math.cos(2 * math.pi * month / 12.0),
    }


def train_models(csv_path: Path, model_out: Path, seed: int) -> None:
    df = load_dataframe(csv_path)

    rain_hu_feature_cols = [
        "avg_temperature_c",
        "avg_relative_humidity_pct",
        "avg_wind_direction_deg",
        "avg_wind_speed_mps",
        "avg_wind_speed_mph",
        "rain_likelihood_pct",
        "distance_from_hurricane_km",
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    rain_hu_target_cols = ["rain_level_mm", "hurricane_watch_numeric"]
    rh_df = df.dropna(subset=rain_hu_feature_cols + rain_hu_target_cols).copy()
    X_rh = rh_df[rain_hu_feature_cols]
    y_rh = rh_df[rain_hu_target_cols]
    Xrh_train, Xrh_test, yrh_train, yrh_test = train_test_split(
        X_rh, y_rh, test_size=0.2, random_state=seed
    )
    rain_hu_model = MultiOutputRegressor(Ridge(alpha=1.0))
    rain_hu_model.fit(Xrh_train, yrh_train)
    yrh_pred = rain_hu_model.predict(Xrh_test)
    rain_metrics = {
        "rows_used": int(len(rh_df)),
        "mae": float(mean_absolute_error(yrh_test["rain_level_mm"], yrh_pred[:, 0])),
        "r2": float(r2_score(yrh_test["rain_level_mm"], yrh_pred[:, 0])),
    }
    hu_signal_metrics = {
        "rows_used": int(len(rh_df)),
        "mae": float(mean_absolute_error(yrh_test["hurricane_watch_numeric"], yrh_pred[:, 1])),
        "r2": float(r2_score(yrh_test["hurricane_watch_numeric"], yrh_pred[:, 1])),
    }

    date_feature_cols = [
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "doy_sin",
        "doy_cos",
        "month_sin",
        "month_cos",
    ]
    target_cols = [
        "avg_temperature_c",
        "avg_relative_humidity_pct",
        "rain_level_mm",
        "avg_wind_speed_mps",
        "avg_wind_direction_deg",
    ]
    date_models: Dict[str, object] = {}
    date_metrics: Dict[str, Dict[str, float]] = {}
    for t in target_cols:
        t_df = df.dropna(subset=date_feature_cols + [t]).copy()
        Xt = t_df[date_feature_cols]
        yt = t_df[t]
        Xt_train, Xt_test, yt_train, yt_test = train_test_split(
            Xt, yt, test_size=0.2, random_state=seed
        )
        model = Ridge(alpha=1.0)
        model.fit(Xt_train, yt_train)
        pred = model.predict(Xt_test)
        date_models[t] = model
        date_metrics[t] = {
            "rows_used": int(len(t_df)),
            "mae": float(mean_absolute_error(yt_test, pred)),
            "r2": float(r2_score(yt_test, pred)),
        }

    cls_df = df.dropna(subset=date_feature_cols).copy()
    Xc = cls_df[date_feature_cols]
    yc = cls_df["hurricane_watch_numeric"]
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=seed, stratify=yc
    )
    hu_prob_model = LogisticRegression(
        max_iter=500,
        solver="liblinear",
        class_weight="balanced",
        random_state=seed,
    )
    hu_prob_model.fit(Xc_train, yc_train)
    yc_pred = hu_prob_model.predict(Xc_test)
    hu_prob_metrics = {
        "rows_used": int(len(cls_df)),
        "accuracy": float(accuracy_score(yc_test, yc_pred)),
    }

    payload = {
        "trained_at_utc": dt.datetime.utcnow().isoformat() + "Z",
        "source_csv": str(csv_path),
        "rain_hurricane_regression": {
            "feature_cols": rain_hu_feature_cols,
            "target_cols": rain_hu_target_cols,
            "model": rain_hu_model,
        },
        "date_weather_model": {
            "feature_cols": date_feature_cols,
            "target_cols": target_cols,
            "target_models": date_models,
            "hurricane_probability_model": hu_prob_model,
        },
        "metrics": {
            "rain_hurricane_regression": {
                "rain_level_mm": rain_metrics,
                "hurricane_watch_numeric": hu_signal_metrics,
            },
            "date_weather_model": {
                "targets": date_metrics,
                "hurricane_classifier": hu_prob_metrics,
            },
        },
    }
    joblib.dump(payload, model_out)
    print(f"Saved model: {model_out}")
    print(json.dumps(payload["metrics"], indent=2))


def predict_for_date(model_path: Path, date_str: str) -> None:
    try:
        target_date = dt.datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError as exc:
        raise SystemExit(f"Invalid --date '{date_str}'. Use YYYY-MM-DD.") from exc

    payload = joblib.load(model_path)
    art = payload["date_weather_model"]
    feature_cols = art["feature_cols"]
    target_cols = art["target_cols"]
    target_models = art["target_models"]
    hu_prob_model = art["hurricane_probability_model"]

    feature_row = date_to_feature_row(target_date)
    X = pd.DataFrame([[feature_row[c] for c in feature_cols]], columns=feature_cols)
    result: Dict[str, float] = {}
    for t in target_cols:
        result[t] = float(target_models[t].predict(X)[0])
    prob_yes = float(hu_prob_model.predict_proba(X)[0][1])

    print(f"Prediction date: {target_date.isoformat()}")
    print(
        json.dumps(
            {
                "predicted_temperature_c": round(result["avg_temperature_c"], 2),
                "predicted_humidity_pct": round(result["avg_relative_humidity_pct"], 2),
                "predicted_rain_mm": round(max(0.0, result["rain_level_mm"]), 2),
                "predicted_wind_speed_mps": round(max(0.0, result["avg_wind_speed_mps"]), 2),
                "predicted_wind_direction_deg": round(
                    (result["avg_wind_direction_deg"] + 360.0) % 360.0, 2
                ),
                "predicted_hurricane_probability": round(prob_yes, 4),
            },
            indent=2,
        )
    )


def main() -> None:
    args = parse_args()
    if args.command == "train":
        train_models(Path(args.csv), Path(args.model_out), args.seed)
        return
    if args.command == "predict":
        predict_for_date(Path(args.model), args.date)
        return
    raise SystemExit("Unknown command.")


if __name__ == "__main__":
    main()
