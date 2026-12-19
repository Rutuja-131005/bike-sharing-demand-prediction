"""Zero-dependency pure-Python inference engine for Bike Sharing Demand Prediction."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
LIGHT_MODEL_PATH = Path(__file__).resolve().parent / "model_trees.json"

REQUIRED_COLUMNS = [
    "Date",
    "Hour",
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "Seasons",
    "Holiday",
    "Functioning Day",
]


def load_light_model(model_path: Path = LIGHT_MODEL_PATH) -> dict[str, Any]:
    """Load exported tree ensemble JSON parameters."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Lightweight model not found at '{model_path}'. Run 'python train_model.py' first."
        )
    return json.loads(model_path.read_text(encoding="utf-8"))


def parse_date_str(value: str) -> dt.date:
    """Parse DD/MM/YYYY or ISO YYYY-MM-DD date string."""
    text = str(value).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported Date format: {value!r}. Expected DD/MM/YYYY or YYYY-MM-DD.")


def classify_demand_level(predicted_count: float) -> tuple[str, str]:
    """Return operational demand tier and fleet rebalancing guidance."""
    if predicted_count < 250:
        return "Low Demand", "Minimal rebalancing needed; ideal window for fleet maintenance."
    if predicted_count < 750:
        return "Moderate Demand", "Standard station distribution sufficient across docks."
    if predicted_count < 1400:
        return "High Demand", "Pre-stage additional bikes near transit hubs and offices."
    return "Peak Surge", "Dispatch rebalancing vans immediately to prevent empty stations."


def _encode_row(row: dict[str, Any], model: dict[str, Any]) -> list[float]:
    """Compute engineered features, standardize numerics, and append one-hot flags."""
    parsed = parse_date_str(row["Date"])
    hour = float(row["Hour"])
    month = float(parsed.month)
    day_of_week = float(parsed.weekday())
    is_weekend = 1.0 if day_of_week >= 5.0 else 0.0
    hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
    hour_cos = math.cos(2.0 * math.pi * hour / 24.0)

    engineered = {
        "Hour": hour,
        "Temperature(°C)": float(row["Temperature(°C)"]),
        "Humidity(%)": float(row["Humidity(%)"]),
        "Wind speed (m/s)": float(row["Wind speed (m/s)"]),
        "Visibility (10m)": float(row["Visibility (10m)"]),
        "Dew point temperature(°C)": float(row["Dew point temperature(°C)"]),
        "Solar Radiation (MJ/m2)": float(row["Solar Radiation (MJ/m2)"]),
        "Rainfall(mm)": float(row["Rainfall(mm)"]),
        "Snowfall (cm)": float(row["Snowfall (cm)"]),
        "Month": month,
        "DayOfWeek": day_of_week,
        "IsWeekend": is_weekend,
        "HourSin": hour_sin,
        "HourCos": hour_cos,
    }

    means = model["scaler_mean"]
    scales = model["scaler_scale"]
    vec = [
        (engineered[col] - means[idx]) / scales[idx]
        for idx, col in enumerate(model["num_cols"])
    ]

    for col_name, cats in zip(model["cat_cols"], model["ohe_categories"]):
        raw_val = str(row[col_name]).strip()
        for cat in cats:
            vec.append(1.0 if raw_val == cat else 0.0)

    return vec


def predict_row_light(row: dict[str, Any], model: dict[str, Any]) -> float:
    """Predict hourly bike rental count for one input mapping."""
    missing = [c for c in REQUIRED_COLUMNS if c not in row]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    if str(row["Functioning Day"]).strip().lower() == "no":
        return 0.0

    vec = _encode_row(row, model)
    pred = float(model["baseline"])
    for tree in model["trees"]:
        idx = 0
        while True:
            is_leaf, val, fidx, thresh, left, right = tree[idx]
            if is_leaf:
                pred += val
                break
            idx = left if vec[fidx] <= thresh else right

    return max(0.0, round(pred, 1))
