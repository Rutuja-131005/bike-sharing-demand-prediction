"""Shared feature engineering and inference utilities for Bike Sharing Demand Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from api.light_predictor import classify_demand_level


ROOT_DIR = Path(__file__).parent
DEFAULT_MODEL_PATH = ROOT_DIR / "outputs" / "bike_demand_model.joblib"

RAW_FEATURE_COLUMNS = [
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

CATEGORICAL_COLUMNS = ["Seasons", "Holiday", "Functioning Day"]


def parse_dates_column(series: pd.Series) -> pd.Series:
    """Parse DD/MM/YYYY or ISO YYYY-MM-DD date strings consistently."""
    try:
        return pd.to_datetime(series, format="%d/%m/%Y")
    except (ValueError, TypeError):
        return pd.to_datetime(series, dayfirst=True, format="mixed")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw Bike Sharing DataFrame into model-ready feature columns."""
    missing = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    parsed_date = parse_dates_column(df["Date"])
    out = df.copy()
    out["Month"] = parsed_date.dt.month
    out["DayOfWeek"] = parsed_date.dt.dayofweek
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    out["HourSin"] = np.sin(2 * np.pi * out["Hour"] / 24.0)
    out["HourCos"] = np.cos(2 * np.pi * out["Hour"] / 24.0)
    return out.drop(columns=["Date"])


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the persisted scikit-learn regression pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run 'python train_model.py' first."
        )
    return joblib.load(model_path)


def predict_dataframe(df: pd.DataFrame, model: Any | None = None) -> np.ndarray:
    """Predict non-negative hourly bike rental counts for a raw input DataFrame."""
    pipe = model if model is not None else load_model()
    features = engineer_features(df)
    if "Rented Bike Count" in features.columns:
        features = features.drop(columns=["Rented Bike Count"])
    preds = np.clip(np.round(pipe.predict(features), 1), 0, None)
    # System closed on non-functioning days (0 rentals across all 295 dataset rows)
    is_closed = df["Functioning Day"].astype(str).str.strip().str.lower() == "no"
    return np.where(is_closed.to_numpy(), 0.0, preds)


def predict_single(
    date: str,
    hour: int,
    temperature_c: float,
    humidity_pct: int,
    wind_speed_ms: float,
    visibility_10m: int,
    dew_point_c: float,
    solar_radiation_mj: float,
    rainfall_mm: float,
    snowfall_cm: float,
    seasons: str,
    holiday: str,
    functioning_day: str,
    model: Any | None = None,
) -> float:
    """Predict hourly bike rentals for one scenario."""
    row = pd.DataFrame(
        [
            {
                "Date": date,
                "Hour": hour,
                "Temperature(°C)": temperature_c,
                "Humidity(%)": humidity_pct,
                "Wind speed (m/s)": wind_speed_ms,
                "Visibility (10m)": visibility_10m,
                "Dew point temperature(°C)": dew_point_c,
                "Solar Radiation (MJ/m2)": solar_radiation_mj,
                "Rainfall(mm)": rainfall_mm,
                "Snowfall (cm)": snowfall_cm,
                "Seasons": seasons,
                "Holiday": holiday,
                "Functioning Day": functioning_day,
            }
        ]
    )
    return float(predict_dataframe(row, model=model)[0])
