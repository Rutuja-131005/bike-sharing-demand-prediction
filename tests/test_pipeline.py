"""Automated tests for Bike Sharing Demand Prediction pipeline, CLI, and Streamlit UI."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from api.index import app as flask_app, resolve_asset_dir
from api.light_predictor import LIGHT_MODEL_PATH, load_light_model, predict_row_light
from bike_predictor import (
    DEFAULT_MODEL_PATH,
    classify_demand_level,
    engineer_features,
    load_model,
    predict_dataframe,
    predict_single,
)


ROOT = Path(__file__).resolve().parent.parent


def make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Date": "15/06/2018",
                "Hour": 18,
                "Temperature(°C)": 25.0,
                "Humidity(%)": 50,
                "Wind speed (m/s)": 2.1,
                "Visibility (10m)": 1900,
                "Dew point temperature(°C)": 13.8,
                "Solar Radiation (MJ/m2)": 0.9,
                "Rainfall(mm)": 0.0,
                "Snowfall (cm)": 0.0,
                "Seasons": "Summer",
                "Holiday": "No Holiday",
                "Functioning Day": "Yes",
            },
            {
                "Date": "10/01/2018",
                "Hour": 4,
                "Temperature(°C)": -8.0,
                "Humidity(%)": 70,
                "Wind speed (m/s)": 3.0,
                "Visibility (10m)": 1500,
                "Dew point temperature(°C)": -12.5,
                "Solar Radiation (MJ/m2)": 0.0,
                "Rainfall(mm)": 0.0,
                "Snowfall (cm)": 1.0,
                "Seasons": "Winter",
                "Holiday": "No Holiday",
                "Functioning Day": "Yes",
            },
            {
                "Date": "20/05/2018",
                "Hour": 14,
                "Temperature(°C)": 20.0,
                "Humidity(%)": 45,
                "Wind speed (m/s)": 1.5,
                "Visibility (10m)": 2000,
                "Dew point temperature(°C)": 8.0,
                "Solar Radiation (MJ/m2)": 2.1,
                "Rainfall(mm)": 0.0,
                "Snowfall (cm)": 0.0,
                "Seasons": "Spring",
                "Holiday": "No Holiday",
                "Functioning Day": "No",
            },
        ]
    )


def test_engineer_features_schema_and_values() -> None:
    df = make_sample_df()
    out = engineer_features(df)
    assert "Date" not in out.columns
    for col in ["Month", "DayOfWeek", "IsWeekend", "HourSin", "HourCos"]:
        assert col in out.columns
    assert out.loc[0, "Month"] == 6
    assert out.loc[0, "IsWeekend"] == 0  # 2018-06-15 is Friday
    assert out.loc[2, "IsWeekend"] == 1  # 2018-05-20 is Sunday
    assert out.loc[0, "HourSin"] == pytest.approx(-1.0, abs=1e-6)


def test_engineer_features_missing_column_raises() -> None:
    df = make_sample_df().drop(columns=["Hour"])
    with pytest.raises(ValueError, match="Missing required columns"):
        engineer_features(df)


def test_saved_model_predictions_and_ordering() -> None:
    model = load_model(DEFAULT_MODEL_PATH)
    preds = predict_dataframe(make_sample_df(), model=model)
    assert len(preds) == 3
    assert all(p >= 0 for p in preds)
    # Summer 6 PM peak should exceed frigid Winter 4 AM off-peak
    assert preds[0] > preds[1]
    # Non-functioning day should predict near zero
    assert preds[2] < 50


def test_predict_single_and_tier() -> None:
    val = predict_single(
        date="2018-06-15",
        hour=18,
        temperature_c=25.0,
        humidity_pct=50,
        wind_speed_ms=2.1,
        visibility_10m=1900,
        dew_point_c=13.8,
        solar_radiation_mj=0.9,
        rainfall_mm=0.0,
        snowfall_cm=0.0,
        seasons="Summer",
        holiday="No Holiday",
        functioning_day="Yes",
    )
    assert val > 1000
    tier, _ = classify_demand_level(val)
    assert tier in {"High Demand", "Peak Surge"}


def test_cli_single_prediction() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--date", "15/06/2018", "--hour", "18", "--temp", "25"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Predicted Hourly Bike Demand:" in proc.stdout


def test_streamlit_app_renders_without_error() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 2


def test_light_predictor_matches_sklearn_model() -> None:
    df = make_sample_df()
    sk_preds = predict_dataframe(df, model=load_model(DEFAULT_MODEL_PATH))
    light_model = load_light_model(LIGHT_MODEL_PATH)
    light_preds = [predict_row_light(row, light_model) for row in df.to_dict(orient="records")]
    for sk_val, lt_val in zip(sk_preds, light_preds):
        assert lt_val == pytest.approx(float(sk_val), abs=0.2)


def test_flask_web_app_endpoints() -> None:
    client = flask_app.test_client()
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert b"Bike Sharing Demand Prediction" in home_res.data

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health_body = health_res.get_json()
    assert health_body["status"] == "ok"
    assert health_body["trees"] == 300

    metrics_res = client.get("/api/metrics")
    assert metrics_res.status_code == 200
    assert metrics_res.get_json()["best_model"] == "HistGradientBoosting"

    for asset_name in ("model_results.png", "eda_insights.png"):
        assert resolve_asset_dir(asset_name).name == "static"
        asset_res = client.get(f"/assets/{asset_name}")
        assert asset_res.status_code == 200
        assert asset_res.data.startswith(b"\x89PNG")

    assert client.get("/assets/unknown.png").status_code == 404

    sample_df = make_sample_df()
    sample_row = sample_df.iloc[0].to_dict()
    pred_res = client.post("/api/predict", json=sample_row)
    assert pred_res.status_code == 200
    body = pred_res.get_json()
    assert body["prediction"] > 1000
    assert len(body["hourly_profile"]) == 24

    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    batch_res = client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_bytes), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert batch_res.status_code == 200
    batch_body = batch_res.get_json()
    assert batch_body["count"] == 3
    assert len(batch_body["preview"]) == 3
    assert "Predicted Rented Bike Count" in batch_body["csv_output"]
