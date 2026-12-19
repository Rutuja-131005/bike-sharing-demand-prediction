"""Interactive Streamlit application for Bike Sharing Demand Prediction."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from bike_predictor import (
    DEFAULT_MODEL_PATH,
    classify_demand_level,
    load_model,
    predict_dataframe,
    predict_single,
)


ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics_summary.json"
EDA_IMG = OUTPUT_DIR / "eda_insights.png"
RESULTS_IMG = OUTPUT_DIR / "model_results.png"

st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide",
)

# Remove default toolbar/footer branding so no watermarks appear
st.markdown(
    """
    <style>
    #MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {
        display: none !important;
        visibility: hidden !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data
def get_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def infer_season(month: int) -> str:
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    if month in (9, 10, 11):
        return "Autumn"
    return "Winter"


def main() -> None:
    st.title("Bike Sharing Demand Prediction")
    st.caption(
        "Forecast hourly bike rental demand using weather, calendar, and seasonal features "
        "powered by HistGradientBoostingRegressor."
    )

    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    metrics = get_metrics()
    tab_live, tab_batch, tab_perf = st.tabs(
        ["Live Forecast", "Batch CSV Prediction", "Model Performance & Insights"]
    )

    with tab_live:
        col_left, col_right = st.columns([1.1, 1.3], gap="large")

        with col_left:
            st.subheader("Input Conditions")
            selected_date = st.date_input("Date", value=dt.date(2018, 6, 15))
            hour = st.slider("Hour of Day", min_value=0, max_value=23, value=18)

            c1, c2 = st.columns(2)
            with c1:
                temp_c = st.number_input("Temperature (°C)", min_value=-30.0, max_value=45.0, value=24.0, step=0.5)
                wind_ms = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=15.0, value=2.0, step=0.1)
                dew_c = st.number_input("Dew Point (°C)", min_value=-35.0, max_value=35.0, value=14.0, step=0.5)
                rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            with c2:
                humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=55)
                visibility = st.number_input("Visibility (10m)", min_value=0, max_value=2500, value=1800, step=50)
                solar = st.number_input("Solar Radiation (MJ/m²)", min_value=0.0, max_value=5.0, value=0.8, step=0.1)
                snowfall = st.number_input("Snowfall (cm)", min_value=0.0, max_value=30.0, value=0.0, step=0.5)

            c3, c4, c5 = st.columns(3)
            default_season = infer_season(selected_date.month)
            season_opts = ["Spring", "Summer", "Autumn", "Winter"]
            with c3:
                season = st.selectbox("Season", season_opts, index=season_opts.index(default_season))
            with c4:
                holiday = st.selectbox("Holiday", ["No Holiday", "Holiday"])
            with c5:
                functioning = st.selectbox("Functioning Day", ["Yes", "No"])

        date_str = selected_date.strftime("%d/%m/%Y")
        pred_val = predict_single(
            date=date_str,
            hour=hour,
            temperature_c=float(temp_c),
            humidity_pct=int(humidity),
            wind_speed_ms=float(wind_ms),
            visibility_10m=int(visibility),
            dew_point_c=float(dew_c),
            solar_radiation_mj=float(solar),
            rainfall_mm=float(rainfall),
            snowfall_cm=float(snowfall),
            seasons=season,
            holiday=holiday,
            functioning_day=functioning,
            model=model,
        )
        tier, advice = classify_demand_level(pred_val)

        with col_right:
            st.subheader("Forecast Output")
            m1, m2 = st.columns(2)
            m1.metric("Predicted Hourly Demand", f"{pred_val:,.0f} bikes/hr")
            m2.metric("Operational Tier", tier)
            st.info(f"**Fleet Recommendation:** {advice}")

            # 24-hour demand profile holding selected weather/date constant
            hourly_rows = pd.DataFrame(
                [
                    {
                        "Date": date_str,
                        "Hour": h,
                        "Temperature(°C)": float(temp_c),
                        "Humidity(%)": int(humidity),
                        "Wind speed (m/s)": float(wind_ms),
                        "Visibility (10m)": int(visibility),
                        "Dew point temperature(°C)": float(dew_c),
                        "Solar Radiation (MJ/m2)": float(solar),
                        "Rainfall(mm)": float(rainfall),
                        "Snowfall (cm)": float(snowfall),
                        "Seasons": season,
                        "Holiday": holiday,
                        "Functioning Day": functioning,
                    }
                    for h in range(24)
                ]
            )
            hourly_preds = predict_dataframe(hourly_rows, model=model)
            profile_df = pd.DataFrame(
                {"Hour": range(24), "Predicted Bikes": hourly_preds}
            ).set_index("Hour")

            st.markdown("#### 24-Hour Projected Demand Curve (Selected Weather)")
            st.line_chart(profile_df, height=300)

    with tab_batch:
        st.subheader("Batch CSV Demand Prediction")
        st.write(
            "Upload a CSV file matching the Seoul Bike Sharing feature schema "
            "(with or without `Rented Bike Count`)."
        )
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded, encoding="utf-8")
                preds = predict_dataframe(batch_df, model=model)
                out_df = batch_df.copy()
                out_df["Predicted Rented Bike Count"] = preds
                st.success(f"Generated {len(out_df):,} predictions.")
                st.dataframe(out_df.head(50), use_container_width=True)
                csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_bytes,
                    file_name="bike_demand_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not process CSV: {exc}")

    with tab_perf:
        st.subheader("Model Evaluation & Key Demand Drivers")
        if metrics:
            ds = metrics["dataset"]
            best = metrics["models"][0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Best Model", metrics["best_model"])
            k2.metric("Test R² Score", f"{best['R2']:.4f}")
            k3.metric("Test RMSE", f"{best['RMSE']:.2f}")
            k4.metric("Dataset Rows", f"{ds['rows']:,}")

            st.markdown("#### Model Benchmark Table (80/20 Train-Test Split)")
            st.dataframe(pd.DataFrame(metrics["models"]), use_container_width=True, hide_index=True)

        c_img1, c_img2 = st.columns(2)
        if RESULTS_IMG.exists():
            c_img1.image(str(RESULTS_IMG), caption="Model Comparison & Actual vs. Predicted", use_container_width=True)
        if EDA_IMG.exists():
            c_img2.image(str(EDA_IMG), caption="Hourly Demand by Season & Top Feature Drivers", use_container_width=True)


if __name__ == "__main__":
    main()
