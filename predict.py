"""CLI entry point for single-point or batch CSV bike sharing demand predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bike_predictor import (
    DEFAULT_MODEL_PATH,
    classify_demand_level,
    load_model,
    predict_dataframe,
    predict_single,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict hourly bike sharing rental demand.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .joblib model")
    parser.add_argument("--input", type=Path, help="Optional input CSV for batch predictions")
    parser.add_argument("--output", type=Path, help="Output CSV path when --input is used")

    parser.add_argument("--date", default="15/06/2018", help="Date (DD/MM/YYYY or YYYY-MM-DD)")
    parser.add_argument("--hour", type=int, default=18, help="Hour of day (0-23)")
    parser.add_argument("--temp", type=float, default=24.0, help="Temperature in Celsius")
    parser.add_argument("--humidity", type=int, default=55, help="Humidity percentage (0-100)")
    parser.add_argument("--wind", type=float, default=2.0, help="Wind speed (m/s)")
    parser.add_argument("--visibility", type=int, default=1800, help="Visibility (10m)")
    parser.add_argument("--dew-point", type=float, default=14.0, help="Dew point temperature (C)")
    parser.add_argument("--solar", type=float, default=0.8, help="Solar radiation (MJ/m2)")
    parser.add_argument("--rainfall", type=float, default=0.0, help="Rainfall (mm)")
    parser.add_argument("--snowfall", type=float, default=0.0, help="Snowfall (cm)")
    parser.add_argument("--season", choices=["Spring", "Summer", "Autumn", "Winter"], default="Summer")
    parser.add_argument("--holiday", choices=["No Holiday", "Holiday"], default="No Holiday")
    parser.add_argument("--functioning", choices=["Yes", "No"], default="Yes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model)

    if args.input is not None:
        df = pd.read_csv(args.input, encoding="utf-8")
        df["Predicted Rented Bike Count"] = predict_dataframe(df, model=model)
        out_path = args.output or args.input.with_name(f"{args.input.stem}_predictions.csv")
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"Saved {len(df)} batch predictions to {out_path}")
        return

    pred = predict_single(
        date=args.date,
        hour=args.hour,
        temperature_c=args.temp,
        humidity_pct=args.humidity,
        wind_speed_ms=args.wind,
        visibility_10m=args.visibility,
        dew_point_c=args.dew_point,
        solar_radiation_mj=args.solar,
        rainfall_mm=args.rainfall,
        snowfall_cm=args.snowfall,
        seasons=args.season,
        holiday=args.holiday,
        functioning_day=args.functioning,
        model=model,
    )
    tier, advice = classify_demand_level(pred)
    print(f"Predicted Hourly Bike Demand: {pred:.0f} bikes/hr")
    print(f"Operational Tier: {tier} — {advice}")


if __name__ == "__main__":
    main()
