"""Bike Sharing Demand Prediction: EDA, feature engineering, model training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from bike_predictor import CATEGORICAL_COLUMNS, DEFAULT_MODEL_PATH, engineer_features, parse_dates_column


DATA_PATH = Path(__file__).parent / "Bike_Sharing_Demand_Prediction.csv"
OUTPUT_DIR = Path(__file__).parent / "outputs"
LIGHT_MODEL_PATH = Path(__file__).parent / "api" / "model_trees.json"


def load_and_engineer_features(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load Seoul Bike Sharing dataset and derive temporal features."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    parsed_date = parse_dates_column(df["Date"])

    summary = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "date_min": parsed_date.min().strftime("%Y-%m-%d"),
        "date_max": parsed_date.max().strftime("%Y-%m-%d"),
        "mean_demand": float(df["Rented Bike Count"].mean()),
        "median_demand": float(df["Rented Bike Count"].median()),
        "max_demand": int(df["Rented Bike Count"].max()),
        "zero_nulls": bool(df.isnull().sum().sum() == 0),
    }

    return engineer_features(df), summary


def evaluate_models(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Split data, train candidate regressors, and return evaluation results."""
    target_col = "Rented Bike Count"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    cat_cols = CATEGORICAL_COLUMNS
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=45, random_state=42
        ),
    }

    records = []
    fitted = {}
    predictions = {}

    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, None)
        r2 = r2_score(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        records.append({"Model": name, "R2": round(r2, 4), "RMSE": round(rmse, 2), "MAE": round(mae, 2)})
        fitted[name] = pipe
        predictions[name] = preds

    results_df = pd.DataFrame(records).sort_values("R2", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["Model"]
    best_pipe = fitted[best_name]

    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    feat_imp = (
        pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    artifacts = {
        "best_model": best_name,
        "y_test": y_test.to_numpy(),
        "y_pred": predictions[best_name],
        "feat_imp": feat_imp,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    return results_df, artifacts, fitted


def save_plots(df_raw: pd.DataFrame, results_df: pd.DataFrame, artifacts: dict) -> None:
    """Create theme-aligned visual charts for the presentation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Trebuchet MS", "DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    # 1. Model Comparison & Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=220)
    fig.patch.set_facecolor("white")

    ordered = results_df.sort_values("R2", ascending=True)
    colors = ["#94A3B8" if m != artifacts["best_model"] else "#2E946B" for m in ordered["Model"]]
    bars = axes[0].barh(ordered["Model"], ordered["R2"], color=colors, height=0.58)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("R² Score (Test Set)", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[0].set_title("Model Performance Comparison (R²)", fontsize=11.5, color="#2C3C43", fontweight="bold", pad=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, ordered["R2"]):
        axes[0].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                     va="center", fontsize=9.5, fontweight="bold", color="#2C3C43")

    y_test = artifacts["y_test"]
    y_pred = artifacts["y_pred"]
    axes[1].scatter(y_test, y_pred, s=12, alpha=0.35, color="#2E83C3", edgecolors="none")
    max_val = max(y_test.max(), y_pred.max())
    axes[1].plot([0, max_val], [0, max_val], "--", color="#2E946B", linewidth=1.8, label="Ideal Fit (y = x)")
    best_row = results_df.iloc[0]
    axes[1].set_title(
        f"Actual vs. Predicted ({artifacts['best_model']})",
        fontsize=11.5, color="#2C3C43", fontweight="bold", pad=10
    )
    axes[1].set_xlabel("Actual Bike Rentals / Hour", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[1].set_ylabel("Predicted Bike Rentals / Hour", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper left", frameon=True, fontsize=9)
    axes[1].text(
        0.97, 0.06,
        f"R² = {best_row['R2']:.4f}\nRMSE = {best_row['RMSE']:.1f}\nMAE = {best_row['MAE']:.1f}",
        transform=axes[1].transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#2E946B", linewidth=1.0),
        color="#2C3C43", fontweight="bold"
    )

    plt.tight_layout(pad=1.6)
    fig.savefig(OUTPUT_DIR / "model_results.png", dpi=220, facecolor="white")
    plt.close(fig)

    # 2. Hourly Demand by Season & Top Feature Importances
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=220)
    fig.patch.set_facecolor("white")

    season_colors = {
        "Summer": "#2E946B",
        "Autumn": "#2E83C3",
        "Spring": "#42D0A2",
        "Winter": "#64748B",
    }
    hourly = df_raw.groupby(["Hour", "Seasons"])["Rented Bike Count"].mean().unstack()
    for season in ["Summer", "Autumn", "Spring", "Winter"]:
        if season in hourly.columns:
            axes[0].plot(hourly.index, hourly[season], marker="o", markersize=3.5,
                         linewidth=2.0, label=season, color=season_colors[season])
    axes[0].set_title("Average Hourly Demand by Season", fontsize=11.5, color="#2C3C43", fontweight="bold", pad=10)
    axes[0].set_xlabel("Hour of Day (0–23)", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[0].set_ylabel("Avg. Rented Bikes", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=True, fontsize=9)

    top_feats = artifacts["feat_imp"].head(8).sort_values("Importance", ascending=True)
    axes[1].barh(top_feats["Feature"], top_feats["Importance"], color="#2E83C3", height=0.6)
    axes[1].set_title("Top Drivers of Bike Demand (Permutation Importance)",
                      fontsize=11.5, color="#2C3C43", fontweight="bold", pad=10)
    axes[1].set_xlabel("Mean R² Decrease When Permuted", fontsize=10, color="#2C3C43", fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=1.6)
    fig.savefig(OUTPUT_DIR / "eda_insights.png", dpi=220, facecolor="white")
    plt.close(fig)


def export_light_model(pipe: Pipeline, out_path: Path = LIGHT_MODEL_PATH) -> None:
    """Export trained HistGradientBoosting pipeline to pure-Python JSON for serverless inference."""
    prep = pipe.named_steps["prep"]
    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    num_cols = list(prep.transformers_[0][2])
    hgb = pipe.named_steps["model"]

    trees = []
    for iter_trees in hgb._predictors:
        nodes = iter_trees[0].nodes
        trees.append([
            [
                int(n["is_leaf"]),
                float(n["value"]),
                int(n["feature_idx"]),
                float(n["num_threshold"]),
                int(n["left"]),
                int(n["right"]),
            ]
            for n in nodes
        ])

    payload = {
        "num_cols": num_cols,
        "cat_cols": CATEGORICAL_COLUMNS,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "ohe_categories": [list(c) for c in ohe.categories_],
        "baseline": float(hgb._baseline_prediction.ravel()[0]),
        "trees": trees,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    df_raw = pd.read_csv(DATA_PATH, encoding="utf-8")
    df_feat, summary = load_and_engineer_features(DATA_PATH)
    results_df, artifacts, fitted = evaluate_models(df_feat)
    save_plots(df_raw, results_df, artifacts)

    best_model_name = artifacts["best_model"]
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_model_name], DEFAULT_MODEL_PATH)
    export_light_model(fitted[best_model_name], LIGHT_MODEL_PATH)

    summary_payload = {
        "dataset": summary,
        "train_size": artifacts["train_size"],
        "test_size": artifacts["test_size"],
        "best_model": best_model_name,
        "model_path": str(DEFAULT_MODEL_PATH.name),
        "models": results_df.to_dict(orient="records"),
        "top_features": artifacts["feat_imp"].head(8).to_dict(orient="records"),
    }
    (OUTPUT_DIR / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    static_dir = Path(__file__).parent / "api" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    for asset_name in ("metrics_summary.json", "eda_insights.png", "model_results.png"):
        src_asset = OUTPUT_DIR / asset_name
        if src_asset.exists():
            (static_dir / asset_name).write_bytes(src_asset.read_bytes())
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
