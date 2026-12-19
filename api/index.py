"""Flask WSGI application for Vercel serverless deployment and localhost hosting."""

from __future__ import annotations

import csv
import io
import json
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from api.light_predictor import (
    LIGHT_MODEL_PATH,
    classify_demand_level,
    load_light_model,
    predict_row_light,
)


API_DIR = Path(__file__).resolve().parent
ROOT_DIR = API_DIR.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
ALLOWED_ASSETS = {"model_results.png", "eda_insights.png"}

app = Flask(__name__, template_folder=str(API_DIR / "templates"))


@lru_cache(maxsize=1)
def get_model() -> dict:
    return load_light_model(LIGHT_MODEL_PATH)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    model = get_model()
    return jsonify(
        {
            "status": "ok",
            "model": "HistGradientBoosting",
            "trees": len(model["trees"]),
        }
    )


@app.get("/api/metrics")
def metrics():
    metrics_path = OUTPUT_DIR / "metrics_summary.json"
    if not metrics_path.exists():
        return jsonify({"error": "metrics_summary.json not found"}), 404
    return jsonify(json.loads(metrics_path.read_text(encoding="utf-8")))


@app.get("/assets/<path:filename>")
def assets(filename: str):
    if filename not in ALLOWED_ASSETS:
        return jsonify({"error": "Asset not found"}), 404
    return send_from_directory(str(OUTPUT_DIR), filename)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        model = get_model()
        prediction = predict_row_light(payload, model)
        tier, advice = classify_demand_level(prediction)

        hourly_profile = []
        for h in range(24):
            row_h = dict(payload)
            row_h["Hour"] = h
            hourly_profile.append(
                {"hour": h, "predicted": predict_row_light(row_h, model)}
            )

        return jsonify(
            {
                "prediction": prediction,
                "tier": tier,
                "advice": advice,
                "hourly_profile": hourly_profile,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/predict-batch")
def predict_batch():
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "Missing CSV file upload under 'file' field"}), 400

    try:
        raw_text = upload.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(raw_text))
        rows = list(reader)
        if not rows:
            return jsonify({"error": "Uploaded CSV has no data rows"}), 400

        model = get_model()
        fieldnames = list(reader.fieldnames or [])
        if "Predicted Rented Bike Count" not in fieldnames:
            fieldnames.append("Predicted Rented Bike Count")

        out_buf = io.StringIO()
        writer = csv.DictWriter(out_buf, fieldnames=fieldnames)
        writer.writeheader()

        preview = []
        for idx, row in enumerate(rows):
            pred = predict_row_light(row, model)
            row_out = dict(row)
            row_out["Predicted Rented Bike Count"] = pred
            writer.writerow(row_out)
            if idx < 25:
                preview.append(row_out)

        return jsonify(
            {
                "count": len(rows),
                "preview": preview,
                "csv_output": out_buf.getvalue(),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
