# Bike Sharing Demand Prediction

End-to-end Machine Learning project for predicting hourly bike rental demand using weather, seasonal, and temporal features on the Seoul Bike Sharing dataset (`8,760` hourly records, `14` columns, `2017-12-01` to `2018-11-30`).

## Project Structure

- `api/index.py` — Flask WSGI web app & REST API (`/`, `/api/health`, `/api/predict`, `/api/predict-batch`, `/api/metrics`)
- `api/light_predictor.py` — Pure-Python inference engine using `api/model_trees.json` (zero heavy ML dependencies for Vercel serverless)
- `api/templates/index.html` — Watermark-free interactive dashboard UI
- `server.py` — Localhost server runner (`http://localhost:5000`)
- `vercel.json` & `.vercelignore` — Vercel serverless routing and deployment exclusions
- `Bike_Sharing_Demand_Prediction.csv` — Dataset (`8,760` rows, `0` missing values)
- `bike_predictor.py` — Shared scikit-learn feature engineering and inference utilities
- `train_model.py` — Benchmarks 5 regression models and saves plots, `outputs/metrics_summary.json`, `outputs/bike_demand_model.joblib`, and `api/model_trees.json`
- `app.py` — Optional Streamlit UI (`streamlit run app.py`)
- `predict.py` — CLI for single-point and batch CSV predictions
- `tests/test_pipeline.py` — Automated `pytest` suite

## Model Performance (80/20 Split: 7,008 Train / 1,752 Test)

| Model | R² Score | RMSE | MAE |
|---|---:|---:|---:|
| **HistGradientBoosting** | **0.9484** | **146.60** | **81.23** |
| Extra Trees | 0.9384 | 160.25 | 86.58 |
| Random Forest | 0.9278 | 173.41 | 98.18 |
| Decision Tree | 0.8525 | 247.87 | 137.48 |
| Ridge Regression | 0.5634 | 426.52 | 309.46 |

## Localhost Run

```powershell
python server.py
```
Open `http://localhost:5000` in your browser.

To retrain models (requires `pip install -r requirements-train.txt`):
```powershell
python train_model.py
python -m pytest -v
```

## Vercel Deployment

```powershell
npx vercel deploy --prod
```
Or for a temporary preview deployment without logging in:
```powershell
npx vercel deploy --temporary --yes
```
