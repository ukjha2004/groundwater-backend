"""
Train the uranium prediction model and save it with its validation metrics.

Run from this folder:
    python train_model.py

IMPORTANT: run it with the same scikit-learn version that is pinned in
requirements.txt (1.7.2), otherwise the saved .pkl may not load on Render.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    LeaveOneGroupOut,
    PredefinedSplit,
    cross_val_predict,
    cross_validate,
)

DATASET = "groundwater_monitoring_dataset_3000.csv"
OUTPUT = "groundwater_quality_model_final.pkl"
METRICS_OUTPUT = "model_metrics.json"

FEATURES = [
    "Distance_km",
    "pH",
    "TDS",
    "Conductivity",
    "Hydraulic_K",
    "Temperature_C",
    "Dissolved_Oxygen",
    "Nitrate",
    "Rainfall_mm",
    "Aquifer_Depth_m",
    "Soil_Permeability",
    "Porosity",
]

data = pd.read_csv(DATASET)
X = data[FEATURES]
y = data["Uranium_ppm"]
groups = data["Well_ID"]

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)

# ---- Validation 1: 5-fold group CV, so test wells are never seen in training.
# The folds are written out because GroupKFold can group the wells differently
# in another library version, which changes the result (R² moves by a few
# hundredths). These are the folds behind the figures in the project report.
FOLDS = [
    ["W04", "W07", "W16", "W23", "W25", "W26"],
    ["W03", "W08", "W09", "W14", "W17", "W19"],
    ["W11", "W12", "W15", "W18", "W21", "W29"],
    ["W02", "W10", "W24", "W27", "W28", "W30"],
    ["W01", "W05", "W06", "W13", "W20", "W22"],
]
fold_of_well = {well: i for i, wells in enumerate(FOLDS) for well in wells}

scores = cross_validate(
    clone(model),
    X,
    y,
    cv=PredefinedSplit(groups.map(fold_of_well)),
    scoring={
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    },
)

# ---- Validation 2: every well held out once, metrics over all predictions
held_out = cross_val_predict(
    clone(model), X, y, groups=groups, cv=LeaveOneGroupOut()
)

metrics = {
    "validation": "5-Fold Group Cross-Validation (grouped by Well_ID)",
    "r2_mean": float(np.mean(scores["test_r2"])),
    "r2_std": float(np.std(scores["test_r2"])),
    "mae_mean": float(-np.mean(scores["test_mae"])),
    "rmse_mean": float(-np.mean(scores["test_rmse"])),
    "leave_one_well_out": {
        "r2": float(r2_score(y, held_out)),
        "mae": float(mean_absolute_error(y, held_out)),
        "rmse": float(mean_squared_error(y, held_out) ** 0.5),
    },
}

with open(METRICS_OUTPUT, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

# ---- Final model on all data
model.fit(X, y)

joblib.dump(
    {"model": model, "features": FEATURES, "metrics": metrics},
    OUTPUT,
)

print("Validation results (5-fold Group CV):")
print(f"  R²   = {metrics['r2_mean']:.3f} ± {metrics['r2_std']:.3f}")
print(f"  MAE  = {metrics['mae_mean']:.3f} ppm")
print(f"  RMSE = {metrics['rmse_mean']:.3f} ppm")
print(f"Saved {OUTPUT} and {METRICS_OUTPUT}")
