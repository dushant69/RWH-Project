"""
Train the 5-zone RWH/AR suitability model described in the project report.

Pipeline (Report Section 5.4):
  - Input  : INDIA_HYDROLOGY_FINAL_LABELED.parquet (labels = EXPERT_ZONE from the Rule-Based Expert System)
  - Features: 20 physical features (13 climatological + 2 geotechnical + 5 topographic).
              LATITUDE/LONGITUDE and the rule scores (AR_ADV_SCORE, RWH_ADV_SCORE) are excluded to avoid leakage.
  - Split  : stratified 80/20 train-test split
  - Balance: SMOTE on the training set only
  - Model  : RandomForestClassifier(n_estimators=300, max_depth=20)
  - Output : hydro_ultimate_rf_model.pkl  (dict with model, features, label_map)

Run from the rwh-backend folder:
    pip install imbalanced-learn
    python ml_model/train_zone_model.py
"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

BASE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "INDIA_HYDROLOGY_FINAL_LABELED.parquet"
MODEL_FILE = BASE_DIR / "hydro_ultimate_rf_model.pkl"
METRICS_FILE = BASE_DIR / "model_metrics.json"

FEATURES = [
    # Climatological (IMD NetCDF, 1991-2025) - 13
    "annual_avg_mm", "recent_10yr_avg_mm", "cv_reliability", "avg_max_dry_days",
    "p95_daily_mm", "peak_daily_mm",
    "trend_dry_days_per_year", "trend_rainy_days_per_year", "trend_sdii_intensity",
    "trend_p95_intensity", "trend_peak_intensity",
    "design_15min_filter_intensity_mm", "design_15min_overflow_intensity_mm",
    # Geotechnical (ISRIC SoilGrids) - 2
    "avg_sand_pct", "avg_clay_pct",
    # Topographic (Open-Meteo elevation grid) - 5
    "ELEVATION_MEAN", "RELIEF_M", "RUGGEDNESS_TRI", "SLOPE_DEG", "CURVATURE",
]
RANDOM_STATE = 42


def main():
    df = pd.read_parquet(DATA_FILE)
    X = df[FEATURES]
    y = df["EXPERT_ZONE"]
    print(f"Dataset: {len(df)} grid cells, {len(FEATURES)} features")
    print(y.value_counts().sort_index().to_string(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    print(f"Training rows before SMOTE: {len(X_train)}, after SMOTE: {len(X_res)}")

    model = RandomForestClassifier(n_estimators=300, max_depth=20,
                                   random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_res, y_res)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    labels = sorted(y.unique())
    print(f"\nTest accuracy: {acc:.4f}\n")
    print(classification_report(y_test, pred, digits=2))

    importances = sorted(zip(model.feature_importances_, FEATURES), reverse=True)
    print("Feature importance:")
    for imp, name in importances:
        print(f"  {name:38s} {imp * 100:5.2f}%")

    report = classification_report(y_test, pred, output_dict=True)
    metrics = {
        "rows": int(len(df)), "train_rows": int(len(X_train)), "train_rows_after_smote": int(len(X_res)),
        "test_rows": int(len(X_test)), "accuracy": round(float(acc), 4),
        "per_class": {k: {m: round(float(v[m]), 2) for m in ("precision", "recall", "f1-score", "support")}
                      for k, v in report.items() if k in labels},
        "macro_avg": {m: round(float(report["macro avg"][m]), 2) for m in ("precision", "recall", "f1-score")},
        "weighted_avg": {m: round(float(report["weighted avg"][m]), 2) for m in ("precision", "recall", "f1-score")},
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "feature_importance": {n: round(float(i), 4) for i, n in importances},
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))

    bundle = {
        "model": model,
        "features": FEATURES,
        "label_map": {label: label for label in labels},
        "info": "RandomForest(300 trees, max_depth=20) + SMOTE, 20 features, 5 expert zones",
    }
    joblib.dump(bundle, MODEL_FILE, compress=3)
    print(f"\nSaved model to {MODEL_FILE}")
    print(f"Saved metrics to {METRICS_FILE}")


if __name__ == "__main__":
    main()
