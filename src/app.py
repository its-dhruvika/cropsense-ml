"""
app.py
------
FastAPI service exposing the CropSense ML pipeline.

Endpoints:
  GET  /          -> health check
  POST /predict    -> takes raw sensor readings, returns:
                        - predicted disease risk (Low/Medium/High)
                        - class probabilities
                        - top SHAP feature contributions for THIS prediction
                        - recommended intervention(s)

Run with: uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import shap

MODEL_DIR = "/home/claude/cropsense/models"

app = FastAPI(title="CropSense ML API", version="1.0")

# Load artifacts once at startup
pipeline = joblib.load(f"{MODEL_DIR}/cropsense_pipeline.joblib")
label_encoder = joblib.load(f"{MODEL_DIR}/label_encoder.joblib")
FEATURES = joblib.load(f"{MODEL_DIR}/feature_list.joblib")

explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])


class SensorInput(BaseModel):
    N: float = Field(..., description="Nitrogen content in soil (kg/ha)")
    P: float = Field(..., description="Phosphorus content in soil (kg/ha)")
    K: float = Field(..., description="Potassium content in soil (kg/ha)")
    temperature: float = Field(..., description="Temperature in Celsius")
    humidity: float = Field(..., description="Relative humidity in %")
    ph: float = Field(..., description="Soil pH")
    rainfall: float = Field(..., description="Rainfall in mm")

    class Config:
        json_schema_extra = {
            "example": {
                "N": 90, "P": 42, "K": 43,
                "temperature": 28.5, "humidity": 82.0,
                "ph": 6.5, "rainfall": 200.0
            }
        }


def engineer_features(raw: SensorInput) -> pd.DataFrame:
    """Re-create the same engineered features used during training."""
    N, P, K = raw.N, raw.P, raw.K
    n_pk_ratio = N / (P + K + 1e-6)
    humidity_temp_index = (raw.humidity / 100) * (raw.temperature / 30)
    wetness_index = (raw.rainfall / 298.56) * 0.5 + (raw.humidity / 100) * 0.5  # 298.56 = max rainfall in training data
    ph_deviation = max(6.0 - raw.ph, raw.ph - 7.0, 0)
    k_deficiency = int(K < 51)  # 51 = median K in training data

    row = {
        "N": N, "P": P, "K": K,
        "temperature": raw.temperature, "humidity": raw.humidity,
        "ph": raw.ph, "rainfall": raw.rainfall,
        "n_pk_ratio": n_pk_ratio,
        "humidity_temp_index": humidity_temp_index,
        "wetness_index": wetness_index,
        "ph_deviation": ph_deviation,
        "k_deficiency": k_deficiency
    }
    return pd.DataFrame([row])[FEATURES]


def recommend_intervention(risk: str, row: dict) -> list[str]:
    if risk == "Low":
        return ["No action needed - continue routine monitoring"]
    actions = []
    if row["humidity"] > 70 and row["wetness_index"] > 0.55:
        actions.append("Improve drainage and reduce irrigation frequency")
    if 20 < row["temperature"] < 32 and row["humidity"] > 70:
        actions.append("Apply preventive fungicide spray")
    if row["n_pk_ratio"] > 1.5:
        actions.append("Reduce nitrogen fertilizer, increase potassium")
    if row["k_deficiency"]:
        actions.append("Apply potash (K) fertilizer to strengthen plant immunity")
    if row["ph_deviation"] > 0.5:
        actions.append("Apply lime/sulfur to correct soil pH")
    if not actions:
        actions.append("Increase field monitoring frequency")
    return actions[:2]


@app.get("/")
def health_check():
    return {"status": "ok", "message": "CropSense ML API is running"}


@app.post("/predict")
def predict(raw: SensorInput):
    X = engineer_features(raw)

    # Prediction + probabilities
    pred_class = pipeline.predict(X)[0]
    pred_proba = pipeline.predict_proba(X)[0]
    risk_label = label_encoder.inverse_transform([pred_class])[0]

    proba_dict = {
        label: round(float(p), 4)
        for label, p in zip(label_encoder.classes_, pred_proba)
    }

    # SHAP explanation for this single prediction
    X_transformed = pipeline.named_steps["preprocessor"].transform(X)
    shap_vals = explainer.shap_values(X_transformed)  # shape (1, n_features, n_classes)
    class_idx = pred_class
    contributions = shap_vals[0, :, class_idx]

    shap_explanation = sorted(
        [{"feature": f, "shap_value": round(float(v), 4)}
         for f, v in zip(FEATURES, contributions)],
        key=lambda d: abs(d["shap_value"]),
        reverse=True
    )[:5]

    interventions = recommend_intervention(risk_label, X.iloc[0].to_dict())

    return {
        "disease_risk": risk_label,
        "probabilities": proba_dict,
        "top_contributing_factors": shap_explanation,
        "recommended_interventions": interventions
    }
