# CropSense ML

A focused ML pipeline that predicts **crop disease risk** (Low / Medium / High) from soil and climate sensor readings, explains *why* using SHAP, and recommends concrete agronomic interventions.

## Problem Statement
Farmers receive readings from soil/weather sensors (N, P, K, temperature, humidity, pH, rainfall) but have no way to translate raw numbers into "is my crop at risk, and what should I do about it?" CropSense ML closes that gap with a trained classifier + explainability layer + actionable recommendations.

## Dataset
Built on the public **Crop Recommendation Dataset** (2,200 rows of real soil/climate sensor readings across 22 crops: N, P, K, temperature, humidity, pH, rainfall). Since the raw dataset doesn't contain disease outcomes, we engineer a **disease risk label** using established plant-pathology heuristics (see "Label Engineering" below) — a common and defensible approach when no direct outcome labels exist.

## Pipeline
```
Raw sensor data
   -> Feature Engineering (n_pk_ratio, humidity_temp_index, wetness_index, ph_deviation, k_deficiency)
   -> Disease Risk Label Generation (rule-based weak labels + noise)
   -> sklearn Pipeline: StandardScaler -> XGBoost Classifier
   -> SHAP TreeExplainer (global + per-prediction explanations)
   -> FastAPI /predict endpoint (risk + probabilities + top SHAP factors + interventions)
```

## Results
- **Accuracy: 83.9%**, **Macro F1: 0.82** on a held-out 20% stratified test set (3-class problem)
- Top SHAP drivers globally: `wetness_index`, `humidity`, `temperature` — consistent with known fungal disease epidemiology (warm + wet = high disease pressure)

## Files
- `src/build_dataset.py` — feature engineering + disease risk label generation
- `src/train.py` — training pipeline, evaluation, SHAP analysis, saves model artifacts
- `src/app.py` — FastAPI service (`/predict` endpoint)
- `models/` — saved pipeline, label encoder, feature list, feature importance table
- `data/cropsense_dataset.csv` — final engineered dataset

## Running it
```bash
pip install -r requirements.txt
python src/build_dataset.py   # build engineered dataset
python src/train.py            # train + evaluate + save model
uvicorn src.app:app --reload   # serve API
```

### Example request
```json
POST /predict
{
  "N": 90, "P": 42, "K": 43,
  "temperature": 28.5, "humidity": 82,
  "ph": 6.5, "rainfall": 200
}
```

### Example response
```json
{
  "disease_risk": "High",
  "probabilities": {"High": 0.99, "Low": 0.00, "Medium": 0.01},
  "top_contributing_factors": [
    {"feature": "wetness_index", "shap_value": 1.50},
    {"feature": "humidity", "shap_value": 0.70}
  ],
  "recommended_interventions": [
    "Improve drainage and reduce irrigation frequency",
    "Apply preventive fungicide spray"
  ]
}
```
