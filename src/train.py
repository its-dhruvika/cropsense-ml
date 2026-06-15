"""
train.py
--------
Trains the CropSense ML pipeline:

1. Loads the engineered dataset
2. Splits into train/test (stratified, since classes are imbalanced)
3. Builds a sklearn Pipeline:
       ColumnTransformer (scaling numeric features)
       -> XGBoost multi-class classifier
4. Evaluates with accuracy, F1, confusion matrix
5. Computes SHAP values for global + local explainability
6. Saves the trained pipeline + label encoder + SHAP explainer to disk
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import xgboost as xgb
import shap

DATA_PATH = "/home/claude/cropsense/data/cropsense_dataset.csv"
MODEL_DIR = "/home/claude/cropsense/models"

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------
# Feature / target selection
# ---------------------------------------------------------------------
# We DROP 'label' (the crop type) from features here because the goal is
# a crop-agnostic disease risk model based purely on sensor readings.
# (Could be added back as a categorical feature in a v2 — discussed in interview notes.)
FEATURES = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall",
    "n_pk_ratio", "humidity_temp_index", "wetness_index",
    "ph_deviation", "k_deficiency"
]
TARGET = "disease_risk"

X = df[FEATURES]
y = df[TARGET]

# Encode target labels: Low=0, Medium=1, High=2
le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# ---------------------------------------------------------------------
# Train/test split (stratified to preserve class balance)
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ---------------------------------------------------------------------
# Pipeline: scaling + XGBoost
# ---------------------------------------------------------------------
# All our features are numeric, so the ColumnTransformer here is simple,
# but it's structured so categorical features (e.g. crop type, soil type)
# could be added later via OneHotEncoder without breaking the pipeline.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), FEATURES)
    ]
)

xgb_model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", xgb_model)
])

# ---------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------
y_pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")

print(f"\nAccuracy: {acc:.4f}")
print(f"Macro F1: {f1_macro:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------
# Transform test data through preprocessor to get the scaled features
# that the XGBoost model actually sees, then run TreeExplainer on those.
X_test_transformed = pipeline.named_steps["preprocessor"].transform(X_test)
explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
shap_values = explainer.shap_values(X_test_transformed)

print("\nSHAP values computed.")
print("Type:", type(shap_values), end=" ")
if isinstance(shap_values, list):
    print(f"(list of {len(shap_values)} arrays, one per class)")
else:
    print(f"shape: {shap_values.shape}")

# Global feature importance (mean absolute SHAP across all classes & samples)
if isinstance(shap_values, list):
    mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
else:
    mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3 else np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

print("\nGlobal feature importance (SHAP):")
print(importance_df.to_string(index=False))

# ---------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------
joblib.dump(pipeline, f"{MODEL_DIR}/cropsense_pipeline.joblib")
joblib.dump(le, f"{MODEL_DIR}/label_encoder.joblib")
joblib.dump(FEATURES, f"{MODEL_DIR}/feature_list.joblib")
importance_df.to_csv(f"{MODEL_DIR}/feature_importance.csv", index=False)

print(f"\nSaved pipeline, label encoder, feature list, and importance table to {MODEL_DIR}/")
