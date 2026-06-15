"""
build_dataset.py
-----------------
Takes the raw crop_recommendation.csv (real soil + climate sensor data:
N, P, K, temperature, humidity, ph, rainfall, crop label) and engineers:

1. New domain-driven features (sensor-derived indices agronomists actually use)
2. A "disease_risk" target (Low / Medium / High) based on established
   plant-pathology heuristics:
     - Fungal diseases thrive in HIGH HUMIDITY + moderate-high TEMPERATURE
     - Excess RAINFALL -> waterlogging -> root/fungal disease risk
     - Nutrient IMBALANCE (esp. low K, high N) -> weaker plant immunity
     - Extreme pH -> nutrient lockout -> stressed, disease-prone plants
3. An "intervention" recommendation derived from which risk drivers fired.

This mirrors how a real-world labeled dataset would be built when no
direct "disease occurred" column exists -- domain rules become weak labels,
which is a very common and defensible approach in applied agri-ML.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

df = pd.read_csv("/home/claude/cropsense/data/crop_recommendation.csv")

# ---------------------------------------------------------------------
# 1. FEATURE ENGINEERING
# ---------------------------------------------------------------------

# Nutrient balance ratio: N relative to (P+K). A high ratio means
# nitrogen-heavy growth -> soft, lush tissue -> more attractive to fungal pathogens.
df["n_pk_ratio"] = df["N"] / (df["P"] + df["K"] + 1e-6)

# Humidity-Temperature Index (HTI): simplified analog of a "disease pressure index"
# used in plant pathology -- many fungal spores germinate fastest in the
# 60-85% RH and 20-30C window.
df["humidity_temp_index"] = (df["humidity"] / 100) * (df["temperature"] / 30)

# Moisture stress flag: combines rainfall + humidity into one "wetness" signal
df["wetness_index"] = (df["rainfall"] / df["rainfall"].max()) * 0.5 + \
                       (df["humidity"] / 100) * 0.5

# pH deviation from agronomic optimum (6.0-7.0 considered ideal for most crops)
df["ph_deviation"] = df["ph"].apply(lambda x: max(6.0 - x, x - 7.0, 0))

# Potassium adequacy: low K weakens cell walls -> higher disease susceptibility
df["k_deficiency"] = (df["K"] < df["K"].median()).astype(int)

# ---------------------------------------------------------------------
# 2. DISEASE RISK SCORE (weak-label generation via domain rules)
# ---------------------------------------------------------------------
# Each rule contributes points; total score -> risk bucket.
# Weights reflect relative importance from agronomy literature
# (humidity/wetness are the dominant drivers of fungal outbreaks).

risk_score = (
    3.0 * (df["humidity"] > 70).astype(int) +          # high humidity -> fungal growth
    2.5 * (df["wetness_index"] > 0.55).astype(int) +    # waterlogging risk
    2.0 * (df["temperature"].between(20, 32)).astype(int) +  # pathogen-favorable temp
    1.5 * (df["n_pk_ratio"] > 1.5).astype(int) +        # excess N -> succulent tissue
    1.0 * df["k_deficiency"] +                          # weak immunity
    1.0 * (df["ph_deviation"] > 0.5).astype(int)        # nutrient lockout stress
)

# add small random noise to avoid perfectly deterministic rule-based labels
# (more realistic, prevents trivial 100% accuracy, forces model to actually learn patterns)
risk_score = risk_score + np.random.normal(0, 0.6, size=len(df))

# Convert score to 3-class target
df["disease_risk"] = pd.cut(
    risk_score,
    bins=[-np.inf, 3.0, 6.0, np.inf],
    labels=["Low", "Medium", "High"]
)

print("Disease risk distribution:")
print(df["disease_risk"].value_counts())

# ---------------------------------------------------------------------
# 3. INTERVENTION RECOMMENDATION (rule-based, mapped from dominant driver)
# ---------------------------------------------------------------------
def recommend_intervention(row):
    if row["disease_risk"] == "Low":
        return "No action needed - continue routine monitoring"
    drivers = []
    if row["humidity"] > 70 and row["wetness_index"] > 0.55:
        drivers.append("Improve drainage and reduce irrigation frequency")
    if row["temperature"] > 20 and row["temperature"] < 32 and row["humidity"] > 70:
        drivers.append("Apply preventive fungicide spray")
    if row["n_pk_ratio"] > 1.5:
        drivers.append("Reduce nitrogen fertilizer, increase potassium")
    if row["k_deficiency"]:
        drivers.append("Apply potash (K) fertilizer to strengthen plant immunity")
    if row["ph_deviation"] > 0.5:
        drivers.append("Apply lime/sulfur to correct soil pH")
    if not drivers:
        drivers.append("Increase field monitoring frequency")
    return "; ".join(drivers[:2])  # top-2 actionable steps

df["intervention"] = df.apply(recommend_intervention, axis=1)

# ---------------------------------------------------------------------
# Save final dataset
# ---------------------------------------------------------------------
out_path = "/home/claude/cropsense/data/cropsense_dataset.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved engineered dataset -> {out_path}")
print(f"Shape: {df.shape}")
print(df.head())
