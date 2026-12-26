"""Paths, seeds, feature sets and clinical constants.

Every threshold in this file is either (a) an empirical property of the dataset
discovered by the audit, or (b) a published clinical cut-point with a citation.
Nothing here is tuned.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "diabetes_prediction_dataset.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

for _d in (MODELS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
N_SEEDS = 5           # repeated runs used to report variance, not a single lucky split
TEST_SIZE = 0.20
VAL_SIZE = 0.20       # carved out of the remaining 80%, so final split is 64/16/20
CV_FOLDS = 5

TARGET = "diabetes"

# Best parameters from the v1 randomised search (30 iterations, 3-fold CV on the
# 80% training split), read back from the saved v1 pipeline. Recorded here so the
# "tuned" comparison scores the tuned model and not a fixed-setting stand-in.
V1_TUNED_PARAMS = {
    "n_estimators": 330,
    "learning_rate": 0.09832802589188683,
    "max_depth": 4,
    "num_leaves": 47,
    "min_child_samples": 37,
    "subsample": 0.7088528997538541,
    "colsample_bytree": 0.7666039791481465,
}

# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #
# The two columns below are the diagnostic criteria for the outcome. A model that
# reads them is partly re-reading its own label (see sugar.audit).
DIAGNOSTIC_FEATURES = ["HbA1c_level", "blood_glucose_level"]

DEMOGRAPHIC_FEATURES = ["gender", "age"]
COMORBIDITY_FEATURES = ["hypertension", "heart_disease"]
LIFESTYLE_FEATURES = ["smoking_history", "bmi"]

SCREENING_FEATURES = DEMOGRAPHIC_FEATURES + COMORBIDITY_FEATURES + LIFESTYLE_FEATURES
ALL_FEATURES = SCREENING_FEATURES + DIAGNOSTIC_FEATURES

FEATURE_SETS = {
    "all": ALL_FEATURES,             # reproduces the leaky ~0.98 headline
    "screening": SCREENING_FEATURES,  # no diagnostic criteria — the defensible model
}

CATEGORICAL_FEATURES = ["gender", "smoking_history"]

# --------------------------------------------------------------------------- #
# Empirical label-generating cut-points (DISCOVERED, not chosen)
# --------------------------------------------------------------------------- #
# Established in notebooks/01_data_forensics.ipynb: within these bands the label
# is constant across all 100,000 rows — P(diabetes) is exactly 0.0 or exactly 1.0.
DETERMINISTIC_POSITIVE = {"HbA1c_level": 6.8, "blood_glucose_level": 220}
DETERMINISTIC_NEGATIVE = {"HbA1c_level": 5.0, "blood_glucose_level": 100}
# Generator artifact: glucose 158 is 0% diabetic while its neighbours 155/159 are ~8%.
GLUCOSE_ZERO_ANOMALY = 158

# --------------------------------------------------------------------------- #
# Clinical constants
# --------------------------------------------------------------------------- #
# American Diabetes Association diagnostic criteria (ADA Standards of Care 2024,
# Diabetes Care 47(Suppl.1):S20-S42). Used only to show the dataset does NOT
# follow them — the generator invented its own thresholds.
ADA_HBA1C_DIAGNOSTIC = 6.5      # %
ADA_FASTING_GLUCOSE_DIAGNOSTIC = 126  # mg/dL

# Implausible-record filters (clinical face validity, applied before modelling)
MIN_PLAUSIBLE_AGE = 18.0        # type-2 screening instruments are not validated in children
MIN_PLAUSIBLE_BMI = 12.0
MAX_PLAUSIBLE_BMI = 70.0

# The dataset author's mean-imputed BMI, left in the published file as if observed.
IMPUTED_BMI_SENTINEL = 27.32

# Screening economics. Missing a case costs far more than a false alarm: a false
# positive buys a confirmatory HbA1c test (~$30); a false negative delays diagnosis
# by years. 20:1 is deliberately conservative and is varied in the sensitivity sweep.
FN_TO_FP_COST_RATIO = 20
