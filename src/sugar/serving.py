"""Serving layer: turn UI inputs into a prediction.

This module exists because of a bug. In v1 this logic lived inside the Streamlit
callback, where nothing could test it, and it integer-encoded two categorical
fields before handing them to a pipeline that expected strings. The encoder was
built with ``handle_unknown="ignore"``, so the unknown integers became all-zero
one-hot rows: gender and smoking history silently stopped affecting any
prediction, and no exception was ever raised.

The lesson generalises past this repo: a serving path that cannot be unit-tested
will eventually disagree with the training path, and ``handle_unknown="ignore"``
turns that disagreement into silence rather than a crash. Everything here is
therefore a plain function over plain data, and :func:`validate_against_model`
converts that silence back into a loud failure.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as C

# UI label -> the exact string the model was trained on. The values on the right
# must match the encoder's fitted categories; validate_against_model checks that.
GENDER_CHOICES = {"Female": "Female", "Male": "Male", "Other": "Other"}
SMOKING_CHOICES = {
    "Never smoked": "never",
    "Not reported": "No Info",
    "Former smoker": "former",
    "Current smoker": "current",
    "Ever smoked": "ever",
    "Not currently smoking": "not current",
}


@dataclass
class Patient:
    """One patient's screening inputs, in the units the UI collects them."""

    age: float
    gender: str
    bmi: float
    hypertension: bool
    heart_disease: bool
    smoking_history: str

    def __post_init__(self):
        if self.gender in GENDER_CHOICES:
            self.gender = GENDER_CHOICES[self.gender]
        if self.smoking_history in SMOKING_CHOICES:
            self.smoking_history = SMOKING_CHOICES[self.smoking_history]


def build_features(patient: Patient) -> pd.DataFrame:
    """Build the single-row frame the model expects.

    Categorical fields stay as the strings the encoder was fitted on -- never
    integer-coded. Column order matches the training feature set exactly.
    """
    row = {
        "gender": str(patient.gender),
        "age": float(patient.age),
        "hypertension": int(bool(patient.hypertension)),
        "heart_disease": int(bool(patient.heart_disease)),
        "smoking_history": str(patient.smoking_history),
        "bmi": float(patient.bmi),
    }
    return pd.DataFrame([row])[C.FEATURE_SETS["screening"]]


def validate_against_model(model) -> None:
    """Fail loudly if any UI option is unknown to the fitted encoder.

    Without this, an unrecognised level is silently encoded as all-zeros and the
    variable disappears from the prediction -- exactly the v1 failure.
    """
    ohe = model.named_steps["pre"].named_transformers_["cat"].named_steps["onehot"]
    known = {c for arr in ohe.categories_ for c in arr}
    offered = set(GENDER_CHOICES.values()) | set(SMOKING_CHOICES.values())
    unknown = offered - known
    if unknown:
        raise ValueError(
            f"UI offers categories the model was never trained on: {sorted(unknown)}. "
            "These would be silently zero-encoded and ignored."
        )


def predict_risk(model, patient: Patient, threshold: float) -> dict:
    """Predicted risk plus the screening decision at the frozen threshold."""
    X = build_features(patient)
    prob = float(model.predict_proba(X)[0][1])
    return {
        "probability": prob,
        "threshold": float(threshold),
        "flagged": bool(prob >= threshold),
        "features": asdict(patient),
    }


def population_percentile(prob: float, reference_probs: np.ndarray) -> float:
    """Where this risk sits in the reference population, as a percentile."""
    return float((np.asarray(reference_probs) < prob).mean() * 100)


def sensitivity_to_inputs(model, patient: Patient) -> pd.DataFrame:
    """How the prediction moves as each input is varied alone.

    Doubles as a live self-check: a variable whose column here is flat is a
    variable the model is not reading.
    """
    base = predict_risk(model, patient, 0.5)["probability"]
    rows = []
    sweeps = {
        "gender": list(GENDER_CHOICES.values()),
        "smoking_history": list(SMOKING_CHOICES.values()),
        "hypertension": [False, True],
        "heart_disease": [False, True],
        "age": [25, 40, 55, 70, 85],
        "bmi": [20.0, 25.0, 30.0, 35.0, 42.0],
    }
    for field, values in sweeps.items():
        for v in values:
            p = Patient(**{**asdict(patient), field: v})
            rows.append({"field": field, "value": str(v),
                         "probability": predict_risk(model, p, 0.5)["probability"]})
    out = pd.DataFrame(rows)
    out["delta_vs_current"] = out.probability - base
    return out
