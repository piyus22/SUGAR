"""The browser model must agree with the Python pipeline, not approximately.

The static site scores the model in JavaScript. That is a second implementation
of the serving path, and a second implementation is exactly the situation that
produced the v1 encoding bug -- so it gets the same treatment: an executable
check that the two paths cannot silently diverge.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sugar import config as C  # noqa: E402
from sugar.serving import GENDER_CHOICES, SMOKING_CHOICES, Patient, predict_risk  # noqa: E402

SCORER = ROOT / "scripts" / "score_web_model.mjs"

# (browser artifact, pickle, feature set). Both models the site can run are
# checked -- the screening model behind the default predictor, and the leaky
# model behind the "add lab values" comparison.
MODELS = [
    ("model.json", "screening_model.pkl", "screening"),
    ("model_full.json", "leaky_model.pkl", "all"),
]

pytestmark = [
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
    pytest.mark.skipif(not (ROOT / "site" / "model.json").exists(),
                       reason="run scripts/export_web_model.py first"),
]


def _random_patients(n: int, seed: int = 0, labs: bool = False) -> list[dict]:
    rng = np.random.default_rng(seed)
    genders = list(GENDER_CHOICES.values())
    smokes = list(SMOKING_CHOICES.values())
    out = []
    for _ in range(n):
        out.append({
            "age": round(float(rng.uniform(18, 90)), 2),
            "bmi": round(float(rng.uniform(12, 70)), 2),
            "hypertension": int(rng.integers(0, 2)),
            "heart_disease": int(rng.integers(0, 2)),
            "gender": str(rng.choice(genders)),
            "smoking_history": str(rng.choice(smokes)),
        })
        if labs:
            out[-1]["HbA1c_level"] = round(float(rng.uniform(3.5, 9.0)), 1)
            out[-1]["blood_glucose_level"] = round(float(rng.uniform(80, 300)), 0)
    return out


def _score_js(patients: list[dict], model_json: str = "model.json") -> list[float]:
    proc = subprocess.run(
        ["node", str(SCORER)],
        input=json.dumps({"model": model_json, "patients": patients}),
        capture_output=True, text=True, cwd=ROOT, check=True,
    )
    return json.loads(proc.stdout)["probabilities"]


def _score_py(patients: list[dict], pkl: str = "screening_model.pkl",
              feature_set: str = "screening") -> list[float]:
    """Score through the real pipeline, using the same column order it was fit on."""
    import joblib
    import pandas as pd
    model = joblib.load(C.MODELS_DIR / pkl)
    X = pd.DataFrame(patients)[C.FEATURE_SETS[feature_set]]
    return [float(v) for v in model.predict_proba(X)[:, 1]]


@pytest.mark.parametrize("model_json,pkl,feature_set", MODELS)
def test_js_matches_python_across_the_input_space(model_json, pkl, feature_set):
    patients = _random_patients(2000, labs=(feature_set == "all"))
    js = np.array(_score_js(patients, model_json))
    py = np.array(_score_py(patients, pkl, feature_set))
    worst = float(np.abs(js - py).max())
    assert worst < 1e-12, f"{model_json}: JS/Python disagree by {worst:.3e}"


def test_the_leak_is_visible_in_the_browser():
    """The comparison the site is built around must actually reproduce.

    A patient above the generator's cut-point is called ~certain by the leaky
    model and merely elevated by the screening model. If this collapses, the
    side-by-side has stopped demonstrating anything.
    """
    p = {"age": 55, "bmi": 31.0, "hypertension": 0, "heart_disease": 0,
         "gender": "Female", "smoking_history": "never"}
    screening = _score_js([p], "model.json")[0]
    full = _score_js([{**p, "HbA1c_level": 6.9, "blood_glucose_level": 155}], "model_full.json")[0]
    assert full > 0.95, f"leaky model should be near-certain above the cut-point, got {full:.3f}"
    assert screening < 0.30, f"screening model should be uncertain, got {screening:.3f}"


@pytest.mark.parametrize("extreme", [
    {"age": 18, "bmi": 12.0, "hypertension": 0, "heart_disease": 0,
     "gender": "Female", "smoking_history": "No Info"},
    {"age": 90, "bmi": 70.0, "hypertension": 1, "heart_disease": 1,
     "gender": "Other", "smoking_history": "not current"},
])
def test_boundary_inputs_match(extreme):
    js, py = _score_js([extreme])[0], _score_py([extreme])[0]
    assert abs(js - py) < 1e-12


def test_every_offered_ui_category_is_scored_identically():
    """Every dropdown option a visitor can pick must round-trip identically."""
    patients = [
        {"age": 55, "bmi": 31.0, "hypertension": 0, "heart_disease": 0,
         "gender": g, "smoking_history": s}
        for g in GENDER_CHOICES.values() for s in SMOKING_CHOICES.values()
    ]
    js, py = np.array(_score_js(patients)), np.array(_score_py(patients))
    assert np.abs(js - py).max() < 1e-12
    # And the model must actually read them -- a flat column means broken encoding.
    assert len(set(np.round(py, 9))) > 1
