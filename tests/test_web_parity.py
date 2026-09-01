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

MODEL_JSON = ROOT / "site" / "model.json"
SCORER = ROOT / "scripts" / "score_web_model.mjs"

pytestmark = [
    pytest.mark.skipif(shutil.which("node") is None, reason="node not installed"),
    pytest.mark.skipif(not MODEL_JSON.exists(), reason="run scripts/export_web_model.py first"),
]


def _random_patients(n: int, seed: int = 0) -> list[dict]:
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
    return out


def _score_js(patients: list[dict]) -> list[float]:
    proc = subprocess.run(
        ["node", str(SCORER)],
        input=json.dumps({"patients": patients}),
        capture_output=True, text=True, cwd=ROOT, check=True,
    )
    return json.loads(proc.stdout)["probabilities"]


def _score_py(patients: list[dict]) -> list[float]:
    import joblib
    model = joblib.load(C.MODELS_DIR / "screening_model.pkl")
    return [
        predict_risk(model, Patient(
            age=p["age"], gender=p["gender"], bmi=p["bmi"],
            hypertension=bool(p["hypertension"]),
            heart_disease=bool(p["heart_disease"]),
            smoking_history=p["smoking_history"],
        ), 0.5)["probability"]
        for p in patients
    ]


def test_js_matches_python_across_the_input_space():
    patients = _random_patients(2000)
    js, py = np.array(_score_js(patients)), np.array(_score_py(patients))
    worst = float(np.abs(js - py).max())
    assert worst < 1e-12, f"JS/Python disagree by {worst:.3e}"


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
