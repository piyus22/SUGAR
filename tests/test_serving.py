"""Serving-path regression tests.

Every test here maps to a way the v1 app was wrong. They run against the real
saved pipeline through the same functions the app calls, so a divergence between
training and serving fails CI instead of reaching a user.
"""
import joblib
import pytest

from sugar import config as C
from sugar.serving import (
    GENDER_CHOICES, SMOKING_CHOICES, Patient, build_features, predict_risk,
    sensitivity_to_inputs, validate_against_model,
)

MODEL = C.MODELS_DIR / "screening_model.pkl"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run `make train` first")

BASE = dict(age=55, gender="Female", bmi=31.0, hypertension=True,
            heart_disease=False, smoking_history="never")


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


def _p(**over):
    return Patient(**{**BASE, **over})


# --- the exact v1 bug ------------------------------------------------------- #
def test_gender_moves_the_prediction(model):
    f = predict_risk(model, _p(gender="Female"), 0.5)["probability"]
    m = predict_risk(model, _p(gender="Male"), 0.5)["probability"]
    assert f != m, "gender is being silently dropped — the v1 bug has returned"


def test_smoking_moves_the_prediction(model):
    a = predict_risk(model, _p(smoking_history="never"), 0.5)["probability"]
    b = predict_risk(model, _p(smoking_history="current"), 0.5)["probability"]
    assert a != b, "smoking_history is being silently dropped — the v1 bug has returned"


def test_no_input_field_is_inert(model):
    """Generalised form: every collected field must change some prediction."""
    s = sensitivity_to_inputs(model, _p())
    flat = [f for f, g in s.groupby("field") if g.probability.nunique() == 1]
    assert not flat, f"these inputs do not affect the prediction at all: {flat}"


# --- contract between UI and encoder ---------------------------------------- #
def test_every_ui_option_is_known_to_the_encoder(model):
    validate_against_model(model)  # raises if the UI offers an unseen level


def test_ui_labels_map_to_trained_strings(model):
    ohe = model.named_steps["pre"].named_transformers_["cat"].named_steps["onehot"]
    known = {c for arr in ohe.categories_ for c in arr}
    assert set(GENDER_CHOICES.values()) <= known
    assert set(SMOKING_CHOICES.values()) <= known


def test_patient_accepts_ui_labels_and_normalises_them():
    p = Patient(age=50, gender="Male", bmi=28.0, hypertension=False,
                heart_disease=False, smoking_history="Current smoker")
    assert p.smoking_history == "current"


# --- frame shape ------------------------------------------------------------ #
def test_feature_frame_matches_training_schema():
    X = build_features(_p())
    assert list(X.columns) == C.FEATURE_SETS["screening"]
    assert len(X) == 1


def test_categoricals_are_strings_not_codes():
    X = build_features(_p())
    for col in C.CATEGORICAL_FEATURES:
        assert isinstance(X[col].iloc[0], str), f"{col} must stay a string, not an int code"


def test_no_diagnostic_features_reach_the_screening_model():
    """The deployed model must not be able to read the label-defining columns."""
    X = build_features(_p())
    assert not set(C.DIAGNOSTIC_FEATURES) & set(X.columns)


# --- decision behaviour ----------------------------------------------------- #
def test_flag_follows_the_threshold(model):
    r = predict_risk(model, _p(), 0.0)
    assert r["flagged"]
    assert not predict_risk(model, _p(), 1.01)["flagged"]


def test_risk_rises_with_established_risk_factors(model):
    low = predict_risk(model, _p(age=25, bmi=20.0, hypertension=False), 0.5)["probability"]
    high = predict_risk(model, _p(age=70, bmi=40.0, hypertension=True), 0.5)["probability"]
    assert high > low
