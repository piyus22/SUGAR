"""The audit's central claims, asserted so they cannot silently rot."""
import numpy as np
import pandas as pd
import pytest

from sugar import config as C
from sugar.audit import audit_feature, joint_determinism, leakage_audit
from sugar.data import assign_cohort, rule_only_prediction


def test_diagnostic_features_flagged_as_leaky(raw):
    rep = leakage_audit(raw, C.TARGET).set_index("feature")
    for f in C.DIAGNOSTIC_FEATURES:
        assert rep.loc[f, "leaks"], f"{f} should be flagged as label-determining"
        assert rep.loc[f, "severity"] in ("high", "critical")


def test_screening_features_are_not_leaky(raw):
    rep = leakage_audit(raw, C.TARGET).set_index("feature")
    for f in C.SCREENING_FEATURES:
        assert not rep.loc[f, "leaks"], f"{f} unexpectedly determines the label"


def test_partition_is_exactly_deterministic(raw):
    """The claim is 100%/0% purity, not 'nearly'. Assert the strong version."""
    j = joint_determinism(raw, C.TARGET, C.DIAGNOSTIC_FEATURES)
    assert j["purity_positive"] == 1.0
    assert j["purity_negative"] == 0.0
    assert j["frac_determined"] > 0.60


def test_cohort_assignment_matches_labels(raw):
    coh = assign_cohort(raw)
    assert raw.loc[coh == "deterministic_positive", C.TARGET].eq(1).all()
    assert raw.loc[coh == "deterministic_negative", C.TARGET].eq(0).all()


def test_rule_baseline_is_perfectly_precise(raw):
    """The zero-ML rule never produces a false positive — that is the whole point."""
    pred = rule_only_prediction(raw)
    fp = ((pred == 1) & (raw[C.TARGET] == 0)).sum()
    assert fp == 0
    assert pred.sum() > 0


def test_audit_detects_injected_leak():
    """A synthetic leak the audit must catch, so the detector is tested independently."""
    rng = np.random.default_rng(0)
    n = 5_000
    y = rng.binomial(1, 0.2, n)
    df = pd.DataFrame({
        "noise": rng.normal(size=n),
        "leak": np.where(y == 1, rng.choice([90, 95], n), rng.choice([10, 15], n)),
        "target": y,
    })
    rep = leakage_audit(df, "target").set_index("feature")
    assert rep.loc["leak", "leaks"]
    assert rep.loc["leak", "frac_rows_determined"] == pytest.approx(1.0)
    assert not rep.loc["noise", "leaks"]


def test_audit_clean_dataset_reports_nothing():
    """No false alarm on a dataset with signal but no determinism."""
    rng = np.random.default_rng(1)
    n = 5_000
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "target": rng.binomial(1, 1 / (1 + np.exp(-x)))})
    rep = leakage_audit(df, "target").set_index("feature")
    assert not rep.loc["x", "leaks"]


def test_rule_against_lightgbm_on_same_test_rows():
    """The headline claim, asserted on identical rows and against both models.

    An earlier version scored a fixed-setting LightGBM and called it "tuned". The
    rule beats that model on accuracy and F1, but beats the model that really was
    tuned on accuracy only; on F1 the tuned model is level or slightly ahead.
    """
    from sklearn.metrics import accuracy_score, f1_score

    from sugar.features import get_xy
    from sugar.models import build_model, make_split

    df = pd.read_csv(C.DATA_RAW)
    X, y = get_xy(df, "all")
    split = make_split(X, y)
    rule = rule_only_prediction(df.loc[split.X_test.index])

    def predict(X_fit, y_fit, **params):
        m = build_model(list(X.columns), balance="smote", **params).fit(X_fit, y_fit)
        return (m.predict_proba(split.X_test)[:, 1] >= 0.5).astype(int)

    fixed = predict(split.X_train, split.y_train)
    tuned = predict(pd.concat([split.X_train, split.X_val]),
                    pd.concat([split.y_train, split.y_val]), **C.V1_TUNED_PARAMS)

    acc = lambda p: accuracy_score(split.y_test, p)  # noqa: E731
    f1 = lambda p: f1_score(split.y_test, p)         # noqa: E731
    assert acc(rule) >= acc(fixed) and f1(rule) >= f1(fixed)
    assert acc(rule) >= acc(tuned)
    assert abs(f1(rule) - f1(tuned)) < 0.005
