"""Metric implementations, checked against cases with known answers."""
import numpy as np

from sugar.evaluate import (
    decision_curve, expected_calibration_error, evaluate, threshold_sweep,
)


def test_perfect_model_scores_perfectly():
    y = np.array([0, 0, 1, 1])
    r = evaluate(y, np.array([0.01, 0.02, 0.98, 0.99]), 0.5)
    assert r["roc_auc"] == 1.0
    assert r["recall"] == 1.0
    assert r["precision"] == 1.0


def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = rng.binomial(1, p)
    assert expected_calibration_error(y, p, n_bins=10) < 0.01


def test_ece_catches_systematic_inflation():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.5, 100_000)
    y = rng.binomial(1, p / 3)  # true risk is a third of what is claimed
    assert expected_calibration_error(y, p, n_bins=10) > 0.10


def test_net_benefit_of_treat_none_is_zero():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 1000)
    dca = decision_curve(y, rng.uniform(0, 1, 1000))
    assert (dca.net_benefit_none == 0).all()


def test_net_benefit_at_prevalence_matches_treat_all():
    """At pt = prevalence, treating everyone has exactly zero net benefit."""
    rng = np.random.default_rng(0)
    prev = 0.1
    y = rng.binomial(1, prev, 200_000)
    dca = decision_curve(y, rng.uniform(0, 1, 200_000), thresholds=np.array([y.mean()]))
    assert abs(float(dca.net_benefit_all.iloc[0])) < 1e-9


def test_recall_is_monotonically_non_increasing_in_threshold():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 5000)
    p = np.clip(y * 0.4 + rng.uniform(0, 0.6, 5000), 0, 1)
    rec = threshold_sweep(y, p).recall.to_numpy()
    assert np.all(np.diff(rec) <= 1e-12)
