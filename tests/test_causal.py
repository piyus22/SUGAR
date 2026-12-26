"""The causal estimators, on data where the true effect is known."""
import numpy as np
import pandas as pd
import pytest

from sugar.causal import (
    balance, e_value, effects, expit, logistic_fit, pseudo_deaths, quitter_weights, select, years_since_quitting,
)
from sugar.survival import at_times, kaplan_meier


def test_pseudo_values_are_the_outcome_when_nobody_is_censored():
    years, death = np.array([1., 4., 12., 11., 3.]), np.array([1, 1, 1, 0, 1])
    np.testing.assert_allclose(pseudo_deaths(years, death), [1, 1, 0, 0, 1], atol=1e-12)


def test_pseudo_values_average_to_the_kaplan_meier_risk():
    rng = np.random.default_rng(0)
    t, c = rng.exponential(12, 400), rng.uniform(2, 20, 400)
    years, death = np.minimum(t, c), (t <= c).astype(int)
    risk = 1 - at_times(kaplan_meier(years, death), [10], 1.0)[0]
    assert pseudo_deaths(years, death).mean() == pytest.approx(risk, abs=5e-3)


def test_logistic_fit_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(800, 3)), rng.uniform(0.5, 2, 800)
    y = rng.random(800) < expit(x @ [1, -1, 0.5] - 0.5)
    m = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(x, y, sample_weight=w)
    np.testing.assert_allclose(logistic_fit(x, y.astype(float), w, ridge=0), [*m.intercept_, *m.coef_[0]], atol=1e-4)


@pytest.fixture(scope="module")
def world():
    """Sicker people quit more often and die more often. Quitting lowers everyone's log odds of death by 0.8."""
    rng = np.random.default_rng(2)
    n = 40000
    x = rng.normal(size=(n, 2))
    quit = (rng.random(n) < expit(0.9 * x[:, 0] + 0.4 * x[:, 1])).astype(int)
    u = rng.random(n)
    risk = lambda q: expit(-1 + 1.0 * x[:, 0] + 0.5 * x[:, 1] - 0.8 * q)
    death = (u < risk(quit)).astype(int)
    s = quit == 0
    truth = risk(1)[s].mean() - risk(0)[s].mean()
    years = np.where(death == 1, 5.0, 15.0)
    return x, quit, death, years, truth


def difference(x, quit, death, years, method):
    smoking, had_quit = effects(x, quit, death.astype(float), years, death, np.ones(len(x)))[method]
    return had_quit - smoking


def test_adjustment_recovers_an_effect_that_the_raw_comparison_reverses(world):
    x, quit, death, years, truth = world
    assert truth < -0.1
    assert difference(x, quit, death, years, "Unadjusted") > 0
    for m in ("Weighting", "Outcome model", "Doubly robust"):
        assert difference(x, quit, death, years, m) == pytest.approx(truth, abs=0.012)


def test_doubly_robust_survives_one_wrong_model(world, monkeypatch):
    import sugar.causal as causal
    x, quit, death, years, truth = world
    monkeypatch.setattr(causal, "quitter_weights", lambda x, quit, w, cut=None: np.ones(len(x)))
    assert abs(difference(x, quit, death, years, "Weighting") - truth) > 0.05
    assert difference(x, quit, death, years, "Doubly robust") == pytest.approx(truth, abs=0.012)


def test_weights_balance_the_groups(world):
    x, quit, *_ = world
    w = np.ones(len(x))
    b = balance(pd.DataFrame(x, columns=["a", "b"]), quit, w, quitter_weights(x, quit, w))
    assert b["before"].abs().max() > 0.5
    assert b["after"].abs().max() < 0.02


def test_years_since_quitting_uses_the_unit():
    d = pd.DataFrame({"SMQ050Q": [6, 12, 66666, 99999, np.nan], "SMQ050U": [3, 4, np.nan, np.nan, np.nan]})
    np.testing.assert_allclose(years_since_quitting(d), [0.5, 12, 50, np.nan, np.nan])


def test_only_regular_smokers_with_diagnosed_diabetes_are_kept():
    d = pd.DataFrame({
        "group": ["Diagnosed"] * 5 + ["No diabetes"], "SMQ020": [1, 1, 2, 1, 1, 1], "SMQ040": [3, 1, np.nan, 2, 3, 1],
        "SMD030": [18, 16, np.nan, 999, 0, 20], "SMQ050Q": [5.] * 6, "SMQ050U": [4.] * 6, "death": 0, "age": 60,
        "age_diagnosed": 50, "log_cotinine": [np.log(50), 5, 0, 5, 0, 5]})
    c, flow = select(d)
    assert c["quit"].tolist() == [1, 0, 0]
    assert flow["people"].tolist() == [6, 5, 4, 3]
    assert np.isnan(c["age_started"].iloc[2]) and c["nicotine"].iloc[0] == 1


def test_e_value_by_hand():
    assert e_value(2) == pytest.approx(2 + np.sqrt(2))
    assert e_value(0.5) == pytest.approx(e_value(2))
