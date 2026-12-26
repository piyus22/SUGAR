"""Neural Cox loss, baseline hazard and survival metrics."""
import numpy as np
import pandas as pd
import pytest

from sugar.neural import DeepSurv, cox_loss_and_gradient
from sugar.survival_ml import GRID, Scorer, breslow, survival_from_risk


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 3))
    risk = x[:, 0] + 0.8 * np.abs(x[:, 1])
    t = rng.exponential(12 / np.exp(risk))
    return x, risk, pd.DataFrame({"time10": np.minimum(np.ceil(t * 4) / 4, 10), "event10": (t <= 10).astype(int)})


def test_loss_by_hand():
    # Deaths at 1 (both at risk) and at 2 (only the second left): log 2 + 0, over 2 deaths.
    loss, _ = cox_loss_and_gradient(np.zeros(2), np.array([1.0, 2.0]), np.array([1, 1]))
    assert loss == pytest.approx(np.log(2) / 2)


def test_gradient_matches_finite_differences_with_ties():
    rng = np.random.default_rng(1)
    r, t, e = rng.normal(size=40), rng.integers(1, 8, 40).astype(float), rng.integers(0, 2, 40)
    _, g = cox_loss_and_gradient(r, t, e)
    step = 1e-5 * np.eye(40)
    num = [(cox_loss_and_gradient(r + h, t, e)[0] - cox_loss_and_gradient(r - h, t, e)[0]) / 2e-5 for h in step]
    np.testing.assert_allclose(g, num, atol=1e-7)


def test_network_gradient_matches_finite_differences(sim):
    x, _, d = sim
    x, t, e = x[:60], d["time10"].to_numpy()[:60], d["event10"].to_numpy()[:60]
    net = DeepSurv(hidden=(5, 4), dropout=0.0, epochs=1).fit(x, t, e)
    r, cache = net._forward(x)
    gw, _ = net._backward(cache, cox_loss_and_gradient(r, t, e)[1])
    for layer in range(3):
        net.w[layer][0, 0] += 1e-5
        up = cox_loss_and_gradient(net.predict(x), t, e)[0]
        net.w[layer][0, 0] -= 2e-5
        down = cox_loss_and_gradient(net.predict(x), t, e)[0]
        net.w[layer][0, 0] += 1e-5
        assert gw[layer][0, 0] == pytest.approx((up - down) / 2e-5, abs=1e-6)


def test_network_learns_a_curve_a_line_cannot(sim):
    x, risk, d = sim
    net = DeepSurv(epochs=80, learning_rate=5e-3, batch_size=256, dropout=0.0).fit(x, d["time10"], d["event10"])
    line = x[:, 0]
    assert np.corrcoef(net.predict(x), risk)[0, 1] > np.corrcoef(line, risk)[0, 1] + 0.05


def test_true_risk_gives_calibrated_curves(sim):
    _, risk, d = sim
    s = survival_from_risk(risk, breslow(risk, d["time10"], d["event10"]))
    scorer = Scorer(d)
    got = scorer.score(scorer.prepare(s), np.ones(len(d)))
    assert got["expected_over_observed"] == pytest.approx(1, abs=0.05)
    assert s.shape == (1500, len(GRID)) and (np.diff(s, axis=1) <= 1e-12).all()


def test_c_index_matches_library(sim):
    metrics = pytest.importorskip("sksurv.metrics")
    x, _, d = sim
    risk = x[:, 0]
    s = survival_from_risk(risk, breslow(risk, d["time10"], d["event10"]))
    scorer = Scorer(d)
    ours = scorer.score(scorer.prepare(s), np.ones(len(d)))
    lib = metrics.concordance_index_censored(d["event10"].astype(bool), d["time10"], risk)[0]
    assert ours["c_index"] == pytest.approx(lib, abs=2e-3)
