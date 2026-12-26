import numpy as np
import pandas as pd
import pytest

from sugar.fairness import MIN_CASES, by_group


def people(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.6, n)
    group = pd.Series(rng.choice(["a", "b"], n))
    return rng, p, (rng.random(n) < p).astype(int), pd.DataFrame({"side": group})


def value(t, group, metric, column="estimate"):
    return t[(t["group"] == group) & (t["metric"] == metric)][column].item()


def test_finds_the_group_whose_risk_is_overstated():
    rng, p, y, g = people()
    b = (g["side"] == "b").to_numpy()
    y[b & (rng.random(len(y)) < 0.5)] = 0                     # half of the cases in b never happen
    reps = np.column_stack([np.ones(len(y)), rng.multinomial(len(y), np.full(len(y), 1 / len(y)), 100).T])
    t = by_group(y, p, g, reps, p > 0.3)
    assert value(t, "a", "expected_over_observed") == pytest.approx(1, abs=0.1)
    assert value(t, "b", "expected_over_observed") == pytest.approx(2, abs=0.25)
    assert value(t, "b", "expected_over_observed", "gap_lo") > 0.5
    k = b & (p > 0.3)
    assert value(t, "b", "sensitivity") == pytest.approx(y[k].sum() / y[b].sum())
    assert value(t, "b", "ppv") == pytest.approx(y[k].mean())


def test_weights_count():
    _, p, y, g = people()
    w = np.where(y == 1, 3.0, 1.0)
    t = by_group(y, p, g, np.column_stack([w, w, w]))
    a = (g["side"] == "a").to_numpy()
    assert value(t, "a", "observed") == pytest.approx(np.average(y[a], weights=w[a]))


def test_small_groups_are_counted_but_not_scored():
    _, p, y, g = people()
    few = np.flatnonzero(y == 1)[:MIN_CASES - 1]
    g.loc[few, "side"] = "c"
    g.loc[np.flatnonzero(y == 0)[:200], "side"] = None        # unknown group: left out, never lumped in
    t = by_group(y, p, g, np.ones((len(y), 3)))
    c = t[t["group"] == "c"]
    assert c["metric"].tolist() == ["too few to score"] and c["cases"].item() == MIN_CASES - 1
    assert set(t["group"]) == {"Everyone", "a", "b", "c"}
