"""Imputation and pooling."""
import numpy as np
import pandas as pd
import pytest

from sugar.missing import impute, nelson_aalen, pool


def test_pool_by_hand():
    # Within 0.04; between var([1, 2, 3]) = 1; total 0.04 + 4/3.
    r = pool([1, 2, 3], [0.04, 0.04, 0.04])
    assert r["estimate"] == pytest.approx(2)
    assert r["se"] ** 2 == pytest.approx(0.04 + 4 / 3)


def test_nelson_aalen_by_hand():
    np.testing.assert_allclose(nelson_aalen([1, 2, 3], [1, 0, 1]), [1 / 3, 1 / 3, 4 / 3])


@pytest.fixture(scope="module")
def gappy():
    """y depends on x. x is missing more often when y is high (missing at random)."""
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.normal(size=n)
    y = x + rng.normal(size=n)
    flag = (x + rng.normal(size=n) > 0).astype(float)
    df = pd.DataFrame({"x": x, "y": y, "flag": flag})
    gone = rng.random(n) < 1 / (1 + np.exp(-2 * y))
    df.loc[gone, "x"] = np.nan
    df.loc[rng.random(n) < 0.1, "flag"] = np.nan
    return df, x


def test_observed_values_untouched_and_imputed_values_plausible(gappy):
    df, _ = gappy
    for z in impute(df, m=2):
        assert z.notna().all().all()
        seen = df["x"].notna()
        np.testing.assert_array_equal(z.loc[seen, "x"], df.loc[seen, "x"])
        assert set(z["flag"]) == {0.0, 1.0}


def test_imputation_corrects_a_biased_mean(gappy):
    df, truth = gappy
    r = pool(*zip(*[(z["x"].mean(), z["x"].var() / len(z)) for z in impute(df, m=5)]))
    assert abs(df["x"].mean() - truth.mean()) > 0.3
    assert r["estimate"] == pytest.approx(truth.mean(), abs=0.08)
