"""Outcome, inputs and weighted metrics for the undiagnosed diabetes model."""
import numpy as np
import pandas as pd
import pytest

from sugar.detection import (
    CORE, FULL, at_threshold, full_ada_score, make_features, net_benefit, smoking_status, weighted_metrics,
)


def _raw(**over):
    row = dict(SDDSRVYR=8, SDMVSTRA=1, SDMVPSU=1, WTSAF2YR=100.0, RIDAGEYR=45, RIAGENDR=1, RIDRETH1=3,
               RIDEXPRG=np.nan, BMXBMI=27.0, BMXWAIST=95.0, BMXHT=175.0, BPQ020=2, DMDEDUC2=4, INDFMPIR=2.0,
               SMQ020=2, SMQ040=np.nan, DIQ010=2, LBXGH=5.4, LBXGLU=95.0, MCQ300C=2, RHQ162=np.nan,
               PAQ605=2, PAQ620=2, PAQ635=2, PAQ650=2, PAQ665=1)
    return {**row, **over}


def test_outcome_and_eligibility():
    d = make_features(pd.DataFrame([
        _raw(), _raw(LBXGH=6.5), _raw(LBXGLU=126), _raw(DIQ010=1, LBXGH=8), _raw(LBXGLU=np.nan), _raw(WTSAF2YR=np.nan)]))
    assert d["outcome"].tolist()[:3] == [0, 1, 1]
    assert d["eligible"].tolist() == [True, True, True, False, False, False]


def test_blood_tests_are_never_inputs():
    a, b = make_features(pd.DataFrame([_raw(), _raw(LBXGH=9, LBXGLU=300)]))[FULL].to_dict("records")
    assert a == b and set(CORE) <= set(FULL)


def test_full_ada_score():
    low = _raw(RIDAGEYR=30, RIAGENDR=2, BMXBMI=22)
    high = _raw(RIDAGEYR=65, RIAGENDR=2, BMXBMI=41, BPQ020=1, MCQ300C=1, RHQ162=1, PAQ665=2)
    assert full_ada_score(make_features(pd.DataFrame([low, high]))).tolist() == [0, 10]


def test_smoking_status():
    d = pd.DataFrame({"SMQ020": [2, 1, 1, 1, 9], "SMQ040": [np.nan, 3, 1, 2, np.nan]})
    np.testing.assert_array_equal(smoking_status(d), [0, 1, 2, 2, np.nan])


def test_weights_equal_repeated_rows():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.6, 400)
    y, w = (rng.random(400) < p).astype(int), rng.integers(1, 5, 400)
    a = weighted_metrics(y, p, w)
    b = weighted_metrics(np.repeat(y, w), np.repeat(p, w), np.ones(w.sum()))
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-3)


def test_screening_counts_and_net_benefit_by_hand():
    y, flag = [1, 1, 0, 0, 0], [1, 0, 1, 0, 0]
    r = at_threshold(y, flag, np.ones(5))
    assert (r["sensitivity"], r["ppv"], r["tests_per_case"]) == (0.5, 0.5, 2.0)
    assert r["specificity"] == pytest.approx(2 / 3)
    # Threshold 0.2: one true positive minus one false positive at odds 0.25, over 5 people.
    assert net_benefit(y, np.array(flag) * 0.5, np.ones(5), [0.2])[0] == pytest.approx((1 - 0.25) / 5)
