"""Survival estimators against hand-worked answers and an independent library."""
import numpy as np
import pandas as pd
import pytest

from sugar.nhanes import build_cohort, diabetes_group, pooled_weight
from sugar.survival import at_times, cumulative_incidence, kaplan_meier, logrank_test, replicate_weights


@pytest.fixture
def sim():
    rng = np.random.default_rng(0)
    n = 3000
    t, c = rng.exponential(10, n), rng.uniform(0, 15, n)
    cause = np.where(t <= c, rng.integers(1, 3, n), 0)
    return np.ceil(np.minimum(t, c) * 12) / 12, cause, rng.integers(1, 5, n)


def test_kaplan_meier_by_hand():
    # 5 at risk: death at 1 -> 4/5. Censored at 2. Death at 3 with 3 left -> 2/3.
    s = kaplan_meier([1, 2, 3, 4, 5], [1, 0, 1, 0, 0])
    assert s[1] == pytest.approx(0.8)
    assert s[2] == pytest.approx(0.8)
    assert s[3] == pytest.approx(0.8 * 2 / 3)


def test_integer_weights_equal_repeated_rows(sim):
    t, cause, w = sim
    a = kaplan_meier(t, cause > 0, w)
    b = kaplan_meier(np.repeat(t, w), np.repeat(cause > 0, w))
    np.testing.assert_allclose(a, b)


def test_kaplan_meier_matches_lifelines(sim):
    lifelines = pytest.importorskip("lifelines")
    t, cause, w = sim
    k = lifelines.KaplanMeierFitter().fit(t, cause > 0, weights=w)
    ours = kaplan_meier(t, cause > 0, w)
    np.testing.assert_allclose(ours, k.survival_function_at_times(ours.index), atol=1e-10)


def test_causes_and_survival_add_to_one(sim):
    t, cause, w = sim
    cif = cumulative_incidence(t, cause, w)
    np.testing.assert_allclose(cif.sum(axis=1) + kaplan_meier(t, cause > 0, w), 1)


def test_censoring_other_causes_overstates_risk(sim):
    t, cause, w = sim
    naive = 1 - kaplan_meier(t, cause == 1, w).iloc[-1]
    assert naive > cumulative_incidence(t, cause, w)[1].iloc[-1]


def test_curve_reads_as_a_step_function():
    s = pd.Series([0.8, 0.5], index=[1.0, 3.0])
    np.testing.assert_allclose(at_times(s, [0, 1, 2.9, 3, 9], 1.0), [1, 0.8, 0.8, 0.5, 0.5])


def test_replicates_keep_the_total_weight_on_average():
    df = pd.DataFrame({"stratum": np.repeat([1, 1, 2, 2, 2], 20),
                       "psu": np.repeat([1, 2, 1, 2, 3], 20), "weight": 1.0})
    r = replicate_weights(df, 4000)
    assert r.sum(0).mean() == pytest.approx(100, rel=0.02)


def test_a_stratum_with_one_cluster_is_refused():
    with pytest.raises(ValueError):
        replicate_weights(pd.DataFrame({"stratum": [1, 1], "psu": [1, 1], "weight": [1, 1]}), 5)


@pytest.mark.parametrize("ratio,different", [(1.0, False), (2.0, True)])
def test_logrank_detects_only_a_real_difference(ratio, different):
    rng = np.random.default_rng(3)
    n = 4000
    g = rng.integers(0, 2, n)
    t = rng.exponential(10 / np.where(g == 1, ratio, 1.0))
    df = pd.DataFrame({"years": np.minimum(t, 8), "death": (t < 8).astype(int), "group": g,
                       "stratum": rng.integers(0, 20, n), "psu": rng.integers(0, 2, n),
                       "weight": rng.uniform(1, 3, n)})
    assert (logrank_test(df, replicate_weights(df, 200))["p"] < 0.01) == different


def _raw(**over):
    row = dict(SEQN_new="C-1", ELIGSTAT=1, MORTSTAT=0, UCOD_LEADING=np.nan, PERMTH_EXM=120,
               SDDSRVYR=3, RIDSTATR=2, RIDAGEYR=50, RIAGENDR=1, RIDRETH1=3, INDFMPIR=2.0,
               RIDEXPRG=np.nan, SDMVPSU=1, SDMVSTRA=30, WTMEC2YR=1000.0, WTMEC4YR=np.nan,
               LBXGH=5.4, BMXBMI=27.0, DIQ010=2, DID040=np.nan, DMDEDUC2=4,
               VNAVEBPXSY=120.0, LBXTC=190.0, LBDHDD=50.0, LBXCOT=0.05, BPQ020=2,
               MCQ160B=2, MCQ160C=2, MCQ160E=2, MCQ160F=2, MCQ220=2)
    return {**row, **over}


def test_cohort_rules_and_flow():
    raw = pd.DataFrame([_raw(), _raw(RIDAGEYR=19), _raw(SDDSRVYR=-1), _raw(ELIGSTAT=3),
                        _raw(RIDEXPRG=1), _raw(LBXGH=np.nan), _raw(DIQ010=9),
                        _raw(MORTSTAT=1, PERMTH_EXM=0, UCOD_LEADING=1)])
    df, flow = build_cohort(raw)
    assert len(df) == 2 and flow["n"].is_monotonic_decreasing
    assert df["years"].min() > 0
    assert df["cause"].tolist() == [0, 1]


def test_groups_and_weights():
    raw = pd.DataFrame([_raw(), _raw(LBXGH=6.5), _raw(DIQ010=1), _raw(DIQ010=3),
                        _raw(SDDSRVYR=1, WTMEC4YR=600.0)])
    assert diabetes_group(raw).tolist() == ["No diabetes", "Undiagnosed", "Diagnosed",
                                            "No diabetes", "No diabetes"]
    assert pooled_weight(raw).tolist() == [100, 100, 100, 100, 120]


def test_delayed_entry_by_hand():
    # The third person joins after time 1, so the first death has 2 at risk, not 3.
    s = kaplan_meier([1, 2, 3], [1, 0, 1], entry=[0, 0, 1])
    assert s[1] == pytest.approx(0.5)
    assert s[3] == pytest.approx(0.0)


def test_delayed_entry_removes_immortal_time_bias():
    # Everyone's true survival is exponential; people are only seen if they
    # survive until a random entry time.
    rng = np.random.default_rng(4)
    t, entry = rng.exponential(10, 40000), rng.uniform(0, 15, 40000)
    seen = t > entry
    t, entry = t[seen], entry[seen]
    truth, event = np.exp(-1), np.ones(len(t), int)
    naive = at_times(kaplan_meier(t, event), [10], 1.0)[0]
    right = at_times(kaplan_meier(t, event, entry=entry), [10], 1.0)[0]
    assert naive > truth + 0.1
    assert right == pytest.approx(truth, abs=0.02)


def test_age_at_diagnosis_codes():
    raw = pd.DataFrame([_raw(DIQ010=1, DID040=v) for v in (40, 666, 999, 85)] + [_raw(DID040=40)])
    got = build_cohort(raw)[0]["age_diagnosed"]
    np.testing.assert_array_equal(got, [40, 0, np.nan, 50, np.nan])


def test_unknown_answers_stay_unknown():
    raw = pd.DataFrame([_raw(), _raw(MCQ160E=1, MCQ160B=9), _raw(MCQ160B=9), _raw(MCQ220=7)])
    df = build_cohort(raw)[0]
    np.testing.assert_array_equal(df["heart_or_stroke"], [0, 1, np.nan, 0])
    np.testing.assert_array_equal(df["cancer"], [0, 0, 0, np.nan])
