"""The ADA comparator scores the published way."""
import pandas as pd

from sugar.clinical import ADA_HIGH_RISK_CUTOFF, ada_flag, ada_risk_score


def _p(**kw):
    return pd.DataFrame([{"age": 30, "gender": "Female", "hypertension": 0, "bmi": 22.0, **kw}])


def test_lowest_risk_patient_scores_zero():
    assert int(ada_risk_score(_p())[0]) == 0


def test_each_item_contributes_its_published_weight():
    assert int(ada_risk_score(_p(gender="Male"))[0]) == 1
    assert int(ada_risk_score(_p(hypertension=1))[0]) == 1
    assert int(ada_risk_score(_p(age=65))[0]) == 3   # 60+
    assert int(ada_risk_score(_p(bmi=45.0))[0]) == 3  # 40+


def test_score_is_monotone_in_age_and_bmi():
    ages = [30, 45, 55, 70]
    assert ada_risk_score(pd.concat([_p(age=a) for a in ages])).is_monotonic_increasing
    bmis = [22.0, 27.0, 33.0, 45.0]
    assert ada_risk_score(pd.concat([_p(bmi=b) for b in bmis])).is_monotonic_increasing


def test_high_risk_flag_fires_at_the_published_cutoff():
    high = _p(age=65, gender="Male", hypertension=1, bmi=32.0)  # 3+1+1+2 = 7
    assert int(ada_risk_score(high)[0]) >= ADA_HIGH_RISK_CUTOFF
    assert int(ada_flag(high)[0]) == 1
    assert int(ada_flag(_p())[0]) == 0
