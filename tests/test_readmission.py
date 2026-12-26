"""Checks on made-up hospital stays; the real file is not in the repository."""
import numpy as np
import pandas as pd
import pytest

from sugar.readmission import (
    CATEGORICAL, MEDICINES, NUMERIC, icd9_chapter, lace_score, load_stays, patient_weights,
)


def stay(**changes) -> dict:
    row = {"encounter_id": 1, "patient_nbr": 1, "race": "Caucasian", "gender": "Male", "age": "[60-70)",
           "admission_type_id": 1, "discharge_disposition_id": 1, "admission_source_id": 7, "time_in_hospital": 5,
           "medical_specialty": "Cardiology", "num_lab_procedures": 40, "num_procedures": 1, "num_medications": 12,
           "number_outpatient": 0, "number_emergency": 2, "number_inpatient": 1, "diag_1": "428", "diag_2": "250.83",
           "diag_3": "V45", "number_diagnoses": 9, "max_glu_serum": "None", "A1Cresult": ">8", "change": "Ch",
           "diabetesMed": "Yes", "readmitted": "<30", **dict.fromkeys(MEDICINES, "No"), "insulin": "Up"}
    return {**row, **changes}


@pytest.fixture
def load(tmp_path):
    def build(rows):
        path = tmp_path / "stays.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return load_stays(path)
    return build


def test_people_who_could_not_return_are_left_out(load):
    d, flow = load([stay(), stay(discharge_disposition_id=11), stay(discharge_disposition_id=13),
                    stay(age="[0-10)"), stay(gender="Unknown/Invalid")])
    assert len(d) == 1
    assert flow["stays"].tolist() == [5, 4, 3, 2, 1]


def test_only_readmission_within_30_days_counts(load):
    d, _ = load([stay(readmitted="<30"), stay(readmitted=">30"), stay(readmitted="NO")])
    assert d["outcome"].tolist() == [1, 0, 0]


def test_none_means_not_measured_and_question_mark_means_missing(load):
    d, _ = load([stay(A1Cresult="None", medical_specialty="?", race="?")])
    assert d.loc[0, ["hba1c", "specialty", "race"]].tolist() == ["None", "Not recorded", "Not recorded"]
    assert d[NUMERIC + CATEGORICAL].notna().all(axis=None)


def test_outcome_race_and_identifiers_are_not_inputs():
    assert not {"outcome", "race", "patient", "encounter"} & set(NUMERIC + CATEGORICAL)


def test_icd9_groups():
    codes = pd.Series(["428", "785", "250.02", "486", "V45", "E888", "197", None])
    assert icd9_chapter(codes).tolist() == ["Circulatory", "Circulatory", "Diabetes", "Respiratory",
                                            "Other", "Other", "Neoplasm", "None recorded"]


def test_lace_by_hand(load):
    # 5 days = 4, emergency = 3, diabetes + heart failure = 2, two emergency visits = 2.
    d, _ = load([stay()])
    assert lace_score(d).tolist() == [11]


def test_bootstrap_keeps_a_patients_stays_together():
    w = patient_weights(pd.Series([7, 7, 8, 9]), n_boot=50)
    assert (w[0] == w[1]).all()
    assert (w[[0, 2, 3]].sum(0) == 3).all()
    assert np.ptp(w) > 0
