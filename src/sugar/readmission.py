"""Hospital stays with diabetes: cohort, inputs and metrics for 30-day readmission.

Diabetes 130-US hospitals, 1999-2008. One row is a hospital stay and a patient can
have several. The prediction is made at discharge. The data gives no readmission
date, only "<30", ">30" or "NO", so this is classification and not survival analysis.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config as C
from .detection import logit

DATA = Path(os.environ.get("READMISSION_DIR", C.ROOT / "data" / "readmission")) / "diabetic_data.csv"

DIED, HOSPICE = [11, 19, 20, 21], [13, 14]
MEDICINES = ["metformin", "repaglinide", "nateglinide", "glimepiride", "glipizide", "glyburide",
             "pioglitazone", "rosiglitazone", "acarbose", "insulin"]

# ICD-9 ranges, first number up to but not including the second. Groups follow Table 2 of the source paper.
CHAPTERS = {
    "Circulatory": [(390, 460), (785, 786)], "Respiratory": [(460, 520), (786, 787)],
    "Digestive": [(520, 580), (787, 788)], "Genitourinary": [(580, 630), (788, 789)],
    "Diabetes": [(250, 251)], "Injury": [(800, 1000)], "Musculoskeletal": [(710, 740)], "Neoplasm": [(140, 240)],
}
# Conditions looked for in any of the three recorded codes, with their Charlson points.
CONDITIONS = {
    "heart_attack": ([(410, 411), (412, 413)], 1), "heart_failure": ([(428, 429)], 1),
    "vascular_disease": ([(440, 442), (443, 444)], 1), "stroke": ([(430, 439)], 1), "dementia": ([(290, 291)], 1),
    "lung_disease": ([(490, 497)], 1), "liver_disease": ([(571, 572)], 1), "kidney_disease": ([(585, 587)], 2),
    "cancer": ([(140, 173), (174, 196), (200, 209)], 2), "metastatic_cancer": ([(196, 200)], 6),
}

NUMERIC = ["age", "male", "days_in_hospital", "lab_tests", "procedures", "medicines", "diagnoses",
           "outpatient_visits", "emergency_visits", "inpatient_visits", "medicines_changed", "on_diabetes_medicine",
           *CONDITIONS]
CATEGORICAL = ["admission_type", "admission_source", "discharged_to", "main_diagnosis", "second_diagnosis",
               "specialty", "hba1c", "glucose", "insulin"]
COUNTS = ["outpatient_visits", "emergency_visits", "inpatient_visits"]


def icd9_number(code: pd.Series) -> pd.Series:
    """'250.83' -> 250.83. Codes starting with E or V are not diseases and become missing."""
    return pd.to_numeric(code, errors="coerce")


def in_ranges(number: pd.Series, ranges) -> pd.Series:
    return pd.concat([(number >= lo) & (number < hi) for lo, hi in ranges], axis=1).any(axis=1)


def icd9_chapter(code: pd.Series) -> pd.Series:
    n = icd9_number(code)
    out = pd.Series("Other", index=code.index)
    for name, ranges in CHAPTERS.items():
        out[in_ranges(n, ranges)] = name
    out[code.isna()] = "None recorded"
    return out


def load_stays(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return adult stays that could be followed by a readmission, and the counts at each step."""
    raw = pd.read_csv(path or DATA, na_values="?", keep_default_na=False, low_memory=False)
    steps, d = [], raw
    for label, keep in [("All stays with diabetes recorded", slice(None)),
                        ("Left hospital alive", ~raw["discharge_disposition_id"].isin(DIED)),
                        ("Not discharged to hospice", ~raw["discharge_disposition_id"].isin(HOSPICE)),
                        ("Aged 20 or over", ~raw["age"].isin(["[0-10)", "[10-20)"])),
                        ("Sex recorded", raw["gender"] != "Unknown/Invalid")]:
        d = d if isinstance(keep, slice) else d[keep.loc[d.index]]
        steps.append({"step": label, "stays": len(d), "patients": d["patient_nbr"].nunique(),
                      "readmitted_30d": (d["readmitted"] == "<30").mean()})
    return make_features(d).reset_index(drop=True), pd.DataFrame(steps)


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    """Inputs known at discharge. Race is kept for checking fairness and is never an input."""
    x = pd.DataFrame({
        "encounter": d["encounter_id"], "patient": d["patient_nbr"],
        "outcome": (d["readmitted"] == "<30").astype(int), "race": d["race"].fillna("Not recorded"),
        "age": d["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5,
        "male": (d["gender"] == "Male").astype(int),
        "days_in_hospital": d["time_in_hospital"], "lab_tests": d["num_lab_procedures"],
        "procedures": d["num_procedures"], "medicines": d["num_medications"], "diagnoses": d["number_diagnoses"],
        "outpatient_visits": d["number_outpatient"], "emergency_visits": d["number_emergency"],
        "inpatient_visits": d["number_inpatient"],
        "medicines_changed": d[MEDICINES].isin(["Up", "Down"]).sum(axis=1),
        "on_diabetes_medicine": (d["diabetesMed"] == "Yes").astype(int),
        "admission_type": d["admission_type_id"].map({1: "Emergency", 2: "Urgent", 3: "Elective", 7: "Emergency"}).fillna("Unknown"),
        "admission_source": d["admission_source_id"].map(
            {7: "Emergency room", 1: "Referral", 2: "Referral", 3: "Referral",
             4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer", 22: "Transfer", 25: "Transfer"}).fillna("Unknown"),
        "discharged_to": d["discharge_disposition_id"].map(
            {1: "Home", 6: "Home with care", 8: "Home with care", 3: "Nursing facility", 4: "Nursing facility",
             24: "Nursing facility", 2: "Other hospital", 5: "Other hospital", 22: "Rehabilitation", 23: "Long-term care",
             28: "Psychiatric hospital", 7: "Left against advice"}).fillna("Unknown or other"),
        "main_diagnosis": icd9_chapter(d["diag_1"]), "second_diagnosis": icd9_chapter(d["diag_2"]),
        "hba1c": d["A1Cresult"], "glucose": d["max_glu_serum"], "insulin": d["insulin"],
    }, index=d.index)
    common = d["medical_specialty"].value_counts().index[:10]
    x["specialty"] = d["medical_specialty"].where(d["medical_specialty"].isin(common), "Other").where(
        d["medical_specialty"].notna(), "Not recorded")
    codes = [icd9_number(d[c]) for c in ("diag_1", "diag_2", "diag_3")]
    for name, (ranges, _) in CONDITIONS.items():
        x[name] = np.logical_or.reduce([in_ranges(n, ranges) for n in codes]).astype(int)
    return x


def lace_score(x: pd.DataFrame) -> pd.Series:
    """LACE index: length of stay, acute admission, comorbidity, emergency visits (0-19).

    An approximation. Only three diagnosis codes are available for the comorbidity
    part, and emergency visits cover the past year where LACE uses six months.
    """
    days = x["days_in_hospital"]
    length = pd.cut(days, [0, 1, 2, 3, 6, 13, np.inf], labels=[1, 2, 3, 4, 5, 7]).astype(int)
    charlson = 1 + sum(x[c] * points for c, (_, points) in CONDITIONS.items())   # diabetes is 1
    comorbidity = charlson.where(charlson < 4, 5)
    return length + 3 * (x["admission_type"] == "Emergency") + comorbidity + x["emergency_visits"].clip(upper=4)


def patient_weights(patient: pd.Series, n_boot: int = 300, seed: int = 0) -> np.ndarray:
    """Bootstrap whole patients, because stays by one person are alike."""
    pos, ids = pd.factorize(patient)
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).T[pos].astype(float)


def scores(y, p, w=None) -> dict:
    y, p = np.asarray(y), np.asarray(p, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    k = w > 0
    y, p, w = y[k], p[k], w[k]
    line = LogisticRegression(C=np.inf).fit(logit(p)[:, None], y, sample_weight=w)
    return {"roc_auc": roc_auc_score(y, p, sample_weight=w), "pr_auc": average_precision_score(y, p, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w),
            "expected_over_observed": np.average(p, weights=w) / np.average(y, weights=w),
            "calibration_slope": line.coef_[0, 0]}
