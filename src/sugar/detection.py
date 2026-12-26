"""Data and metrics for finding undiagnosed diabetes in NHANES.

Population: adults never told they have diabetes, in the fasting subsample (the
only people with both blood tests). Outcome: HbA1c >= 6.5% or fasting glucose
>= 126 mg/dL. Those two tests define the outcome, so they are never inputs.
"""
from __future__ import annotations

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .clinical import _age_points, _bmi_points
from .nhanes import HBA1C_DIABETES, NHANES_DIR, yes_no

GLUCOSE_DIABETES = 126
ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
             4: "Non-Hispanic Black", 5: "Other"}
# Asked the same way in every period, including 2021-2023.
CORE = ["age", "male", "ethnicity", "bmi", "waist", "height", "told_high_bp",
        "education", "income_ratio", "smoking"]
# Not asked, or asked differently, in 2021-2023.
FULL = CORE + ["family_history", "gestational", "active", "leisure_active"]

KAGGLE = {
    "demographics_clean.csv": ["SEQN_new", "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "RIDEXPRG",
                               "DMDEDUC2", "INDFMPIR", "SDMVSTRA", "SDMVPSU"],
    "questionnaire_clean.csv": ["SEQN_new", "DIQ010", "BPQ020", "MCQ300C", "RHQ162", "PAQ605", "PAQ620",
                                "PAQ635", "PAQ650", "PAQ665"],
    "response_clean.csv": ["SEQN_new", "LBXGH", "LBXGLU", "BMXBMI", "BMXWAIST", "BMXHT"],
    "weights_clean.csv": ["SEQN_new", "WTSAF2YR"],
}
SMQ = {5: "SMQ_E", 6: "SMQ_F", 7: "SMQ_G", 8: "SMQ_H", 9: "SMQ_I", 10: "SMQ_J"}
LATEST = ["DEMO_L", "DIQ_L", "GHB_L", "GLU_L", "BMX_L", "BPQ_L", "SMQ_L"]


def smoking_status(df: pd.DataFrame) -> pd.Series:
    """0 never (under 100 cigarettes), 1 former, 2 current."""
    s = pd.Series(np.nan, index=df.index)
    s[df["SMQ020"] == 2] = 0
    s[(df["SMQ020"] == 1) & (df["SMQ040"] == 3)] = 1
    s[(df["SMQ020"] == 1) & df["SMQ040"].isin([1, 2])] = 2
    return s


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per person with inputs, outcome, eligibility and survey design."""
    d = pd.DataFrame({
        "cycle": raw["SDDSRVYR"].astype(int),
        "stratum": raw["SDMVSTRA"], "psu": raw["SDMVPSU"], "weight": raw["WTSAF2YR"].fillna(0),
        "age": raw["RIDAGEYR"].clip(upper=80), "male": (raw["RIAGENDR"] == 1).astype(int),
        "ethnicity": pd.Categorical(raw["RIDRETH1"].map(ETHNICITY), categories=list(ETHNICITY.values())),
        "bmi": raw["BMXBMI"], "waist": raw["BMXWAIST"], "height": raw["BMXHT"],
        "told_high_bp": yes_no(raw["BPQ020"]),
        "education": raw["DMDEDUC2"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4}),
        "income_ratio": raw["INDFMPIR"], "smoking": smoking_status(raw),
    }, index=raw.index)
    if "MCQ300C" in raw:
        d["family_history"] = yes_no(raw["MCQ300C"])
        # Only asked of women who had been pregnant; everyone else has had none.
        d["gestational"] = (raw["RHQ162"] == 1).astype(float)
        activity = raw[["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"]]
        d["active"] = (activity == 1).any(axis=1).astype(float)
        d["leisure_active"] = (activity[["PAQ650", "PAQ665"]] == 1).any(axis=1).astype(float)
    d["eligible"] = ((raw["RIDAGEYR"] >= 20) & (raw["RIDEXPRG"] != 1) & (d["weight"] > 0)
                     & raw["DIQ010"].isin([2, 3]) & raw["LBXGH"].notna() & raw["LBXGLU"].notna())
    d["outcome"] = ((raw["LBXGH"] >= HBA1C_DIABETES) | (raw["LBXGLU"] >= GLUCOSE_DIABETES)).astype(int)
    return d


def read_xpt(path: Path) -> pd.DataFrame:
    """CDC files. The SAS format stores zero as a tiny positive number."""
    d = pd.read_sas(path, format="xport")
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num].abs() < 1e-70, 0)
    return d


def load_detection(folder: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2007-2018 from the Kaggle copy, and 2021-2023 from CDC."""
    folder = Path(folder or NHANES_DIR)
    parts = [pd.read_csv(folder / f, usecols=c, low_memory=False) for f, c in KAGGLE.items()]
    raw = reduce(lambda a, b: a.merge(b, on="SEQN_new", how="left", validate="one_to_one"), parts)
    raw = raw[raw["SDDSRVYR"].between(5, 10)]
    smq = pd.concat([read_xpt(folder / "cdc" / f"{f}.xpt")[["SEQN", "SMQ020", "SMQ040"]] for f in SMQ.values()])
    raw = raw.merge(smq, on="SEQN", how="left", validate="one_to_one")
    latest = reduce(lambda a, b: a.merge(b, on="SEQN", how="left", validate="one_to_one"),
                    [read_xpt(folder / "cdc" / f"{f}.xpt") for f in LATEST])
    return make_features(raw), make_features(latest)


def full_ada_score(d: pd.DataFrame) -> pd.Series:
    """ADA risk test with all seven items (0-10). Unanswered items score zero."""
    return (_age_points(d["age"]) + d["male"] + d["gestational"].fillna(0) + d["family_history"].fillna(0)
            + d["told_high_bp"].fillna(0) + (1 - d["active"]) + _bmi_points(d["bmi"].fillna(25))).astype(int)


def reduced_ada_score(d: pd.DataFrame) -> pd.Series:
    """The four items available in every period (0-8)."""
    return (_age_points(d["age"]) + d["male"] + d["told_high_bp"].fillna(0)
            + _bmi_points(d["bmi"].fillna(25))).astype(int)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def weighted_metrics(y, p, w) -> dict:
    """Discrimination and calibration for the US population, not the sample."""
    y, p, w = np.asarray(y), np.asarray(p, float), np.asarray(w, float)
    k = w > 0
    y, p, w = y[k], p[k], w[k]
    # Slope 1 is ideal; below 1 means predictions are too extreme (overfitting).
    m = LogisticRegression(C=np.inf).fit(logit(p)[:, None], y, sample_weight=w / w.mean())
    return {"roc_auc": roc_auc_score(y, p, sample_weight=w),
            "pr_auc": average_precision_score(y, p, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w),
            "expected_over_observed": np.average(p, weights=w) / np.average(y, weights=w),
            "calibration_slope": m.coef_[0, 0]}


def at_threshold(y, flag, w) -> dict:
    """What a screening rule does per 1,000 adults with no diagnosis."""
    y, flag, w = np.asarray(y, bool), np.asarray(flag, bool), np.asarray(w, float)
    total, tp, flagged = w.sum(), w[flag & y].sum(), w[flag].sum()
    return {"flagged": flagged / total, "sensitivity": tp / w[y].sum(),
            "specificity": w[~flag & ~y].sum() / w[~y].sum(), "ppv": tp / flagged,
            "found_per_1000": 1000 * tp / total, "tests_per_case": flagged / tp}


def net_benefit(y, p, w, thresholds) -> np.ndarray:
    """True positives minus false positives, the latter weighted by the threshold odds."""
    y, p, w = np.asarray(y, bool), np.asarray(p, float), np.asarray(w, float) / np.sum(w)
    return np.array([w[(p >= t) & y].sum() - w[(p >= t) & ~y].sum() * t / (1 - t) for t in thresholds])
