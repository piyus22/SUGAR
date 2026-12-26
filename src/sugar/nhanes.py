"""Build the NHANES survival cohort.

Source: NHANES 1988-2018 (Kaggle ``nguyenvy/nhanes-19882018``, CC BY 4.0), a
harmonised copy of the CDC survey linked to death records up to 31 Dec 2019.
Data-use terms: statistical analysis only, and no attempt to identify anyone.

Time zero is the examination, because that is when HbA1c was measured. Follow-up
that starts at the earlier interview would credit people with time in which their
diabetes group was not yet known.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

NHANES_DIR = Path(os.environ.get("NHANES_DIR", C.ROOT / "data" / "nhanes"))
N_CYCLES = 10                 # 1999-2000 to 2017-2018
COTININE_SMOKER = 10.0        # ng/mL; at or above this counts as a current smoker
HBA1C_DIABETES = C.ADA_HBA1C_DIAGNOSTIC
GROUPS = ["No diabetes", "Undiagnosed", "Diagnosed"]

COLUMNS = {
    "mortality_clean.csv": ["SEQN_new", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_EXM"],
    "demographics_clean.csv": ["SEQN_new", "SDDSRVYR", "RIDSTATR", "RIDAGEYR", "RIAGENDR",
                               "RIDRETH1", "INDFMPIR", "DMDEDUC2", "RIDEXPRG", "SDMVPSU", "SDMVSTRA",
                               "WTMEC2YR", "WTMEC4YR"],
    "response_clean.csv": ["SEQN_new", "LBXGH", "BMXBMI", "VNAVEBPXSY", "LBXTC", "LBDHDD"],
    "questionnaire_clean.csv": ["SEQN_new", "DIQ010", "DID040", "BPQ020", "MCQ160B", "MCQ160C",
                                "MCQ160E", "MCQ160F", "MCQ220"],
    "chemicals_clean.csv": ["SEQN_new", "LBXCOT"],
}


def load_raw_nhanes(folder: Path | None = None) -> pd.DataFrame:
    """Join the modules on ``SEQN_new``.

    ``SEQN`` alone is not unique: NHANES III and the continuous survey reuse it.
    """
    folder = Path(folder or NHANES_DIR)
    out = None
    for name, cols in COLUMNS.items():
        part = pd.read_csv(folder / name, usecols=cols, low_memory=False)
        out = part if out is None else out.merge(part, on="SEQN_new", how="outer",
                                                 validate="one_to_one")
    return out


def yes_no(s: pd.Series) -> pd.Series:
    """Survey answers as 1/0. Refused (7) and don't know (9) become missing."""
    return s.map({1: 1.0, 2: 0.0})


def heart_or_stroke(df: pd.DataFrame) -> pd.Series:
    """Ever told of heart failure, coronary disease, heart attack or stroke.

    One yes is enough. Without a yes, any unanswered item leaves it unknown.
    """
    items = df[["MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]].apply(yes_no)
    return items.max(axis=1).where((items == 1).any(axis=1) | items.notna().all(axis=1))


def pooled_weight(df: pd.DataFrame) -> pd.Series:
    """Examination weight for all ten cycles pooled.

    CDC guidance: use the four-year weight for 1999-2002 and the two-year weight
    afterwards, each scaled by its share of the pooled period.
    """
    early = df["SDDSRVYR"].isin([1, 2])
    return pd.Series(np.where(early, df["WTMEC4YR"] * 2 / N_CYCLES,
                              df["WTMEC2YR"] / N_CYCLES), index=df.index)


def diabetes_group(df: pd.DataFrame) -> pd.Series:
    """Diagnosed (self-report), undiagnosed (HbA1c >= 6.5% only), or neither.

    Survey definition from one HbA1c test. Fasting glucose is left out because
    only a subsample fasted, and that subsample needs different weights.
    """
    g = np.select([df["DIQ010"] == 1, df["LBXGH"] >= HBA1C_DIABETES],
                  ["Diagnosed", "Undiagnosed"], "No diabetes")
    return pd.Series(pd.Categorical(g, categories=GROUPS, ordered=True), index=df.index)


def age_at_diagnosis(df: pd.DataFrame) -> pd.Series:
    """Age when first told of diabetes, from recall (missing if not known).

    666 means "less than one year old" and 999 "don't know". Ages above the
    recorded age occur only because age itself is top-coded, so they are capped.
    """
    known = df["DID040"].replace({666: 0}).where(lambda x: x < 120)
    return known.clip(upper=df["RIDAGEYR"].clip(upper=80)).where(df["DIQ010"] == 1)


def build_cohort(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the eligibility rules in order; return the cohort and its flow table."""
    steps = [
        ("Adults aged 20+ in NHANES 1999-2018",
         lambda d: (d["SDDSRVYR"] > 0) & (d["RIDAGEYR"] >= 20)),
        ("Eligible for death-record linkage", lambda d: d["ELIGSTAT"] == 1),
        ("Examined, with weight and follow-up",
         lambda d: (d["RIDSTATR"] == 2) & (d["WTMEC2YR"] > 0) & d["PERMTH_EXM"].notna()),
        ("Not pregnant at examination", lambda d: d["RIDEXPRG"] != 1),
        ("Answered the diabetes question", lambda d: d["DIQ010"].isin([1, 2, 3])),
        ("HbA1c measured", lambda d: d["LBXGH"].notna()),
    ]
    df, flow = raw, []
    for label, keep in steps:
        df = df[keep(df)]
        flow.append({"step": label, "n": len(df), "deaths": int((df["MORTSTAT"] == 1).sum())})

    out = pd.DataFrame({
        "id": df["SEQN_new"],
        "cycle": df["SDDSRVYR"].astype(int),
        "stratum": df["SDMVSTRA"].astype(int),
        "psu": df["SDMVPSU"].astype(int),
        "weight": pooled_weight(df),
        # A death in the month of the exam is recorded as 0 months. Half a month
        # keeps it in the risk set without inventing meaningful follow-up.
        "years": df["PERMTH_EXM"].clip(lower=0.5) / 12,
        "death": (df["MORTSTAT"] == 1).astype(int),
        "group": diabetes_group(df),
        "age": df["RIDAGEYR"].clip(upper=80),   # later cycles top-code at 80
        "age_diagnosed": age_at_diagnosis(df),
        "male": (df["RIAGENDR"] == 1).astype(int),
        "ethnicity": df["RIDRETH1"].map({1: "Mexican American", 2: "Other Hispanic",
                                         3: "Non-Hispanic White", 4: "Non-Hispanic Black",
                                         5: "Other"}),
        "income_ratio": df["INDFMPIR"],
        "bmi": df["BMXBMI"],
        "hba1c": df["LBXGH"],
        # 1 below high school, 2 high school, 3 some college, 4 college degree
        "education": df["DMDEDUC2"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4}),
        "systolic_bp": df["VNAVEBPXSY"],
        "cholesterol": df["LBXTC"],
        "hdl": df["LBDHDD"],
        # The Kaggle copy has no smoking questionnaire after 1994. Cotinine, a
        # nicotine marker, shows current exposure but cannot identify ex-smokers.
        "log_cotinine": np.log(df["LBXCOT"].clip(lower=0.01)),
        "told_high_bp": yes_no(df["BPQ020"]),
        "heart_or_stroke": heart_or_stroke(df),
        "cancer": yes_no(df["MCQ220"]),
    }).reset_index(drop=True)
    # 0 alive, 1 heart disease, 2 other cause, NaN when the cause is not known.
    cause = np.where(df["MORTSTAT"] == 0, 0.0,
                     np.where(df["UCOD_LEADING"] == 1, 1.0,
                              np.where(df["UCOD_LEADING"].notna(), 2.0, np.nan)))
    out["cause"] = cause
    return out, pd.DataFrame(flow)
