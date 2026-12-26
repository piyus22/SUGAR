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
HBA1C_DIABETES = C.ADA_HBA1C_DIAGNOSTIC
GROUPS = ["No diabetes", "Undiagnosed", "Diagnosed"]

COLUMNS = {
    "mortality_clean.csv": ["SEQN_new", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_EXM"],
    "demographics_clean.csv": ["SEQN_new", "SDDSRVYR", "RIDSTATR", "RIDAGEYR", "RIAGENDR",
                               "RIDRETH1", "INDFMPIR", "RIDEXPRG", "SDMVPSU", "SDMVSTRA",
                               "WTMEC2YR", "WTMEC4YR"],
    "response_clean.csv": ["SEQN_new", "LBXGH", "BMXBMI"],
    "questionnaire_clean.csv": ["SEQN_new", "DIQ010", "DID040"],
}


def load_raw_nhanes(folder: Path | None = None) -> pd.DataFrame:
    """Join the four modules on ``SEQN_new``.

    ``SEQN`` alone is not unique: NHANES III and the continuous survey reuse it.
    """
    folder = Path(folder or NHANES_DIR)
    out = None
    for name, cols in COLUMNS.items():
        part = pd.read_csv(folder / name, usecols=cols, low_memory=False)
        out = part if out is None else out.merge(part, on="SEQN_new", how="outer",
                                                 validate="one_to_one")
    return out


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
    }).reset_index(drop=True)
    # 0 alive, 1 heart disease, 2 other cause, NaN when the cause is not known.
    cause = np.where(df["MORTSTAT"] == 0, 0.0,
                     np.where(df["UCOD_LEADING"] == 1, 1.0,
                              np.where(df["UCOD_LEADING"].notna(), 2.0, np.nan)))
    out["cause"] = cause
    return out, pd.DataFrame(flow)
