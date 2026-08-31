"""Published clinical risk scores used as external comparators.

A model is only interesting relative to what a clinician would otherwise use. The
comparator here is the American Diabetes Association / CDC Prediabetes Risk Test
(the paper questionnaire on diabetes.org), which needs no laboratory result --
exactly the setting the screening model targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ADA / CDC Prediabetes Risk Test item weights.
# Source: CDC National Diabetes Prevention Program risk test; derived from
# Bang et al., Ann Intern Med 2009;151:775-83. Total 0-11; >=5 flags high risk.
ADA_ITEMS_AVAILABLE = ["age", "gender", "hypertension", "bmi"]
ADA_ITEMS_MISSING = ["gestational_diabetes", "family_history", "physical_activity"]
ADA_HIGH_RISK_CUTOFF = 5


def _age_points(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[-np.inf, 40, 50, 60, np.inf],
                  labels=[0, 1, 2, 3], right=False).astype(int)


def _bmi_points(bmi: pd.Series) -> pd.Series:
    return pd.cut(bmi, bins=[-np.inf, 25, 30, 40, np.inf],
                  labels=[0, 1, 2, 3], right=False).astype(int)


def ada_risk_score(df: pd.DataFrame) -> pd.Series:
    """Reduced ADA risk score from the four items this dataset supports.

    Honest limitation: three of the seven questionnaire items -- gestational
    diabetes, first-degree family history, and physical activity -- are absent
    from the dataset and therefore score zero for every subject. The score is
    consequently biased downward and its published >=5 cut-point is not directly
    transferable. It is used here as a *relative* comparator (does the learned
    model rank patients better than a simple published instrument on the same
    inputs?), never as a validated absolute risk.
    """
    return (
        _age_points(df["age"])
        + (df["gender"].astype(str).str.lower() == "male").astype(int)
        + df["hypertension"].astype(int)
        + _bmi_points(df["bmi"])
    ).rename("ada_score")


def ada_risk_probability(df: pd.DataFrame) -> pd.Series:
    """Score mapped to [0, 1] so it can be scored with the same ranking metrics.

    This is a monotone rescaling, so ROC AUC and PR-AUC are unaffected; it exists
    only to let the score share a plotting and metrics path with the models. It is
    NOT a calibrated risk, and is deliberately excluded from calibration figures.
    """
    s = ada_risk_score(df)
    return (s / 8.0).clip(0, 1).rename("ada_prob")


def ada_flag(df: pd.DataFrame, cutoff: int = ADA_HIGH_RISK_CUTOFF) -> pd.Series:
    """Binary high-risk flag at the published cut-point."""
    return (ada_risk_score(df) >= cutoff).astype(int).rename("ada_flag")


def describe_reduction() -> str:
    return (
        f"Reduced ADA score: {len(ADA_ITEMS_AVAILABLE)} of "
        f"{len(ADA_ITEMS_AVAILABLE) + len(ADA_ITEMS_MISSING)} questionnaire items available "
        f"({', '.join(ADA_ITEMS_AVAILABLE)}). Missing and scored as zero: "
        f"{', '.join(ADA_ITEMS_MISSING)}."
    )
