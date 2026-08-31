"""Loading, cleaning and cohort assignment.

Every cleaning decision made here is recorded in the returned :class:`CleaningReport`
so the README and model card can quote exact counts instead of adjectives.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class CleaningReport:
    """Auditable record of what cleaning removed and why."""

    n_raw: int = 0
    n_exact_duplicates: int = 0
    n_contradictory_duplicates: int = 0
    n_under_age: int = 0
    n_implausible_bmi: int = 0
    n_final: int = 0
    n_bmi_sentinel: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:  # pragma: no cover - display helper
        lines = [
            "Cleaning report",
            "-" * 46,
            f"  raw rows                     {self.n_raw:>8,}",
            f"  - exact duplicate rows       {self.n_exact_duplicates:>8,}",
            f"  - contradictory duplicates   {self.n_contradictory_duplicates:>8,}",
            f"  - age < {C.MIN_PLAUSIBLE_AGE:g}y                  {self.n_under_age:>8,}",
            f"  - implausible BMI            {self.n_implausible_bmi:>8,}",
            f"  = analysis rows              {self.n_final:>8,}",
            "",
            f"  rows carrying the imputed-BMI sentinel {C.IMPUTED_BMI_SENTINEL}: "
            f"{self.n_bmi_sentinel:,} ({self.n_bmi_sentinel / max(self.n_final, 1):.1%})",
        ]
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def load_raw(path=None) -> pd.DataFrame:
    """Load the published CSV exactly as distributed. No cleaning."""
    return pd.read_csv(path or C.DATA_RAW)


def clean(df: pd.DataFrame, *, drop_implausible: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the documented cleaning steps and return the audit trail alongside.

    Parameters
    ----------
    drop_implausible
        If ``False``, only duplicates are removed. Used to isolate how much of the
        change in performance is attributable to each cleaning step.
    """
    rep = CleaningReport(n_raw=len(df))
    out = df.copy()

    feats = [c for c in out.columns if c != C.TARGET]
    dup_all = out.duplicated()
    dup_feats_only = out.duplicated(subset=feats)
    # Rows identical on features but disagreeing on the label: irreducible noise
    # that caps achievable accuracy no matter how good the model is.
    rep.n_contradictory_duplicates = int(dup_feats_only.sum() - dup_all.sum())
    rep.n_exact_duplicates = int(dup_all.sum())
    out = out[~dup_all]

    if drop_implausible:
        under = out["age"] < C.MIN_PLAUSIBLE_AGE
        rep.n_under_age = int(under.sum())
        out = out[~under]

        bad_bmi = (out["bmi"] < C.MIN_PLAUSIBLE_BMI) | (out["bmi"] > C.MAX_PLAUSIBLE_BMI)
        rep.n_implausible_bmi = int(bad_bmi.sum())
        out = out[~bad_bmi]

    out = out.reset_index(drop=True)
    rep.n_final = len(out)
    rep.n_bmi_sentinel = int((out["bmi"] == C.IMPUTED_BMI_SENTINEL).sum())
    rep.notes.append(
        "Exact duplicates are dropped because they place identical rows in both "
        "train and test, inflating held-out scores."
    )
    rep.notes.append(
        f"BMI == {C.IMPUTED_BMI_SENTINEL} is the dataset author's mean imputation "
        "published as if observed; it is retained but flagged, never re-imputed."
    )
    return out, rep


def assign_cohort(df: pd.DataFrame) -> pd.Series:
    """Label each row by where it sits in the generator's label rule.

    Returns a Series of ``deterministic_positive`` / ``deterministic_negative`` /
    ``ambiguous``. Only the ambiguous cohort carries a genuine prediction problem;
    in the other two the label is a function of two columns (see sugar.audit).
    """
    pos = (
        (df["HbA1c_level"] >= C.DETERMINISTIC_POSITIVE["HbA1c_level"])
        | (df["blood_glucose_level"] >= C.DETERMINISTIC_POSITIVE["blood_glucose_level"])
    )
    neg = (
        (df["HbA1c_level"] <= C.DETERMINISTIC_NEGATIVE["HbA1c_level"])
        | (df["blood_glucose_level"] <= C.DETERMINISTIC_NEGATIVE["blood_glucose_level"])
        | (df["blood_glucose_level"] == C.GLUCOSE_ZERO_ANOMALY)
    ) & ~pos

    out = pd.Series("ambiguous", index=df.index, dtype=object)
    out[pos] = "deterministic_positive"
    out[neg] = "deterministic_negative"
    return out


def rule_only_prediction(df: pd.DataFrame) -> np.ndarray:
    """The no-machine-learning baseline: predict the label from two columns.

    This is the four-line rule that the audit shows reproduces 64% of the benchmark
    exactly. Ambiguous rows fall back to the majority class (0).
    """
    return (assign_cohort(df) == "deterministic_positive").astype(int).to_numpy()


def load_analysis(cohort: str = "all", **kw) -> tuple[pd.DataFrame, CleaningReport]:
    """Load, clean, tag cohorts, and optionally subset to one cohort.

    ``cohort='ambiguous'`` yields the subset where the outcome is genuinely
    uncertain — the only part of the data where a model can add information.
    """
    df, rep = clean(load_raw(), **kw)
    df["cohort"] = assign_cohort(df)
    if cohort != "all":
        df = df[df["cohort"] == cohort].reset_index(drop=True)
    return df, rep
