"""Label-leakage detection for tabular datasets.

The core routine, :func:`leakage_audit`, is dataset-agnostic: point it at any
DataFrame and a binary target and it reports which features contain value ranges
that determine the label outright.

Motivation. The usual leakage check is a correlation matrix, which is blind to the
failure mode that matters most. A feature can carry a modest global correlation
while still fixing the label exactly inside part of its range — and a gradient-
boosted tree will find that partition immediately, because partitioning is the only
thing it does. Correlation averages over the range; trees exploit the extremes.
So the audit asks a different question: *is there any band of this feature in which
the outcome never varies?*
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class FeatureAudit:
    """Leakage findings for one feature."""

    feature: str
    n_unique: int
    is_discretised: bool
    pure_positive_values: list
    pure_negative_values: list
    n_rows_determined: int
    frac_rows_determined: float
    frac_positives_determined: float
    correlation: float

    @property
    def leaks(self) -> bool:
        return self.n_rows_determined > 0

    @property
    def severity(self) -> str:
        f = self.frac_rows_determined
        if f == 0:
            return "none"
        if f < 0.01:
            return "low"
        if f < 0.10:
            return "moderate"
        if f < 0.50:
            return "high"
        return "critical"


def _pure_values(df: pd.DataFrame, feature: str, target: str, min_count: int):
    """Feature values at which the outcome never varies."""
    g = df.groupby(feature, observed=True)[target].agg(["mean", "count"])
    g = g[g["count"] >= min_count]
    return (
        sorted(g.index[g["mean"] == 1.0].tolist()),
        sorted(g.index[g["mean"] == 0.0].tolist()),
    )


def audit_feature(
    df: pd.DataFrame,
    feature: str,
    target: str,
    *,
    min_count: int = 30,
    max_unique_for_exact: int = 50,
    n_bins: int = 20,
) -> FeatureAudit:
    """Audit one feature for label-determining value ranges.

    Features with few distinct values are checked value-by-value; continuous
    features are quantile-binned first so the same question can be asked of them.
    """
    s = df[feature]
    n_unique = int(s.nunique())
    discretised = n_unique <= max_unique_for_exact

    if discretised:
        key, work = feature, df
    else:
        key = f"__{feature}_bin"
        work = df.assign(**{key: pd.qcut(s, q=n_bins, duplicates="drop")})

    pos_vals, neg_vals = _pure_values(work, key, target, min_count)
    determined = work[key].isin(pos_vals + neg_vals)

    n_det = int(determined.sum())
    total_pos = int(df[target].sum())
    pos_det = int(work.loc[work[key].isin(pos_vals), target].sum())

    corr = float(np.corrcoef(pd.factorize(s)[0] if s.dtype == object else s, df[target])[0, 1])

    return FeatureAudit(
        feature=feature,
        n_unique=n_unique,
        is_discretised=discretised,
        pure_positive_values=pos_vals if discretised else [str(v) for v in pos_vals],
        pure_negative_values=neg_vals if discretised else [str(v) for v in neg_vals],
        n_rows_determined=n_det,
        frac_rows_determined=n_det / len(df),
        frac_positives_determined=pos_det / total_pos if total_pos else 0.0,
        correlation=corr,
    )


def leakage_audit(
    df: pd.DataFrame,
    target: str,
    features: Iterable[str] | None = None,
    **kw,
) -> pd.DataFrame:
    """Audit every feature and return findings sorted by severity.

    Read the result top-down: any row with ``severity`` of ``high`` or ``critical``
    is a feature you should be able to justify having at prediction time, because
    the model is using it as a lookup key rather than as evidence.

    Examples
    --------
    >>> report = leakage_audit(df, target="diabetes")
    >>> report[report.leaks][["feature", "frac_rows_determined", "severity"]]
    """
    features = list(features) if features is not None else [c for c in df.columns if c != target]
    rows = []
    for f in features:
        if df[f].nunique() <= 1:
            continue
        a = audit_feature(df, f, target, **kw)
        rows.append(
            {
                "feature": a.feature,
                "n_unique": a.n_unique,
                "correlation": round(a.correlation, 4),
                "n_rows_determined": a.n_rows_determined,
                "frac_rows_determined": round(a.frac_rows_determined, 4),
                "frac_positives_determined": round(a.frac_positives_determined, 4),
                "pure_positive_values": a.pure_positive_values,
                "pure_negative_values": a.pure_negative_values,
                "leaks": a.leaks,
                "severity": a.severity,
            }
        )
    order = {"critical": 0, "high": 1, "moderate": 2, "low": 3, "none": 4}
    return (
        pd.DataFrame(rows)
        .sort_values(["severity", "frac_rows_determined"], key=lambda c: c.map(order).fillna(c), ascending=[True, False])
        .reset_index(drop=True)
    )


def joint_determinism(df: pd.DataFrame, target: str, features: list[str], **kw) -> dict:
    """How much of the dataset is settled by the union of several leaky features.

    Individual audits under-count, because a row escaping one feature's pure band
    may be caught by another's. This reports the combined coverage — the number
    that belongs in the abstract.
    """
    pos = pd.Series(False, index=df.index)
    neg = pd.Series(False, index=df.index)
    for f in features:
        a = audit_feature(df, f, target, **kw)
        if not a.is_discretised:
            continue
        pos |= df[f].isin(a.pure_positive_values)
        neg |= df[f].isin(a.pure_negative_values)
    neg &= ~pos  # a pure-positive band wins any conflict

    determined = pos | neg
    return {
        "features": features,
        "n_determined": int(determined.sum()),
        "frac_determined": float(determined.mean()),
        "frac_positives_determined": float(df.loc[pos, target].sum() / df[target].sum()),
        "n_ambiguous": int((~determined).sum()),
        "ambiguous_prevalence": float(df.loc[~determined, target].mean()),
        # If these are not exactly 1.0 and 0.0 the partition is not truly deterministic.
        "purity_positive": float(df.loc[pos, target].mean()) if pos.any() else float("nan"),
        "purity_negative": float(df.loc[neg, target].mean()) if neg.any() else float("nan"),
    }
