"""Preprocessing. One preprocessor factory, used identically everywhere.

Preprocessing is always fit *inside* the pipeline so that scaling and imputation
statistics are learned on training folds only.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def _ohe() -> OneHotEncoder:
    """OneHotEncoder that tolerates old and new scikit-learn keyword names."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """Numeric: median-impute + scale. Categorical: mode-impute + one-hot.

    Median rather than mean, because ~24% of BMI values are already the author's
    mean imputation; imputing the mean again would pile a second copy of that
    artifact onto the same spike.
    """
    cat = [f for f in features if f in C.CATEGORICAL_FEATURES]
    num = [f for f in features if f not in cat]

    blocks = []
    if num:
        blocks.append((
            "num",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            num,
        ))
    if cat:
        blocks.append((
            "cat",
            Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _ohe())]),
            cat,
        ))
    ct = ColumnTransformer(blocks, remainder="drop")
    # Emit a DataFrame so downstream estimators keep real feature names — this
    # silences sklearn's name-mismatch warning and gives SHAP labelled columns.
    try:
        ct.set_output(transform="pandas")
    except AttributeError:  # pragma: no cover - scikit-learn < 1.2
        pass
    return ct


def get_xy(df: pd.DataFrame, feature_set: str = "screening"):
    """Split a frame into the named feature matrix and the target vector."""
    feats = C.FEATURE_SETS[feature_set]
    missing = set(feats) - set(df.columns)
    if missing:
        raise KeyError(f"feature set '{feature_set}' needs missing columns: {sorted(missing)}")
    return df[feats].copy(), df[C.TARGET].copy()
