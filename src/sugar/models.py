"""Model construction and the three-way train/validation/test protocol.

Protocol note. The v1 pipeline selected its best model by ROC AUC measured on the
test set, then tuned and reported on that same set — so the headline number was
partly a selection artifact. Here the model family and settings are fixed in
advance and the decision threshold is chosen on a validation split that the test
set never sees.
The test set is touched once, at the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import config as C
from .features import build_preprocessor


@dataclass
class Split:
    """A 64/16/20 train/validation/test split, stratified on the outcome."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "n": [len(self.y_train), len(self.y_val), len(self.y_test)],
                "positives": [int(y.sum()) for y in (self.y_train, self.y_val, self.y_test)],
                "prevalence": [round(float(y.mean()), 4) for y in (self.y_train, self.y_val, self.y_test)],
            },
            index=["train", "val", "test"],
        )


def make_split(X: pd.DataFrame, y: pd.Series, seed: int = C.SEED) -> Split:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=seed
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=C.VAL_SIZE, stratify=y_tr, random_state=seed
    )
    return Split(X_tr, X_va, X_te, y_tr, y_va, y_te)


def build_model(
    features: list[str],
    kind: str = "lightgbm",
    *,
    balance: str = "none",
    seed: int = C.SEED,
    **params,
):
    """Assemble a preprocessing + (optional resampling) + classifier pipeline.

    Parameters
    ----------
    balance
        ``'none'``    - train on the observed class ratio and fix the operating
                        point later by choosing a threshold. Preferred, because it
                        leaves predicted probabilities on the real prevalence scale.
        ``'smote'``   - synthetic minority oversampling. Kept so the calibration
                        cost of resampling can be measured rather than assumed.
        ``'weights'`` - class-weighted loss.
    """
    pre = build_preprocessor(features)

    if kind == "lightgbm":
        kw = dict(random_state=seed, verbose=-1, n_estimators=300, learning_rate=0.05)
        kw.update(params)
        if balance == "weights":
            kw["class_weight"] = "balanced"
        clf = LGBMClassifier(**kw)
    elif kind == "logistic":
        kw = dict(random_state=seed, max_iter=2000)
        if balance == "weights":
            kw["class_weight"] = "balanced"
        kw.update(params)
        clf = LogisticRegression(**kw)
    elif kind == "baseline":
        clf = DummyClassifier(strategy="prior")
    else:
        raise ValueError(f"unknown model kind: {kind!r}")

    if balance == "smote":
        return ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=seed)), ("clf", clf)])
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_predict(model, split: Split) -> dict[str, np.ndarray]:
    """Fit on train and return predicted probabilities for validation and test."""
    model.fit(split.X_train, split.y_train)
    return {
        "val": model.predict_proba(split.X_val)[:, 1],
        "test": model.predict_proba(split.X_test)[:, 1],
    }
