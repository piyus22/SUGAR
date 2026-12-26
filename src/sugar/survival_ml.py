"""Inputs, prediction helpers and metrics for the 10-year survival models."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .detection import read_xpt, smoking_status
from .nhanes import NHANES_DIR

HORIZON = 10.0
GRID = np.arange(0.25, HORIZON + 1e-9, 0.25)
TRAIN, TEST = [1, 2, 3], [4, 5]
NUMERIC = ["age", "bmi", "systolic_bp", "cholesterol", "hdl", "hba1c", "income_ratio", "education"]
BINARY = ["male", "undiagnosed", "diagnosed", "former_smoker", "current_smoker", "told_high_bp",
          "heart_or_stroke", "cancer"]
ETHNICITY = ["Mexican American", "Other Hispanic", "Non-Hispanic Black", "Other"]
SMQ = {1: "SMQ", 2: "SMQ_B", 3: "SMQ_C", 4: "SMQ_D", 5: "SMQ_E"}


def load_ten_year(folder: Path | None = None) -> pd.DataFrame:
    """Cohort members examined 1999-2008, all with 10 or more years of possible follow-up.

    Time is cut at 10 years and rounded up to quarters. Nobody is censored before
    10 years, so the 10-year outcome is known for everyone.
    """
    folder = Path(folder or NHANES_DIR)
    c = pd.read_csv(folder / "cohort.csv")
    c = c[c["cycle"].isin(TRAIN + TEST)].copy()
    smq = pd.concat([read_xpt(folder / "cdc" / f"{f}.xpt")[["SEQN", "SMQ020", "SMQ040"]] for f in SMQ.values()])
    ids = pd.read_csv(folder / "demographics_clean.csv", usecols=["SEQN_new", "SEQN", "SDDSRVYR"])
    ids = ids[ids["SDDSRVYR"].isin(SMQ)]
    c = c.merge(ids[["SEQN_new", "SEQN"]], left_on="id", right_on="SEQN_new", validate="one_to_one")
    c = c.merge(smq, on="SEQN", how="left", validate="one_to_one")
    status = smoking_status(c)
    c["former_smoker"] = (status == 1).astype(float).where(status.notna())
    c["current_smoker"] = (status == 2).astype(float).where(status.notna())
    c["undiagnosed"] = (c["group"] == "Undiagnosed").astype(float)
    c["diagnosed"] = (c["group"] == "Diagnosed").astype(float)
    c["event10"] = ((c["death"] == 1) & (c["years"] <= HORIZON)).astype(int)
    c["time10"] = np.minimum(np.ceil(c["years"] * 4 - 1e-9) / 4, HORIZON)
    return c.reset_index(drop=True)


def terms(c: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Model terms. Gaps take the training median, as they would for a new person."""
    x = c[NUMERIC + BINARY].astype(float).fillna(medians)
    for e in ETHNICITY:
        x[e] = (c["ethnicity"] == e).astype(float)
    age, bmi = (x["age"] - 50) / 10, (x["bmi"] - 28) / 10
    x["age_squared"], x["bmi_squared"] = age ** 2, bmi ** 2
    x["age_x_diagnosed"], x["age_x_current_smoker"] = age * x["diagnosed"], age * x["current_smoker"]
    x["age_x_male"] = age * x["male"]
    return x


def breslow(risk, time, event) -> np.ndarray:
    """Baseline cumulative hazard on GRID for any model that outputs a log risk."""
    order = np.argsort(time)
    t, e, r = np.asarray(time)[order], np.asarray(event)[order], np.exp(np.asarray(risk)[order])
    at_risk = np.cumsum(r[::-1])[::-1]
    return np.array([sum(e[t == s].sum() / at_risk[np.searchsorted(t, s)] for s in GRID[:i + 1] if (t == s).any())
                     for i in range(len(GRID))])


def survival_from_risk(risk, baseline) -> np.ndarray:
    """One survival curve per row: S(t) = exp(-H0(t) * exp(risk))."""
    return np.exp(-np.outer(np.exp(risk), baseline))


class Scorer:
    """Weighted survival metrics on people whose 10-year outcome is known.

    With no censoring before 10 years, inverse-censoring weights all equal 1, so
    Uno's C at 10 years is the same number as Harrell's C cut at 10 years.
    """

    def __init__(self, d: pd.DataFrame):
        self.t, self.e = d["time10"].to_numpy(), d["event10"].to_numpy().astype(bool)
        i = np.flatnonzero(self.e)
        # Usable pairs: the first person died, the second was still alive then.
        self.cases = i
        self.usable = (self.t[None, :] > self.t[i][:, None]) | (~self.e[None, :] & (self.t[None, :] >= self.t[i][:, None]))
        self.usable = self.usable.astype(np.float32)

    def prepare(self, s: np.ndarray) -> dict:
        risk = -s[:, -1]
        gap = risk[self.cases][:, None] - risk[None, :]
        right = np.where(gap > 0, 1.0, np.where(gap == 0, 0.5, 0.0)) * self.usable
        dead = self.e[:, None] & (self.t[:, None] <= GRID)
        return {"s": s, "right": right.astype(np.float32), "squared": ((~dead) - s) ** 2, "dead": dead}

    def score(self, p: dict, w: np.ndarray) -> dict:
        w = np.asarray(w, float)
        w32 = (w / w.mean()).astype(np.float32)
        wc = w32[self.cases]
        out = {"c_index": float(wc @ (p["right"] @ w32)) / float(wc @ (self.usable @ w32))}
        k = w > 0
        for years in (1, 5, 10):
            j = int(years * 4) - 1
            out[f"auc_{years}y"] = roc_auc_score(p["dead"][k, j], -p["s"][k, j], sample_weight=w[k])
        brier = (w[:, None] * p["squared"]).sum(0) / w.sum()
        out["integrated_brier"] = brier.mean()
        out["brier_10y"] = brier[-1]
        out["expected_over_observed"] = np.average(1 - p["s"][:, -1], weights=w) / np.average(p["dead"][:, -1], weights=w)
        return out
