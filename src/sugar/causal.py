"""Effect of having quit smoking on 10-year death in adults with diagnosed diabetes.

The plan is in docs/protocol_smoking.md. The effect is averaged over current
smokers: their risk had they quit, minus their risk as smokers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .detection import read_xpt, smoking_status
from .nhanes import COTININE_SMOKER, NHANES_DIR
from .survival import at_times, kaplan_meier

HORIZON = 10.0
CYCLE_FILES = ["SMQ", "SMQ_B", "SMQ_C", "SMQ_D", "SMQ_E", "SMQ_F", "SMQ_G", "SMQ_H", "SMQ_I", "SMQ_J"]
UNIT_YEARS = {1: 1 / 365.25, 2: 1 / 52.18, 3: 1 / 12, 4: 1.0}
ILLNESS = ["heart_or_stroke", "cancer"]
LATER = ["bmi", "systolic_bp", "hba1c"]           # quitting can change these


def years_since_quitting(d: pd.DataFrame) -> pd.Series:
    """From a number and its unit. 66666 means 50 years or more; 77777 and 99999 are not answers."""
    q = d["SMQ050Q"].where(d["SMQ050Q"] < 66666)
    return (q * d["SMQ050U"].map(UNIT_YEARS)).where(d["SMQ050Q"] != 66666, 50.0)


def load_smokers(folder: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """People with diagnosed diabetes who have smoked regularly, and the counts at each step."""
    folder = Path(folder or NHANES_DIR)
    columns = ["SEQN", "SMQ020", "SMD030", "SMQ040", "SMQ050Q", "SMQ050U"]
    smq = pd.concat([read_xpt(folder / "cdc" / f"{f}.xpt")[columns] for f in CYCLE_FILES])
    ids = pd.read_csv(folder / "demographics_clean.csv", usecols=["SEQN_new", "SEQN", "SDDSRVYR"])
    ids = ids[ids["SDDSRVYR"].between(1, 10)]
    c = pd.read_csv(folder / "cohort.csv")
    c = c.merge(ids[["SEQN_new", "SEQN"]], left_on="id", right_on="SEQN_new", validate="one_to_one")
    c = c.merge(smq, on="SEQN", how="left", validate="one_to_one")
    return select(c)


def select(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = c.assign(status=smoking_status(c))
    steps = [("Adults in the survival study", pd.Series(True, index=c.index)),
             ("Diagnosed diabetes", c["group"] == "Diagnosed"),
             ("Smoked at least 100 cigarettes, and said if they still do", c["status"].isin([1, 2])),
             ("Ever smoked regularly", c["SMD030"] != 0)]
    flow = []
    for label, keep in steps:
        c = c[keep.loc[c.index]]
        flow.append({"step": label, "people": len(c), "deaths": int(c["death"].sum())})
    c = c.assign(
        quit=(c["status"] == 1).astype(int),
        years_quit=years_since_quitting(c).where(c["status"] == 1),
        age_started=c["SMD030"].where(c["SMD030"] < 100),
        diabetes_years=(c["age"] - c["age_diagnosed"]).clip(lower=0),
        nicotine=(c["log_cotinine"] >= np.log(COTININE_SMOKER)).where(c["log_cotinine"].notna()))
    return c.reset_index(drop=True), pd.DataFrame(flow)


def design(z: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    """Model terms from a complete copy. Numbers are scaled; the intercept is added when fitting."""
    age = (z["age"] - 60) / 10
    x = {"age": age, "age squared": age ** 2, "male": z["male"], "age x male": age * z["male"],
         "income": z["income_ratio"], "cycle": (z["cycle"] - 5) / 3,
         "age started": (z["age_started"].clip(upper=40) - 18) / 5,
         "diabetes years": np.sqrt(z["diabetes_years"])}
    x |= {f"education {k}": (z["education"] == k) for k in (2, 3, 4)}
    x |= {e: z[e] for e in ("Mexican American", "Other Hispanic", "Non-Hispanic Black", "Other")}
    scale = {"bmi": (30, 7), "systolic_bp": (130, 20), "hba1c": (7, 1.7)}
    x |= {k: (z[k] - scale[k][0]) / scale[k][1] if k in scale else z[k] for k in extra}
    return pd.DataFrame(x).astype(float)


def pseudo_deaths(years, death, horizon: float = HORIZON) -> np.ndarray:
    """Each person's pseudo-value for death by the horizon.

    n S - (n - 1) S(without this person), taken from 1. With nobody censored it is
    exactly 0 or 1. With censoring it stands in for the missing outcome, and its
    mean is the Kaplan-Meier risk.
    """
    t, pos = np.unique(np.asarray(years, float), return_inverse=True)
    n, used = len(pos), t <= horizon
    d = np.bincount(pos, np.asarray(death, float), len(t))
    at_risk = np.bincount(pos, minlength=len(t))[::-1].cumsum()[::-1].astype(float)
    whole = np.prod(1 - d[used] / at_risk[used])
    out = np.empty(n)
    event = np.asarray(death, float)
    k = np.arange(len(t))
    for i in range(n):
        r = at_risk - (k <= pos[i])
        e = d - event[i] * (k == pos[i])
        s = np.prod(1 - np.divide(e, r, out=np.zeros_like(e), where=r > 0)[used])
        out[i] = 1 - (n * whole - (n - 1) * s)
    return out


def logistic_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, steps: int = 30, ridge: float = 1e-4) -> np.ndarray:
    """Newton's method for x'w(y - p) = 0. Unlike library versions it accepts pseudo-values outside 0-1."""
    x = np.column_stack([np.ones(len(x)), x])
    w = w / w.mean()
    b = np.zeros(x.shape[1])
    mean = np.clip(np.average(y, weights=w), 0.01, 0.99)
    b[0] = np.log(mean / (1 - mean))
    for _ in range(steps):
        p = expit(x @ b)
        gradient = x.T @ (w * (y - p)) - ridge * b
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(b)), gradient)
        b += step * min(1, 2 / max(np.abs(step).max(), 1e-12))
        if np.abs(step).max() < 1e-8:
            break
    return b


def expit(v):
    return 1 / (1 + np.exp(-np.clip(v, -30, 30)))


def predict(b, x):
    return expit(b[0] + x @ b[1:])


def quitter_weights(x, quit, w, cut: float | None = None) -> np.ndarray:
    """Weights that make former smokers look like current smokers: the odds of still smoking."""
    p = predict(logistic_fit(x, 1 - quit, w), x)
    odds = np.where(quit == 1, p / (1 - p), 1.0)
    if cut:
        odds = np.minimum(odds, np.where(quit == 1, np.quantile(odds[quit == 1], cut), np.inf))
    return odds


def effects(x, quit, risk, years, death, w, cut: float | None = None) -> dict:
    """10-year risk of current smokers as they are, and had they quit, four ways."""
    q, s = quit == 1, quit == 0
    odds = quitter_weights(x, quit, w, cut)
    outcome = predict(logistic_fit(x[q], risk[q], w[q]), x)       # risk as a former smoker, for everyone
    mean = lambda v, k: np.average(v[k], weights=w[k])
    smoking = mean(risk, s)
    had_quit = {
        "Unadjusted": mean(risk, q),
        "Weighting": 1 - at_times(kaplan_meier(years[q], death[q], (w * odds)[q]), [HORIZON], 1.0)[0],
        "Outcome model": mean(outcome, s),
        "Doubly robust": mean(outcome, s) + np.average((risk - outcome)[q], weights=(w * odds)[q]),
    }
    return {m: (smoking, r) for m, r in had_quit.items()}


def balance(x: pd.DataFrame, quit, w, odds) -> pd.DataFrame:
    """Standardised mean differences, former minus current, before and after weighting."""
    q, s = quit == 1, quit == 0
    v = x.to_numpy()
    mean = lambda k, u: np.average(v[k], axis=0, weights=u[k])
    var = lambda k: np.average((v[k] - mean(k, w)) ** 2, axis=0, weights=w[k])
    sd = np.sqrt((var(q) + var(s)) / 2)
    return pd.DataFrame({"variable": x.columns, "before": (mean(q, w) - mean(s, w)) / sd,
                         "after": (mean(q, w * odds) - mean(s, w)) / sd})


def e_value(ratio: float) -> float:
    """Risk ratio an unmeasured cause needs with both smoking and death to explain ``ratio`` away."""
    r = max(ratio, 1 / ratio)
    return r + np.sqrt(r * (r - 1))
