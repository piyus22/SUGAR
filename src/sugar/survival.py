"""Survey-weighted survival estimates.

Two things make NHANES different from a textbook survival dataset. People have
unequal sampling weights, so counts become sums of weights. And they were sampled
in clusters within strata, so ordinary standard errors are too small. The curves
here use the weights; their intervals come from resampling whole clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _table(time, code, weight, n_codes):
    """Weighted events by cause, and weight at risk, at each distinct time."""
    time, code, weight = np.asarray(time, float), np.asarray(code, int), np.asarray(weight, float)
    t, pos = np.unique(time, return_inverse=True)
    total = np.bincount(pos, weight, len(t))
    at_risk = total[::-1].cumsum()[::-1]
    d = np.array([np.bincount(pos, weight * (code == k), len(t)) for k in range(1, n_codes + 1)])
    return t, d, at_risk


def kaplan_meier(time, event, weight=None, entry=None) -> pd.Series:
    """S(t) = product over event times of (1 - deaths / at risk), weighted.

    ``entry`` is when each person came under observation, if later than time zero.
    They join the risk set after that. Without it, the years they had to survive
    to be observed at all (immortal time) would count as evidence of low risk.
    """
    weight = np.ones(len(time)) if weight is None else np.asarray(weight, float)
    t, d, n = _table(time, event, weight, 1)
    if entry is not None:
        entry = np.asarray(entry, float)
        order = np.argsort(entry)
        waiting = np.append(weight[order][::-1].cumsum()[::-1], 0.0)
        n = n - waiting[np.searchsorted(entry[order], t, side="left")]
        n[n < 1e-9 * weight.sum()] = 0.0
    step = 1 - np.divide(d[0], n, out=np.zeros_like(n), where=n > 0)
    return pd.Series(np.cumprod(step), index=t, name="survival")


def cumulative_incidence(time, cause, weight=None, n_causes: int = 2) -> pd.DataFrame:
    """Aalen-Johansen estimate for each competing cause (0 = censored).

    One minus a Kaplan-Meier curve that censors the other causes overstates risk,
    because it treats people who died of something else as still able to have the
    event. Here each death uses up survival for every cause.
    """
    weight = np.ones(len(time)) if weight is None else weight
    t, d, n = _table(time, cause, weight, n_causes)
    hazard = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
    surv = np.cumprod(1 - hazard.sum(0))
    before = np.concatenate([[1.0], surv[:-1]])
    return pd.DataFrame((hazard * before).cumsum(1).T, index=t, columns=range(1, n_causes + 1))


def at_times(curve: pd.Series, times, start: float) -> np.ndarray:
    """Read a step function at given times; ``start`` applies before the first step."""
    pos = np.searchsorted(curve.index.to_numpy(), np.asarray(times, float), side="right") - 1
    return np.where(pos >= 0, curve.to_numpy()[np.maximum(pos, 0)], start)


def replicate_weights(df: pd.DataFrame, n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """Rao-Wu bootstrap weights: resample n-1 of n clusters within each stratum."""
    rng = np.random.default_rng(seed)
    cluster = df.groupby(["stratum", "psu"], sort=True).ngroup().to_numpy()
    strata = df.groupby(["stratum", "psu"], sort=True).size().reset_index()["stratum"].to_numpy()
    factor = np.ones((strata.size, n_boot))
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        m = members.size
        if m < 2:
            raise ValueError(f"stratum {s} has one cluster; its variance is undefined")
        draws = rng.multinomial(m - 1, np.full(m, 1 / m), size=n_boot).T
        factor[members] = draws * m / (m - 1)
    return df["weight"].to_numpy()[:, None] * factor[cluster]


def curve_with_ci(df, weights, times, estimator, start: float) -> pd.DataFrame:
    """Estimate at ``times`` with a 95% interval from the replicate weights."""
    point = at_times(estimator(df, df["weight"].to_numpy()), times, start)
    boot = np.array([at_times(estimator(df, weights[:, b]), times, start)
                     for b in range(weights.shape[1])])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"time": times, "estimate": point, "lo": lo, "hi": hi})


def logrank_test(df: pd.DataFrame, weights: np.ndarray, group: str = "group") -> dict:
    """Weighted log-rank test with a design-based variance.

    The numerator is the usual sum of observed minus expected deaths per group. Its
    variance comes from the replicate weights, because the textbook variance
    assumes a simple random sample.
    """
    from scipy.stats import chi2

    levels = [g for g in pd.unique(df[group].sort_values())]
    masks = [(df[group] == g).to_numpy() for g in levels[1:]]
    t, pos = np.unique(df["years"].to_numpy(), return_inverse=True)
    dead = df["death"].to_numpy()

    def score(w):
        def deaths_and_risk(m):
            return (np.bincount(pos, w * m * dead, len(t)),
                    np.bincount(pos, w * m, len(t))[::-1].cumsum()[::-1])
        d, n = deaths_and_risk(np.ones(len(df)))
        hazard = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
        return np.array([(o - r * hazard).sum() for o, r in map(deaths_and_risk, masks)])

    u = score(df["weight"].to_numpy())
    v = np.atleast_2d(np.cov(np.array([score(b) for b in weights.T]).T))
    stat = float(u @ np.linalg.solve(v, u))
    return {"chi2": stat, "df": len(masks), "p": float(chi2.sf(stat, len(masks)))}
