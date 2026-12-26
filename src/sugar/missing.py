"""Multiple imputation: fill gaps several times, analyse each copy, pool.

One filled-in copy would pretend the guesses were measured and give intervals
that are too narrow. Differences between copies show how much is not known.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def nelson_aalen(time, event) -> np.ndarray:
    """Cumulative hazard at each person's own time.

    The imputation model must include the outcome, or imputed values would look
    unrelated to survival and pull hazard ratios towards 1. For survival data the
    outcome enters as the event indicator plus this.
    """
    t, pos = np.unique(np.asarray(time, float), return_inverse=True)
    d = np.bincount(pos, np.asarray(event, float), len(t))
    n = np.bincount(pos, minlength=len(t))[::-1].cumsum()[::-1]
    return np.cumsum(d / n)[pos]


def impute(df: pd.DataFrame, m: int = 10, burn_in: int = 5, donors: int = 10,
           seed: int = 0) -> list[pd.DataFrame]:
    """Chained equations with predictive mean matching.

    Each gap is filled with the observed value of someone whose predicted value is
    close, so imputed values are always ones that really occur. All columns must
    be numeric; complete columns are used as predictors only.
    """
    rng = np.random.default_rng(seed)
    gaps = {c: df[c].isna().to_numpy() for c in df.columns if df[c].isna().any()}
    order = sorted(gaps, key=lambda c: gaps[c].sum())
    out = []
    for _ in range(m):
        z = df.astype(float).copy()
        for c in order:
            z.loc[gaps[c], c] = rng.choice(df[c].dropna().to_numpy(float), gaps[c].sum())
        for _ in range(burn_in):
            for c in order:
                z.loc[gaps[c], c] = _match(z.drop(columns=c).to_numpy(), z[c].to_numpy(),
                                           gaps[c], donors, rng)
        out.append(z)
    return out


def _match(x, y, gap, donors, rng):
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    x = np.column_stack([np.ones(len(x)), x])
    xo, yo = x[~gap], y[~gap]
    xtx = np.linalg.inv(xo.T @ xo + 1e-6 * np.eye(x.shape[1]))
    beta = xtx @ xo.T @ yo
    resid = yo - xo @ beta
    # Draw the coefficients from their posterior, so their uncertainty carries over.
    sigma2 = resid @ resid / rng.chisquare(len(yo) - x.shape[1])
    drawn = rng.multivariate_normal(beta, sigma2 * xtx, method="cholesky")
    pred_obs = xo @ beta
    order = np.argsort(pred_obs)
    ranked = pred_obs[order]
    start = np.searchsorted(ranked, x[gap] @ drawn) - donors // 2
    start = np.clip(start, 0, len(ranked) - donors)
    return yo[order][start + rng.integers(0, donors, gap.sum())]


def pool(estimates, variances) -> dict:
    """Rubin's rules, one row per imputed copy.

    Total variance = average within-copy variance + between-copy variance, the
    latter raised by (1 + 1/m) because m is finite.
    """
    from scipy.stats import t as student

    q, u = np.asarray(estimates, float), np.asarray(variances, float)
    m = len(q)
    within, between = u.mean(0), q.var(0, ddof=1)
    total = within + (1 + 1 / m) * between
    share = (1 + 1 / m) * between / total
    dof = (m - 1) / np.maximum(share, 1e-12) ** 2
    half = student.ppf(0.975, dof) * np.sqrt(total)
    est = q.mean(0)
    return {"estimate": est, "lo": est - half, "hi": est + half,
            "se": np.sqrt(total), "missing_information": share}
