"""Does a model work as well for one group of people as for another?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .detection import at_threshold

MIN_CASES = 20          # with fewer, or fewer people without the outcome, a group is counted but not scored


def group_metrics(y, p, w, flag=None) -> dict:
    """Ranking, calibration and, with a yes/no rule, who gets flagged."""
    y, p, w = np.asarray(y), np.asarray(p, float), np.asarray(w, float)
    k = w > 0
    out = {"observed": np.average(y, weights=w), "roc_auc": roc_auc_score(y[k], p[k], sample_weight=w[k]),
           "expected_over_observed": np.average(p, weights=w) / np.average(y, weights=w)}
    if flag is not None:
        with np.errstate(divide="ignore"):      # a small resample can hold no case that was found
            rule = at_threshold(y, flag, w)
        out |= {m: rule[m] for m in ("flagged", "sensitivity", "specificity", "ppv")}
    return out


def by_group(y, p, groups: pd.DataFrame, reps: np.ndarray, flag=None) -> pd.DataFrame:
    """Metrics in every group, and the gap to everyone outside it, with 95% bootstrap intervals.

    ``reps`` has the point-estimate weights in column 0 and resampled weights after it.
    People whose group is not known are left out of that comparison.
    """
    y, p = np.asarray(y), np.asarray(p, float)
    flag = None if flag is None else np.asarray(flag, bool)

    def run(k):
        return pd.DataFrame([group_metrics(y[k], p[k], reps[k, b], None if flag is None else flag[k])
                             for b in range(reps.shape[1])])

    rows = []
    sets = [("Everyone", "Everyone", np.ones(len(y), bool), None)]
    for name in groups:
        known = groups[name].notna().to_numpy()
        levels = groups[name].cat.categories if hasattr(groups[name], "cat") else sorted(groups[name].dropna().unique())
        sets += [(name, v, (groups[name] == v).to_numpy(), known & (groups[name] != v).to_numpy()) for v in levels]
    for name, level, k, rest in sets:
        n, cases = int(k.sum()), int(y[k].sum())
        head = {"by": name, "group": level, "people": n, "cases": cases}
        if min(cases, n - cases) < MIN_CASES:
            rows.append({**head, "metric": "too few to score"})
            continue
        here = run(k)
        gap = None if rest is None else here - run(rest)
        for m in here:
            v = here[m]
            r = {**head, "metric": m, "estimate": v[0], "lo": v[1:].quantile(0.025), "hi": v[1:].quantile(0.975)}
            if gap is not None:
                r |= {"gap": gap[m][0], "gap_lo": gap[m][1:].quantile(0.025), "gap_hi": gap[m][1:].quantile(0.975)}
            rows.append(r)
    return pd.DataFrame(rows)
