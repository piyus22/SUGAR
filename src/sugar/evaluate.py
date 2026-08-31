"""Clinical evaluation: discrimination, calibration, thresholds, net benefit, subgroups.

Metric choice is deliberate. At ~10% prevalence ROC AUC is dominated by the large
negative class and stays flattering even when a model is close to useless for
screening; PR-AUC and calibration are the metrics that move. Reported first
accordingly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config as C


# --------------------------------------------------------------------------- #
# Discrimination & overall fit
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Mean |predicted - observed| risk, weighted by bin population.

    Brier score mixes calibration and discrimination together; ECE isolates the
    calibration part, which is the half that matters when a number is shown to a
    clinician as "your risk is 12%".
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(err)


def evaluate(y_true, y_prob, threshold: float = 0.5, label: str = "") -> dict:
    """Full metric bundle at one operating point."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()

    return {
        "label": label,
        "n": len(y_true),
        "prevalence": float(y_true.mean()),
        "threshold": float(threshold),
        # discrimination (threshold-free)
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        # calibration
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        # operating point
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "npv": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# --------------------------------------------------------------------------- #
# Threshold selection
# --------------------------------------------------------------------------- #
def threshold_sweep(y_true, y_prob, n: int = 200) -> pd.DataFrame:
    """Precision / recall / net benefit across the full threshold range."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rows = []
    for t in np.linspace(0.001, 0.999, n):
        y_hat = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        rows.append({
            "threshold": t,
            "precision": prec,
            "recall": rec,
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) else 0.0,
            "flag_rate": y_hat.mean(),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "cost": fn * C.FN_TO_FP_COST_RATIO + fp,
        })
    return pd.DataFrame(rows)


def choose_threshold(y_true, y_prob, strategy: str = "cost", target_recall: float = 0.85) -> dict:
    """Pick an operating point on VALIDATION data, then freeze it.

    Strategies
    ----------
    ``cost``          minimise ``FN x cost_ratio + FP`` — the screening-appropriate
                      choice, since a missed case is far more expensive than a
                      confirmatory blood test.
    ``target_recall`` cheapest threshold that still achieves ``target_recall``.
    ``f1``            maximise F1. Included as the common default, and as a
                      demonstration of why it is the wrong default here.
    ``default``       0.5, which assumes equal costs and balanced classes.
    """
    sweep = threshold_sweep(y_true, y_prob)
    if strategy == "default":
        row = sweep.iloc[(sweep.threshold - 0.5).abs().argmin()]
    elif strategy == "f1":
        row = sweep.loc[sweep.f1.idxmax()]
    elif strategy == "cost":
        row = sweep.loc[sweep.cost.idxmin()]
    elif strategy == "target_recall":
        ok = sweep[sweep.recall >= target_recall]
        row = ok.loc[ok.threshold.idxmax()] if len(ok) else sweep.iloc[0]
    else:
        raise ValueError(f"unknown strategy: {strategy!r}")
    return {"strategy": strategy, "threshold": float(row.threshold),
            "val_precision": float(row.precision), "val_recall": float(row.recall),
            "val_flag_rate": float(row.flag_rate)}


# --------------------------------------------------------------------------- #
# Decision curve analysis  (Vickers & Elkin, Med Decis Making 2006;26:565-74)
# --------------------------------------------------------------------------- #
def decision_curve(y_true, y_prob, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """Net benefit of the model against treat-all and treat-none.

    Net benefit = TP/n - (FP/n) x (pt / (1 - pt)), where the threshold probability
    ``pt`` encodes how many false positives a clinician will accept to find one
    true case. It answers the question accuracy metrics cannot: *is acting on this
    model better than the default policy?* A model is only useful over the range
    where its curve sits above both reference strategies.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    prev = y_true.mean()
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.50, 99)

    rows = []
    for pt in thresholds:
        y_hat = (y_prob >= pt).astype(int)
        tp = int(((y_hat == 1) & (y_true == 1)).sum())
        fp = int(((y_hat == 1) & (y_true == 0)).sum())
        w = pt / (1 - pt)
        rows.append({
            "threshold": pt,
            "net_benefit_model": tp / n - (fp / n) * w,
            "net_benefit_all": prev - (1 - prev) * w,
            "net_benefit_none": 0.0,
        })
    df = pd.DataFrame(rows)
    df["advantage"] = df.net_benefit_model - df[["net_benefit_all", "net_benefit_none"]].max(axis=1)
    return df


# --------------------------------------------------------------------------- #
# Calibration & subgroups
# --------------------------------------------------------------------------- #
def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted risk per bin, with bin counts (never plot without n)."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    y_prob = np.asarray(y_prob)
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    counts = [int(((y_prob >= edges[i]) & (y_prob <= edges[i + 1])).sum()) for i in range(n_bins)]
    return pd.DataFrame({"predicted": prob_pred, "observed": prob_true, "n": counts[: len(prob_pred)]})


def subgroup_report(df: pd.DataFrame, y_true, y_prob, by: str, threshold: float,
                    min_n: int = 100) -> pd.DataFrame:
    """Per-subgroup performance. Groups below ``min_n`` are reported, never hidden.

    Suppressing a small subgroup is how fairness problems stay invisible; the
    honest move is to show it and mark the estimate unreliable.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rows = []
    for g, idx in pd.Series(df[by].values).groupby(pd.Series(df[by].values)).groups.items():
        idx = np.asarray(list(idx))
        yt, yp = y_true[idx], y_prob[idx]
        rec = {"group": g, "n": len(idx), "prevalence": float(yt.mean()),
               "reliable": len(idx) >= min_n and 0 < yt.sum() < len(yt)}
        if rec["reliable"]:
            rec.update(evaluate(yt, yp, threshold))
            rec.pop("label", None)
        else:
            rec.update({k: np.nan for k in ("roc_auc", "pr_auc", "brier", "ece",
                                            "precision", "recall", "specificity", "f1")})
        rows.append(rec)
    cols = ["group", "n", "prevalence", "reliable", "roc_auc", "pr_auc", "brier",
            "ece", "precision", "recall", "specificity", "f1"]
    return pd.DataFrame(rows)[cols].sort_values("n", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
def bootstrap_ci(y_true, y_prob, metric="roc_auc", n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap confidence interval for a threshold-free metric.

    Seed variance (which repeated train/test splits capture) and sampling
    variance (which this captures) are different quantities. A metric quoted to
    four decimals without either is over-stating what one test set can support.
    """
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score,
          "brier": brier_score_loss}[metric]
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():      # resample degenerate on one class
            continue
        stats.append(fn(yt, y_prob[idx]))

    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"metric": metric, "point": float(fn(y_true, y_prob)),
            "lo": float(lo), "hi": float(hi), "n_boot": len(stats)}


def naive_baselines(df: pd.DataFrame, target: str, single_feature: str | None = None) -> pd.DataFrame:
    """What you get with no model, so the ML contribution is quantified.

    Reports the majority-class rule (the accuracy floor any classifier must beat)
    and, optionally, the best single-threshold rule on one feature. If a one-line
    rule lands near the model's score, that is the finding.
    """
    y = df[target].to_numpy()
    n, pos = len(y), int(y.sum())
    rows = [{
        "baseline": "Majority class (predict 'no diabetes' for everyone)",
        "accuracy": (n - pos) / n, "roc_auc": 0.5, "pr_auc": pos / n,
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
    }]

    if single_feature:
        x = df[single_feature].to_numpy()
        auc = roc_auc_score(y, x)
        best = max(
            (
                {
                    "cut": float(c),
                    "accuracy": float(((x >= c).astype(int) == y).mean()),
                    "precision": float(precision_score(y, (x >= c).astype(int), zero_division=0)),
                    "recall": float(recall_score(y, (x >= c).astype(int), zero_division=0)),
                    "f1": float(f1_score(y, (x >= c).astype(int), zero_division=0)),
                }
                for c in np.unique(x)
            ),
            key=lambda d: d["f1"],
        )
        rows.append({
            "baseline": f"Best single threshold on {single_feature} (>= {best['cut']:g})",
            "accuracy": best["accuracy"], "roc_auc": float(auc),
            "pr_auc": float(average_precision_score(y, x)),
            "precision": best["precision"], "recall": best["recall"], "f1": best["f1"],
        })
    return pd.DataFrame(rows)
