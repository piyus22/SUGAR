#!/usr/bin/env python3
"""Predict readmission within 30 days of a hospital stay with diabetes.

A fifth of patients are held out, never a fifth of stays, so nobody is in both
sets. Settings are tuned with five folds that also keep patients whole. Needs
`python scripts/download_readmission.py`. Writes figures 20-21 and
reports/tables/readmission_*.csv. `--saved-tuning` skips the search and uses
the best settings in reports/tables/readmission_tuning.csv.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from sugar import config as C, viz                                   # noqa: E402
from sugar.detection import at_threshold, logit, net_benefit         # noqa: E402
from sugar.readmission import (                                      # noqa: E402
    CATEGORICAL, COUNTS, NUMERIC, lace_score, load_stays, patient_weights, scores,
)

INPUTS = NUMERIC + CATEGORICAL
FLAGGED = 0.20          # a hospital that can follow up one stay in five


def one_hot():
    return OneHotEncoder(handle_unknown="ignore", min_frequency=50)


def logistic(C_, **kw):
    # A tenth hospital stay adds less risk than a second, so counts go in on a log scale.
    counts = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    pre = ColumnTransformer([("counts", counts, COUNTS),
                             ("numeric", StandardScaler(), [c for c in NUMERIC if c not in COUNTS]),
                             ("categories", one_hot(), CATEGORICAL)])
    return make_pipeline(pre, LogisticRegression(C=C_, max_iter=3000, **kw))


def trees(model):
    return make_pipeline(ColumnTransformer([("numeric", "passthrough", NUMERIC), ("categories", one_hot(), CATEGORICAL)],
                                           sparse_threshold=0), model)


def make(name, params):
    if name == "Logistic regression":
        return logistic(params["C"])
    if name == "LightGBM":
        return trees(LGBMClassifier(random_state=0, verbose=-1, n_jobs=1, subsample_freq=1, **params))
    return trees(ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=1, **params))


def options():
    rng = np.random.default_rng(0)
    out = [("Logistic regression", {"C": float(c)}) for c in 10 ** np.linspace(-3, 1, 5)]
    out += [("LightGBM", {"n_estimators": int(rng.integers(100, 700)), "learning_rate": float(10 ** rng.uniform(-2, -1)),
                          "num_leaves": int(rng.integers(4, 64)), "min_child_samples": int(rng.integers(20, 400)),
                          "subsample": float(rng.uniform(0.5, 1)), "colsample_bytree": float(rng.uniform(0.2, 1)),
                          "reg_lambda": float(10 ** rng.uniform(-1, 2))}) for _ in range(20)]
    out += [("Extra trees", {"min_samples_leaf": leaf, "max_features": f}) for leaf in (10, 30) for f in (0.2, 0.5)]
    return out


def folds(d):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(d, d["outcome"], d["patient"]))


def out_of_fold(name, params, d, splits):
    """Predict each stay with a model that never saw that patient."""
    p = np.zeros(len(d))
    for a, b in splits:
        p[b] = make(name, params).fit(d.iloc[a][INPUTS], d.iloc[a]["outcome"]).predict_proba(d.iloc[b][INPUTS])[:, 1]
    return p


def intervals(fn, reps):
    boot = pd.DataFrame(Parallel(n_jobs=4)(delayed(fn)(reps[:, b]) for b in range(reps.shape[1])))
    return pd.DataFrame({"estimate": fn(np.ones(len(reps))), "lo": boot.quantile(0.025), "hi": boot.quantile(0.975)})


def split_comparison(d, params) -> pd.DataFrame:
    """Does splitting by stay flatter the model? Also try it with the patient number as an input."""
    rows = []
    for split, cv in (("Patients kept whole", StratifiedGroupKFold), ("Stays split at random", StratifiedKFold)):
        for extra in ([], ["patient"]):
            p, seen = np.zeros(len(d)), np.zeros(len(d))
            for a, b in cv(5, shuffle=True, random_state=1).split(d, d["outcome"], d["patient"]):
                m = make_pipeline(ColumnTransformer([("numeric", "passthrough", NUMERIC + extra),
                                                     ("categories", one_hot(), CATEGORICAL)], sparse_threshold=0),
                                  LGBMClassifier(random_state=0, verbose=-1, n_jobs=4, subsample_freq=1, **params))
                p[b] = m.fit(d.iloc[a], d.iloc[a]["outcome"]).predict_proba(d.iloc[b])[:, 1]
                seen[b] = d.iloc[b]["patient"].isin(d.iloc[a]["patient"])
            rows.append({"split": split, "patient_number_as_input": bool(extra), "roc_auc": roc_auc_score(d["outcome"], p),
                         "test_stays_with_patient_in_training": seen.mean()})
    return pd.DataFrame(rows)


def main() -> None:
    viz.use_house_style()
    d, flow = load_stays()
    flow.round(4).to_csv(C.TABLES_DIR / "readmission_cohort_flow.csv", index=False)
    print(flow.to_string(index=False))
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(d, groups=d["patient"]))
    train, test = d.iloc[a].reset_index(drop=True), d.iloc[b].reset_index(drop=True)
    assert not set(train["patient"]) & set(test["patient"])
    y = test["outcome"].to_numpy()
    print(f"train {len(train):,} stays, test {len(test):,} stays, readmitted {y.mean():.3f}")

    # ---- Tune, then stack ---------------------------------------------------------
    splits, tries, saved = folds(train), options(), C.TABLES_DIR / "readmission_tuning.csv"
    if "--saved-tuning" in sys.argv:
        t = pd.read_csv(saved)
        tries = [(r.model, json.loads(r.params)) for r in t.loc[t.groupby("model")["log_loss"].idxmin()].itertuples()]
    oof = Parallel(n_jobs=4)(delayed(out_of_fold)(n, p, train, splits) for n, p in tries)
    tuning = pd.DataFrame([{"model": n, "params": json.dumps(p), "log_loss": log_loss(train["outcome"], q),
                            "roc_auc": roc_auc_score(train["outcome"], q)} for (n, p), q in zip(tries, oof)])
    if "--saved-tuning" not in sys.argv:
        tuning.round(5).to_csv(saved, index=False)
    best = tuning.groupby("model")["log_loss"].idxmin()
    print(tuning.loc[best].to_string(index=False))

    names = ["Logistic regression", "LightGBM", "Extra trees"]
    fitted = dict(zip(names, Parallel(n_jobs=3)(
        delayed(lambda n: make(n, tries[best[n]][1]).fit(train[INPUTS], train["outcome"]))(n) for n in names)))
    pred = {n: m.predict_proba(test[INPUTS])[:, 1] for n, m in fitted.items()}
    # The stack learns how to combine the models from predictions on patients they had not seen.
    stack = LogisticRegression(C=np.inf).fit(np.column_stack([logit(oof[best[n]]) for n in names]), train["outcome"])
    pred["Stacked"] = stack.predict_proba(np.column_stack([logit(pred[n]) for n in names]))[:, 1]
    print("stack weights", dict(zip(names, stack.coef_[0].round(2))))
    for label, make_score in (("LACE index", lambda x: lace_score(x).to_frame()),
                              ("Past inpatient visits only", lambda x: np.log1p(x[["inpatient_visits"]]))):
        pred[label] = LogisticRegression(C=np.inf).fit(make_score(train), train["outcome"]).predict_proba(make_score(test))[:, 1]
    # Reweighting to balance the classes is a common habit. Same ranking, wrong probabilities.
    pred["Logistic, classes balanced"] = logistic(tries[best["Logistic regression"]][1]["C"], class_weight="balanced").fit(
        train[INPUTS], train["outcome"]).predict_proba(test[INPUTS])[:, 1]
    order = ["LACE index", "Past inpatient visits only", *names, "Stacked", "Logistic, classes balanced"]

    # ---- Metrics on held-out patients ---------------------------------------------
    reps = patient_weights(test["patient"])
    rows = []
    for n in order:
        rows.append(intervals(lambda w, p=pred[n]: scores(y, p, w), reps).rename_axis("metric").reset_index().assign(model=n))
        if n not in ("LACE index", "Logistic, classes balanced"):
            gain = lambda w, p=pred[n]: {f"auc_minus_{k}": roc_auc_score(y, p, sample_weight=w) - roc_auc_score(y, pred[m], sample_weight=w)
                                         for k, m in (("lace", "LACE index"), ("logistic", "Logistic regression"))}
            rows.append(intervals(gain, reps).rename_axis("metric").reset_index().assign(model=n))
    metrics = pd.concat(rows)
    metrics.round(4).to_csv(C.TABLES_DIR / "readmission_metrics.csv", index=False)
    print(metrics.pivot(index="model", columns="metric", values="estimate").loc[order].round(4).to_string())
    print(metrics[metrics.metric.str.contains("minus|roc")].round(4).to_string(index=False))

    rows = []
    for n in order[:-1]:
        # Ties are broken at random, or a score with few values could not flag exactly a fifth.
        p = pred[n] + np.random.default_rng(0).uniform(0, 1e-9, len(y))
        flag = p >= np.quantile(p, 1 - FLAGGED)
        rows.append(intervals(lambda w, f=flag: at_threshold(y, f, w), reps).rename_axis("metric").reset_index().assign(model=n))
    rule = pd.concat(rows)
    rule.round(4).to_csv(C.TABLES_DIR / "readmission_top_fifth.csv", index=False)
    print(rule.pivot(index="model", columns="metric", values="estimate").loc[order[:-1]].round(3).to_string())

    # ---- Checks -------------------------------------------------------------------
    comparison = split_comparison(train, tries[best["LightGBM"]][1])
    comparison.round(4).to_csv(C.TABLES_DIR / "readmission_split.csv", index=False)
    print(comparison.round(4).to_string(index=False))

    one = ~test["patient"].duplicated()
    moved = test["discharged_to"].isin(["Rehabilitation", "Other hospital", "Psychiatric hospital"])
    checks = pd.DataFrame([{"group": g, "stays": int(k.sum()), "readmitted": y[k].mean(),
                            **{n: roc_auc_score(y[k], pred[n][k]) for n in ("LACE index", *names, "Stacked")}}
                           for g, k in (("All test stays", one | True), ("One stay per patient", one),
                                        ("Not moved to another facility", ~moved),
                                        ("No inpatient stay in the past year", test["inpatient_visits"] == 0))])
    checks.round(4).to_csv(C.TABLES_DIR / "readmission_checks.csv", index=False)
    print(checks.round(4).to_string(index=False))

    # ---- What the logistic model learned --------------------------------------------
    pre, clf = fitted["Logistic regression"][0], fitted["Logistic regression"][-1]
    odds = pd.DataFrame({"term": pre.get_feature_names_out(), "odds_ratio": np.exp(clf.coef_[0])})
    odds["term"] = odds["term"].str.split("__").str[1]
    odds = odds.sort_values("odds_ratio", ascending=False)
    odds.round(4).to_csv(C.TABLES_DIR / "readmission_odds_ratios.csv", index=False)
    print(pd.concat([odds.head(12), odds.tail(6)]).round(3).to_string(index=False))

    # ---- Figures --------------------------------------------------------------------
    color = dict(zip(["LACE index", "Logistic regression", "LightGBM", "Stacked"], [viz.INK_MUTED, viz.BLUE, viz.ORANGE, viz.AQUA]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(top=0.76, wspace=0.25)
    for n in ("LACE index", "Logistic regression", "Stacked", "Logistic, classes balanced"):
        bins = pd.qcut(pred[n], 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"p": pred[n], "y": y}).groupby(bins).mean()
        axes[0].plot(g.p, g.y, "-o", ms=5, label=n, color=color.get(n, "#8250C4"))
    axes[0].plot([0, .75], [0, .75], color=viz.AXIS, lw=1)
    axes[0].set(xlabel="Predicted risk", ylabel="Readmitted within 30 days", title="Calibration")
    axes[0].set_xticks([0, .25, .5, .75], ["0%", "25%", "50%", "75%"]); axes[0].set_yticks([0, .1, .2, .3, .4], ["0%", "10%", "20%", "30%", "40%"])
    axes[0].set_ylim(0, .45); axes[0].legend(fontsize=9, loc="upper right")
    t = np.linspace(0.03, 0.35, 65)
    one_w = np.ones(len(y))
    axes[1].plot(t, net_benefit(y, np.ones(len(y)), one_w, t), color=viz.AXIS, label="Follow up everyone")
    for n in ("LACE index", "Logistic regression", "Stacked"):
        axes[1].plot(t, net_benefit(y, pred[n], one_w, t), color=color[n], label=n)
    axes[1].axhline(0, color=viz.AXIS, lw=1)
    axes[1].set(xlabel="Risk at which follow-up is worth it", ylabel="Net benefit", title="Decision curve", ylim=(-0.02, 0.09))
    axes[1].set_xticks([.1, .2, .3], ["10%", "20%", "30%"]); axes[1].legend(fontsize=9)
    viz.fig_title(fig, "Readmission within 30 days: are the risks right, and do they help?",
                  f"{len(test):,} stays by patients the models never saw.", x=0.125, y=0.96)
    viz.save(fig, "20_readmission_calibration_benefit.png")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.76, left=0.28)
    m = metrics[metrics.metric == "roc_auc"].set_index("model").loc[order[:-1]]
    for i, (n, r) in enumerate(m.iterrows()):
        ax.errorbar(r.estimate, i, xerr=[[r.estimate - r.lo], [r.hi - r.estimate]], fmt="o", ms=7,
                    color=viz.INK_MUTED if i < 2 else viz.BLUE)
        ax.text(r.hi + 0.002, i, f"{r.estimate:.3f}", va="center", fontsize=9, color=viz.INK_SECONDARY)
    ax.set_yticks(range(len(m)), list(m.index)); ax.set_ylim(len(m) - 0.5, -0.5); ax.set_xlabel("ROC AUC")
    viz.fig_title(fig, "Readmission is hard to predict", "0.5 is a coin flip. Bars are 95% intervals from resampled patients.", x=0.02, y=0.95)
    viz.save(fig, "21_readmission_models.png")


if __name__ == "__main__":
    main()
