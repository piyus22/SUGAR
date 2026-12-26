#!/usr/bin/env python3
"""Find adults with undiagnosed diabetes without a blood test.

Train on NHANES 2007-2014, test on 2015-2018, then test the version with fewer
inputs on 2021-2023. Settings are tuned by leaving out one survey cycle at a
time, so the test years are never used to choose anything.
Needs `make nhanes`. Writes figures 16-17 and reports/tables/detection_*.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="Unknown solver options")
warnings.filterwarnings("ignore", message="LightGBM binary classifier")

from sugar import config as C, viz                                   # noqa: E402
from sugar.detection import (                                       # noqa: E402
    CORE, FULL, at_threshold, full_ada_score, load_detection, net_benefit, reduced_ada_score, weighted_metrics,
)
from sugar.survival import replicate_weights                        # noqa: E402

TRAIN, TEST = [5, 6, 7, 8], [9, 10]
N_DRAWS = 60
RISING = {"age", "bmi", "waist", "told_high_bp", "family_history", "gestational"}
CURVED = ["age", "bmi", "waist"]


def logistic(features, C_):
    curved = [f for f in CURVED if f in features]
    other = [f for f in features if f not in curved + ["ethnicity"]]
    pre = ColumnTransformer([
        ("curved", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 SplineTransformer(n_knots=4, degree=3, knots="quantile")), curved),
        ("other", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("ethnicity", OneHotEncoder(handle_unknown="ignore"), ["ethnicity"])])
    return make_pipeline(pre, LogisticRegression(C=C_, max_iter=5000))


def boosted(features, params):
    params = dict(params)
    # Risk may only rise with these, which stops small samples from bending them.
    if params.pop("monotone"):
        params["monotone_constraints"] = [int(f in RISING) for f in features]
    return LGBMClassifier(random_state=0, verbose=-1, n_jobs=1, subsample_freq=1, **params)


def draws(rng):
    for _ in range(N_DRAWS):
        yield {"n_estimators": int(rng.integers(50, 500)), "learning_rate": float(10 ** rng.uniform(-2, -1)),
               "num_leaves": int(rng.integers(3, 24)), "min_child_samples": int(rng.integers(20, 200)),
               "subsample": float(rng.uniform(0.5, 1)), "colsample_bytree": float(rng.uniform(0.4, 1)),
               "reg_lambda": float(10 ** rng.uniform(-1, 2)), "monotone": bool(rng.integers(0, 2))}


def out_of_fold(make, d, features):
    """Predict each training cycle with a model that never saw it."""
    p = np.zeros(len(d))
    for c in TRAIN:
        out = (d["cycle"] == c).to_numpy()
        p[out] = make().fit(d.loc[~out, features], d.loc[~out, "outcome"]).predict_proba(d.loc[out, features])[:, 1]
    return p


def tune(d, features):
    """Pick settings by log loss, which rewards honest probabilities, not only ranking."""
    options = [("Logistic regression", {"C": float(c)}) for c in 10 ** np.linspace(-3, 1, 9)]
    options += [("LightGBM", p) for p in draws(np.random.default_rng(0))]

    def score(kind, params):
        make = (lambda: logistic(features, params["C"])) if kind.startswith("Log") else (lambda: boosted(features, params))
        p = out_of_fold(make, d, features)
        return {"model": kind, "params": params, "log_loss": log_loss(d["outcome"], p, sample_weight=d["weight"]),
                "roc_auc": roc_auc_score(d["outcome"], p, sample_weight=d["weight"]), "oof": p, "make": make}

    got = pd.DataFrame(Parallel(n_jobs=4)(delayed(score)(*o) for o in options))
    return got, got.loc[got.groupby("model")["log_loss"].idxmin()].set_index("model")


def intervals(fn, reps):
    """Estimate from the survey weights, 95% interval from resampled clusters."""
    boot = pd.DataFrame([fn(reps[:, b]) for b in range(1, reps.shape[1])])
    return pd.DataFrame({"estimate": fn(reps[:, 0]), "lo": boot.quantile(0.025), "hi": boot.quantile(0.975)})


def main() -> None:
    viz.use_house_style()
    main_years, latest = load_detection()
    train = main_years[main_years["eligible"] & main_years["cycle"].isin(TRAIN)].reset_index(drop=True)

    def test_set(d):
        reps = np.column_stack([d["weight"], replicate_weights(d)])
        k = d["eligible"].to_numpy()
        return d[k].reset_index(drop=True), reps[k]

    tests = {"2015-2018": test_set(main_years[main_years["cycle"].isin(TEST)]), "2021-2023": test_set(latest)}
    sizes = pd.DataFrame([{"period": n, "n": len(d), "undiagnosed": int(d["outcome"].sum()),
                           "weighted_prevalence": np.average(d["outcome"], weights=d["weight"])}
                          for n, d in [("2007-2014 (training)", train)] + [(k, v[0]) for k, v in tests.items()]])
    sizes.round(4).to_csv(C.TABLES_DIR / "detection_samples.csv", index=False)
    print(sizes.round(4).to_string(index=False))

    searches, metrics, rules, curves, best_params = [], [], [], {}, []
    for inputs, features, ada in (("All inputs", FULL, full_ada_score), ("Core inputs", CORE, reduced_ada_score)):
        found, best = tune(train, features)
        searches.append(found.drop(columns=["oof", "make"]).assign(inputs=inputs))
        print(inputs); print(best[["log_loss", "roc_auc", "params"]].to_string())
        # The score is a count, so a one-variable logistic model turns it into a probability.
        ada_model = LogisticRegression(C=np.inf).fit(ada(train).to_frame("s"), train["outcome"])
        fitted = {m: best.loc[m, "make"]().fit(train[features], train["outcome"]) for m in best.index}
        for period, (d, reps) in tests.items():
            if inputs == "All inputs" and period == "2021-2023":
                continue
            pred = {"ADA risk test": ada_model.predict_proba(ada(d).to_frame("s"))[:, 1],
                    **{m: f.predict_proba(d[features])[:, 1] for m, f in fitted.items()}}
            curves[inputs, period] = pred
            y = d["outcome"].to_numpy()
            for m, p in pred.items():
                t = intervals(lambda w: weighted_metrics(y, p, w), reps)
                metrics.append(t.rename_axis("metric").reset_index().assign(inputs=inputs, period=period, model=m))
            for m in fitted:
                t = intervals(lambda w: {"roc_auc_gain": roc_auc_score(y, pred[m], sample_weight=w)
                                         - roc_auc_score(y, pred["ADA risk test"], sample_weight=w)}, reps)
                metrics.append(t.rename_axis("metric").reset_index().assign(inputs=inputs, period=period, model=m))
            if inputs == "All inputs":
                # Fair comparison: in the training years, flag as many people as the ADA cut-off of 5 does.
                share = np.average(ada(train) >= 5, weights=train["weight"])
                flags = {"ADA risk test": (ada(d) >= 5).to_numpy()}
                for m in fitted:
                    o = np.argsort(-best.loc[m, "oof"])
                    cum = train["weight"].to_numpy()[o].cumsum() / train["weight"].sum()
                    cut = best.loc[m, "oof"][o][np.searchsorted(cum, share)]
                    flags[m] = pred[m] >= cut
                for m, f in flags.items():
                    rules.append(intervals(lambda w: at_threshold(y, f, w), reps)
                                 .rename_axis("metric").reset_index().assign(period=period, model=m))
        if inputs == "All inputs":
            final = fitted["LightGBM"]

    metrics = pd.concat(metrics)[["inputs", "period", "model", "metric", "estimate", "lo", "hi"]]
    metrics.round(4).to_csv(C.TABLES_DIR / "detection_metrics.csv", index=False)
    rules = pd.concat(rules)[["period", "model", "metric", "estimate", "lo", "hi"]]
    rules.round(4).to_csv(C.TABLES_DIR / "detection_screening.csv", index=False)
    pd.concat(searches).round(5).to_csv(C.TABLES_DIR / "detection_tuning.csv", index=False)
    show = lambda t, idx: t.assign(v=t.apply(lambda r: f"{r.estimate:.3f} ({r.lo:.3f}, {r.hi:.3f})", axis=1)).pivot(index=idx, columns="metric", values="v").to_string()
    print(show(metrics, ["inputs", "period", "model"])); print(show(rules, ["period", "model"]))

    import shap
    x = train[FULL].copy()
    values = shap.TreeExplainer(final).shap_values(x)
    values = values[1] if isinstance(values, list) else values
    imp = pd.Series(np.abs(values).mean(0), index=FULL).sort_values(ascending=False)
    imp.rename("mean_abs_shap").rename_axis("input").round(4).to_csv(C.TABLES_DIR / "detection_importance.csv")
    print(imp.round(3).to_string())

    # ---- Figure 16: calibration and decision curve on 2015-2018 --------------------
    d, reps = tests["2015-2018"]; pred = curves["All inputs", "2015-2018"]
    y, w = d["outcome"].to_numpy(), reps[:, 0]
    color = {"ADA risk test": viz.INK_MUTED, "Logistic regression": viz.BLUE, "LightGBM": viz.ORANGE}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(top=0.74, wspace=0.25)
    a.plot([0, .3], [0, .3], color=viz.AXIS, lw=1, zorder=1)
    grid = np.linspace(0.01, 0.15, 57)
    for m in color:
        o = np.argsort(pred[m]); cum = w[o].cumsum() / w.sum()
        bins = np.minimum((cum * 8).astype(int), 7)
        px = [np.average(pred[m][o][bins == i], weights=w[o][bins == i]) for i in range(8) if (bins == i).any()]
        py = [np.average(y[o][bins == i], weights=w[o][bins == i]) for i in range(8) if (bins == i).any()]
        a.plot(px, py, "-o", ms=5, color=color[m], label=m)
        b.plot(grid, 1000 * net_benefit(y, pred[m], w, grid), color=color[m], label=m)
    b.plot(grid, 1000 * net_benefit(y, np.ones(len(y)), w, grid), color=viz.INK_SECONDARY, ls="--", lw=1.2, label="Test everyone")
    b.axhline(0, color=viz.AXIS, lw=1)
    a.set_xlim(0, .2); a.set_ylim(0, .2)
    for ax in (a,):
        ax.set_xticks([0, .05, .1, .15, .2], ["0%", "5%", "10%", "15%", "20%"])
        ax.set_yticks([0, .05, .1, .15, .2], ["0%", "5%", "10%", "15%", "20%"])
    a.set_xlabel("Predicted risk"); a.set_ylabel("Actually undiagnosed")
    a.set_title("Calibration: on the line is good", fontsize=11, pad=8); a.legend(loc="upper left")
    b.set_xticks([.01, .05, .1, .15], ["1%", "5%", "10%", "15%"]); b.set_ylim(-5, 45)
    b.set_xlabel("Risk at which you would order a blood test"); b.set_ylabel("Net benefit per 1,000 adults")
    b.set_title("Decision curve: higher is better", fontsize=11, pad=8); b.legend(loc="upper right")
    auc = metrics[(metrics.metric == "roc_auc") & (metrics.inputs == "All inputs")].set_index("model")["estimate"]
    viz.fig_title(fig, "Finding undiagnosed diabetes without a blood test",
                  "Tested on 2015-2018. ROC AUC: " + ", ".join(f"{m} {auc[m]:.2f}" for m in color) + ".", x=0.125, y=0.95)
    viz.footnote(fig, "NHANES, survey-weighted. Trained on 2007-2014. Calibration points are eighths of the population.")
    viz.save(fig, "16_detection_calibration_benefit.png")

    # ---- Figure 17: does it hold up later? ------------------------------------------
    t = metrics[(metrics.metric == "roc_auc") & (metrics.inputs == "Core inputs")]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(top=0.72, left=0.2)
    for i, m in enumerate(color):
        r = t[t.model == m].set_index("period").loc[list(tests)]
        yy = np.arange(2) + (i - 1) * 0.2
        ax.errorbar(r["estimate"], yy, xerr=[r["estimate"] - r["lo"], r["hi"] - r["estimate"]], fmt="o", ms=6, color=color[m],
                    label="ADA risk test, 4 of 7 items" if m.startswith("ADA") else m)
    ax.set_yticks([0, 1], list(tests)); ax.set_ylim(1.6, -0.6); ax.set_xlim(0.6, 0.9)
    ax.set_xlabel("ROC AUC (0.5 is guessing)"); ax.legend(loc="lower left", ncol=3, fontsize=8)
    viz.title(ax, "Performance in later survey years", "Same models, using only the inputs asked in both periods. Bars are 95% intervals.")
    viz.save(fig, "17_detection_later_years.png")


if __name__ == "__main__":
    main()
