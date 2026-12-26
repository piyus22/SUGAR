#!/usr/bin/env python3
"""Predict 10-year survival: penalised Cox against three machine learning models.

Train on NHANES 1999-2004, test on 2005-2008. Everyone in those years has 10 or
more years of possible follow-up. Settings are tuned by leaving out one survey
cycle at a time; --saved-tuning reuses the last search. Needs `make nhanes survival`. Writes figures 18-19,
reports/tables/survival_ml_*.csv and web/public/data/survival_model.json for the app.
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
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from sugar import config as C, viz                                   # noqa: E402
from sugar.neural import DeepSurv                                    # noqa: E402
from sugar.survival import replicate_weights                         # noqa: E402
from sugar.survival_ml import (                                      # noqa: E402
    BINARY, ETHNICITY, GRID, NUMERIC, TEST, TRAIN, Scorer, breslow, load_ten_year, survival_from_risk, terms,
)

RAW = NUMERIC + BINARY + ["Mexican American", "Other Hispanic", "Non-Hispanic Black", "Other"]
MODELS = {
    "Age and sex only": [{"alpha": 1e-4, "l1_ratio": 0.01}],
    "Penalised Cox": [{"alpha": float(a), "l1_ratio": r} for a in 10 ** np.linspace(-4, -1.5, 6) for r in (0.1, 0.9)],
    "Random survival forest": [{"min_samples_leaf": leaf, "max_features": f} for leaf in (15, 30, 80) for f in (0.3, 0.6, 0.9)],
    "Gradient boosting": [{"n_estimators": n, "learning_rate": 0.08, "max_depth": k, "subsample": 0.5,
                           "min_samples_leaf": 40} for n in (100, 200, 400) for k in (2, 3)],
    "Neural network (DeepSurv)": [{"hidden": h, "learning_rate": 2e-3, "weight_decay": wd, "dropout": 0.2, "epochs": ep}
                                  for h in ((16,), (32, 16)) for wd in (0.01, 0.3) for ep in (30, 80, 160)],
}


def fit(name, params, train, medians):
    """Return a function that turns people into survival curves on GRID."""
    y = Surv.from_arrays(train["event10"].astype(bool), train["time10"])
    if name == "Random survival forest":
        m = RandomSurvivalForest(n_estimators=150, max_samples=0.5, random_state=0, n_jobs=1, **params)
        m.fit(terms(train, medians)[RAW], y)
        at = np.searchsorted(m.unique_times_, GRID, side="right") - 1

        def curves(d):
            s = m.predict_survival_function(terms(d, medians)[RAW], return_array=True)
            return np.where(at >= 0, s[:, np.maximum(at, 0)], 1.0)
        return curves, m
    if name == "Gradient boosting":
        m = GradientBoostingSurvivalAnalysis(random_state=0, **params).fit(terms(train, medians)[RAW], y)
        risk = lambda d: m.predict(terms(d, medians)[RAW])
    else:
        columns = (["age", "age_squared", "male"] if name.startswith("Age") else
                   list(terms(train, medians).columns) if name.startswith("Pen") else RAW)
        scale = StandardScaler().fit(terms(train, medians)[columns])
        x = lambda d: scale.transform(terms(d, medians)[columns])
        if name.startswith("Neural"):
            # Five networks from different random starts, averaged: a single one is unstable.
            nets = [DeepSurv(seed=s, **params).fit(x(train), train["time10"], train["event10"]) for s in range(5)]
            m, risk = nets, lambda d: np.mean([n.predict(x(d)) for n in nets], axis=0)
        else:
            m = CoxnetSurvivalAnalysis(alphas=[params["alpha"]], l1_ratio=params["l1_ratio"], max_iter=200000).fit(x(train), y)
            m.columns, m.scale = columns, scale
            risk = lambda d: x(d) @ m.coef_[:, 0]
    base = breslow(risk(train), train["time10"], train["event10"])
    return (lambda d: survival_from_risk(risk(d), base)), (m, base)


def main() -> None:
    viz.use_house_style()
    d = load_ten_year()
    train, test = (d[d["cycle"].isin(c)].reset_index(drop=True) for c in (TRAIN, TEST))
    print(f"train {len(train):,} ({train['event10'].sum():,} deaths in 10 years), test {len(test):,} ({test['event10'].sum():,})")

    def validate(name, params, held_out):
        a, b = train[train["cycle"] != held_out], train[train["cycle"] == held_out]
        curves, _ = fit(name, params, a, a[NUMERIC + BINARY].median())
        s = Scorer(b)
        got = s.score(s.prepare(curves(b)), b["weight"])
        return {"model": name, "params": json.dumps(params), "held_out": held_out,
                "integrated_brier": got["integrated_brier"], "c_index": got["c_index"]}

    tuning_file = C.TABLES_DIR / "survival_ml_tuning.csv"
    jobs = [(n, p, c) for n, ps in MODELS.items() for p in ps for c in TRAIN]
    jobs.sort(key=lambda j: not j[0].startswith(("Random", "Gradient")))     # slow ones first
    if "--saved-tuning" in sys.argv:
        cv = pd.read_csv(tuning_file)
    else:
        cv = pd.DataFrame(Parallel(n_jobs=4)(delayed(validate)(*j) for j in jobs))
        cv = cv.groupby(["model", "params"], as_index=False)[["integrated_brier", "c_index"]].mean()
        cv.round(6).to_csv(tuning_file, index=False)
    best = cv.loc[cv.groupby("model")["integrated_brier"].idxmin()].set_index("model")
    print(best.to_string())

    medians = train[NUMERIC + BINARY].median()
    reps = np.column_stack([test["weight"], replicate_weights(test)])
    scorer, curves, fitted, rows, scores = Scorer(test), {}, {}, [], {}
    final = Parallel(n_jobs=4, prefer="threads")(
        delayed(fit)(n, json.loads(best.loc[n, "params"]), train, medians) for n in MODELS)
    for name, (fn, model) in zip(MODELS, final):
        curves[name], fitted[name] = fn(test), model
        p = scorer.prepare(curves[name])
        scores[name] = pd.DataFrame([scorer.score(p, reps[:, b]) for b in range(reps.shape[1])])
        for metric in scores[name]:
            v = scores[name][metric]
            gain = v - scores["Penalised Cox"][metric] if "Penalised Cox" in scores else v * np.nan
            rows.append({"model": name, "metric": metric, "estimate": v[0], "lo": v[1:].quantile(.025), "hi": v[1:].quantile(.975),
                         "minus_cox": gain[0], "minus_cox_lo": gain[1:].quantile(.025), "minus_cox_hi": gain[1:].quantile(.975)})
        # Whole follow-up to 2019, where people are censored at different times: Harrell and Uno now differ.
        full = Surv.from_arrays(test["death"].astype(bool), test["years"])
        rows.append({"model": name, "metric": "uno_c_14y_unweighted",
                     "estimate": concordance_index_ipcw(full, full, -curves[name][:, -1], tau=14)[0]})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(C.TABLES_DIR / "survival_ml_metrics.csv", index=False)
    print(out.pivot(index="model", columns="metric", values="estimate").loc[list(MODELS)].round(4).T.to_string())
    print(out[out.metric.isin(["c_index", "integrated_brier"])].round(4).to_string(index=False))

    # ---- Which inputs matter: shuffle one and see how much the C-index falls ----------
    rng, w = np.random.default_rng(0), test["weight"].to_numpy()
    groups = {"Age": ["age"], "Sex": ["male"], "Diabetes status": ["undiagnosed", "diagnosed", "hba1c"],
              "Smoking": ["former_smoker", "current_smoker"], "Blood pressure": ["systolic_bp", "told_high_bp"],
              "Cholesterol": ["cholesterol", "hdl"], "Heart disease or stroke": ["heart_or_stroke"], "Cancer": ["cancer"],
              "BMI": ["bmi"], "Income and education": ["income_ratio", "education"], "Ethnicity": ["ethnicity"]}
    imp = []
    for name in ("Penalised Cox", "Gradient boosting"):
        fn = dict(zip(MODELS, final))[name][0]
        for g, cols in groups.items():
            drop = []
            for _ in range(5):
                z = test.copy(); z[cols] = z[cols].to_numpy()[rng.permutation(len(z))]
                drop.append(scores[name]["c_index"][0] - scorer.score(scorer.prepare(fn(z)), w)["c_index"])
            imp.append({"model": name, "input": g, "c_index_drop": np.mean(drop)})
    imp = pd.DataFrame(imp)
    imp.round(4).to_csv(C.TABLES_DIR / "survival_ml_importance.csv", index=False)
    print(imp.pivot(index="input", columns="model", values="c_index_drop").sort_values("Penalised Cox", ascending=False).round(4))

    # ---- Export the Cox model for the browser -----------------------------------------
    m, base = fitted["Penalised Cox"]
    raw_coef = m.coef_[:, 0] / m.scale.scale_
    offset = -float(raw_coef @ m.scale.mean_)
    keep = np.abs(raw_coef) > 1e-12
    model = {"kind": "penalised Cox, 10-year survival", "trained_on": "NHANES 1999-2004", "times": GRID.tolist(),
             "baseline_cumulative_hazard": base.tolist(), "offset": offset, "medians": medians.to_dict(),
             # Someone who does not know their HbA1c gets the middle value for their own group.
             # Ethnicity left blank counts as the US adult mix.
             "ethnicity_share": {e: float(np.average(train["ethnicity"] == e, weights=train["weight"])) for e in ETHNICITY},
             "hba1c_by_group": train.groupby("group")["hba1c"].median().to_dict(),
             "coefficients": {c: float(v) for c, v, k in zip(m.columns, raw_coef, keep) if k}}
    out_file = C.ROOT / "web" / "public" / "data" / "survival_model.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(model, indent=1))

    # ---- Figures ----------------------------------------------------------------------
    color = dict(zip(MODELS, [viz.INK_MUTED, viz.BLUE, viz.AQUA, viz.ORANGE, viz.VIOLET if hasattr(viz, "VIOLET") else "#8250C4"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    fig.subplots_adjust(top=0.74, left=0.2, wspace=0.08)
    for ax, metric, label in zip(axes, ("c_index", "integrated_brier"),
                                 ("C-index: higher is better", "Integrated Brier score: lower is better")):
        t = out[out.metric == metric].set_index("model").loc[list(MODELS)]
        for i, (n, r) in enumerate(t.iterrows()):
            ax.errorbar(r.estimate, i, xerr=[[r.estimate - r.lo], [r.hi - r.estimate]], fmt="o", ms=7, color=color[n])
            ax.text(r.hi, i - 0.22, f"{r.estimate:.3f}", ha="right", fontsize=9, color=viz.INK_SECONDARY)
        ax.set_title(label, fontsize=11, pad=8)
    axes[0].set_yticks(range(len(MODELS)), list(MODELS)); axes[0].set_ylim(len(MODELS) - 0.5, -0.6)
    viz.fig_title(fig, "Predicting 10-year survival: five models on the same people",
                  "Trained on 1999-2004, tested on 2005-2008.", x=0.02, y=0.95)
    viz.footnote(fig, "NHANES, survey-weighted. Bars are 95% intervals from resampled clusters.")
    viz.save(fig, "18_survival_models.png")

    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 3.9), sharey=True)
    fig.subplots_adjust(top=0.7, wspace=0.1)
    for ax, n in zip(axes, MODELS):
        p = 1 - curves[n][:, -1]
        o = np.argsort(p); bins = np.minimum((w[o].cumsum() / w.sum() * 10).astype(int), 9)
        px = [np.average(p[o][bins == b], weights=w[o][bins == b]) for b in range(10)]
        py = [np.average(test["event10"].to_numpy()[o][bins == b], weights=w[o][bins == b]) for b in range(10)]
        ax.plot([0, 1], [0, 1], color=viz.AXIS, lw=1); ax.plot(px, py, "-o", ms=5, color=color[n])
        ax.set_title(n, fontsize=10, pad=8); ax.set_xlim(0, .7); ax.set_ylim(0, .7)
        ax.set_xticks([0, .3, .6], ["0%", "30%", "60%"]); ax.set_yticks([0, .3, .6], ["0%", "30%", "60%"])
    axes[0].set_ylabel("Died within 10 years"); axes[2].set_xlabel("Predicted risk of death within 10 years")
    viz.fig_title(fig, "Are the predicted risks right?", "Points on the line mean the predicted share actually died. Each point is a tenth of the population.", x=0.125, y=0.97)
    viz.save(fig, "19_survival_calibration.png")


if __name__ == "__main__":
    main()
