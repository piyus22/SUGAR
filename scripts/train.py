#!/usr/bin/env python3
"""Stage 2 - the performance cliff.

Trains the model variants that isolate where the headline 0.98 comes from, each
over several seeds so the reported numbers carry a spread rather than depending
on one lucky split. Writes reports/tables/model_comparison*.csv and the trained
screening model to models/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from sugar import config as C            # noqa: E402
from sugar import viz                     # noqa: E402
from sugar.clinical import ada_risk_probability, describe_reduction  # noqa: E402
from sugar.data import load_analysis, load_raw, clean, assign_cohort  # noqa: E402
from sugar.evaluate import evaluate       # noqa: E402
from sugar.features import get_xy         # noqa: E402
from sugar.models import build_model, fit_predict, make_split  # noqa: E402

viz.use_house_style()
print("\n" + "=" * 78 + "\nSTAGE 2 - MODEL COMPARISON\n" + "=" * 78)

# --------------------------------------------------------------------------- #
# Variants. Each isolates exactly one decision.
# --------------------------------------------------------------------------- #
VARIANTS = [
    ("v1_leaky_raw",     "As published: all features, raw data",      "raw",      "all",       "smote"),
    ("v2_leaky_clean",   "All features, cleaned data",                "clean",    "all",       "none"),
    ("v3_screening",     "Screening model: no diagnostic criteria",   "clean",    "screening", "none"),
    ("v4_screening_smote", "Screening model + SMOTE",                 "clean",    "screening", "smote"),
    ("v4b_screening_weights", "Screening model + class weights",       "clean",    "screening", "weights"),
    ("v5_ambiguous",     "Ambiguous cohort only, all features",       "ambiguous", "all",      "none"),
    ("v6_ambiguous_scr", "Ambiguous cohort, no diagnostic criteria",  "ambiguous", "screening", "none"),
]


def get_frame(source: str) -> pd.DataFrame:
    if source == "raw":
        df = load_raw()
        df["cohort"] = assign_cohort(df)
        return df
    if source == "clean":
        return load_analysis()[0]
    if source == "ambiguous":
        return load_analysis(cohort="ambiguous")[0]
    raise ValueError(source)


rows, artifacts = [], {}
seed_accs = []
for key, desc, source, fset, balance in VARIANTS:
    df = get_frame(source)
    X, y = get_xy(df, fset)
    per_seed = []
    for seed in range(C.SEED, C.SEED + C.N_SEEDS):
        sp = make_split(X, y, seed=seed)
        model = build_model(list(X.columns), balance=balance, seed=seed)
        probs = fit_predict(model, sp)
        ev = evaluate(sp.y_test, probs["test"], 0.5, key)
        per_seed.append(ev)
        if key == "v1_leaky_raw":
            seed_accs.append((ev["tp"] + ev["tn"]) / ev["n"])
        if seed == C.SEED:
            artifacts[key] = {"model": model, "split": sp, "probs": probs, "df": df}

    agg = {"variant": key, "description": desc, "source": source,
           "features": fset, "balance": balance,
           "n": per_seed[0]["n"], "prevalence": round(per_seed[0]["prevalence"], 4)}
    for m in ("roc_auc", "pr_auc", "brier", "ece", "precision", "recall", "f1"):
        vals = [p[m] for p in per_seed]
        agg[m] = round(float(np.mean(vals)), 4)
        agg[f"{m}_sd"] = round(float(np.std(vals)), 4)
    rows.append(agg)
    print(f"  {key:20s} ROC {agg['roc_auc']:.4f}+-{agg['roc_auc_sd']:.4f}   "
          f"PR {agg['pr_auc']:.4f}+-{agg['pr_auc_sd']:.4f}   n={agg['n']:,}")

comp = pd.DataFrame(rows)

# --------------------------------------------------------------------------- #
# Like-for-like: the four-line rule scored on the SAME held-out rows
# --------------------------------------------------------------------------- #
# Scoring the rule on the full dataset and the model on its test split would
# compare different row sets. Both are evaluated on the identical test index here
# so the headline comparison is apples-to-apples.
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402

from sugar.data import rule_only_prediction  # noqa: E402

v1 = artifacts["v1_leaky_raw"]
test_idx = v1["split"].X_test.index
y_true = v1["split"].y_test
rule_pred = rule_only_prediction(v1["df"].loc[test_idx])
model_pred = (v1["probs"]["test"] >= 0.5).astype(int)

# The v1 search was fitted on the full 80% (train + validation here), so refit the
# tuned parameters on the same rows. The held-out 20% is identical.
_sp = v1["split"]
tuned = build_model(list(_sp.X_train.columns), balance="smote", seed=C.SEED, **C.V1_TUNED_PARAMS)
tuned.fit(pd.concat([_sp.X_train, _sp.X_val]), pd.concat([_sp.y_train, _sp.y_val]))
tuned_pred = (tuned.predict_proba(_sp.X_test)[:, 1] >= 0.5).astype(int)

head = pd.DataFrame([
    {"contender": "Tuned LightGBM (v1 randomised search, SMOTE)",
     "accuracy": accuracy_score(y_true, tuned_pred),
     "precision": precision_score(y_true, tuned_pred, zero_division=0),
     "recall": recall_score(y_true, tuned_pred, zero_division=0),
     "f1": f1_score(y_true, tuned_pred, zero_division=0)},
    {"contender": "Fixed-setting LightGBM (all features, SMOTE)",
     "accuracy": accuracy_score(y_true, model_pred),
     "precision": precision_score(y_true, model_pred, zero_division=0),
     "recall": recall_score(y_true, model_pred, zero_division=0),
     "f1": f1_score(y_true, model_pred, zero_division=0)},
    {"contender": "Four-line rule (no machine learning)",
     "accuracy": accuracy_score(y_true, rule_pred),
     "precision": precision_score(y_true, rule_pred, zero_division=0),
     "recall": recall_score(y_true, rule_pred, zero_division=0),
     "f1": f1_score(y_true, rule_pred, zero_division=0)},
])
head.to_csv(C.TABLES_DIR / "rule_vs_model_same_test.csv", index=False)
print(f"\n--- Rule vs both LightGBM models on the SAME {len(y_true):,} held-out rows ---")
print(head.round(4).to_string(index=False))
d_acc = head.accuracy.iloc[2] - head.accuracy.iloc[0]
d_f1 = head.f1.iloc[2] - head.f1.iloc[0]
print(f"  rule - tuned model:  accuracy {d_acc:+.4f}   F1 {d_f1:+.4f}   "
      f"(fixed-setting accuracy SD across {C.N_SEEDS} seeds: {np.std([a for a in seed_accs]):.4f})")

# --------------------------------------------------------------------------- #
# External comparator: the published ADA questionnaire on the same patients
# --------------------------------------------------------------------------- #
ref = artifacts["v3_screening"]
ada_prob = ada_risk_probability(ref["df"].loc[ref["split"].X_test.index])
ada_row = evaluate(ref["split"].y_test, ada_prob.to_numpy(), 0.5, "ada_score")
comp = pd.concat([comp, pd.DataFrame([{
    "variant": "ref_ada_score", "description": "Reduced ADA risk questionnaire (published)",
    "source": "clean", "features": "screening", "balance": "n/a",
    "n": ada_row["n"], "prevalence": round(ada_row["prevalence"], 4),
    "roc_auc": round(ada_row["roc_auc"], 4), "pr_auc": round(ada_row["pr_auc"], 4),
    "brier": round(ada_row["brier"], 4), "ece": round(ada_row["ece"], 4),
}])], ignore_index=True)

comp.to_csv(C.TABLES_DIR / "model_comparison.csv", index=False)
print(f"\n  {'ref_ada_score':20s} ROC {ada_row['roc_auc']:.4f}          "
      f"PR {ada_row['pr_auc']:.4f}   ({describe_reduction()})")

# --------------------------------------------------------------------------- #
# Persist the deployable model + everything the later stages need
# --------------------------------------------------------------------------- #
joblib.dump(ref["model"], C.MODELS_DIR / "screening_model.pkl")
joblib.dump(artifacts["v2_leaky_clean"]["model"], C.MODELS_DIR / "leaky_model.pkl")
np.savez(
    C.MODELS_DIR / "predictions.npz",
    scr_val=ref["probs"]["val"], scr_test=ref["probs"]["test"],
    scr_y_val=ref["split"].y_val.to_numpy(), scr_y_test=ref["split"].y_test.to_numpy(),
    scr_test_index=ref["split"].X_test.index.to_numpy(),
    smote_test=artifacts["v4_screening_smote"]["probs"]["test"],
    leaky_test=artifacts["v2_leaky_clean"]["probs"]["test"],
    leaky_y_test=artifacts["v2_leaky_clean"]["split"].y_test.to_numpy(),
    ada_test=ada_prob.to_numpy(),
)
print(f"  [model] models/screening_model.pkl")

# --------------------------------------------------------------------------- #
# FIGURE 3 - the cliff
# --------------------------------------------------------------------------- #
show = ["v1_leaky_raw", "v2_leaky_clean", "v3_screening", "v6_ambiguous_scr", "ref_ada_score"]
labels = ["Published model\n(all features, raw)", "All features\n(cleaned)",
          "Screening model\n(no lab criteria)", "Ambiguous cohort\n(no lab criteria)",
          "ADA questionnaire\n(published baseline)"]
sub = comp.set_index("variant").loc[show]
ypos = np.arange(len(show))[::-1]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
fig.subplots_adjust(top=0.74, wspace=0.08)
for ax, metric, color, name in [(axes[0], "roc_auc", viz.BLUE, "ROC AUC"),
                                (axes[1], "pr_auc", viz.ORANGE, "PR-AUC")]:
    vals = sub[metric].to_numpy()
    bars = ax.barh(ypos, vals, color=color, height=0.6, zorder=3)
    err = sub.get(f"{metric}_sd", pd.Series(np.zeros(len(sub)), index=sub.index)).fillna(0).to_numpy()
    ax.errorbar(vals, ypos, xerr=err, fmt="none", ecolor=viz.INK_MUTED, elinewidth=1.2, capsize=3, zorder=4)
    viz.bar_value_labels(ax, bars, fmt="{:.3f}")
    ax.set_xlim(0, 1.13)
    ax.set_xticks([0, .25, .5, .75, 1.0])
    ax.set_xlabel(name)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(labels, fontsize=9)
# Prevalence line: PR-AUC of a coin flip is the base rate, not 0.5.
prev = float(sub.loc["v3_screening", "prevalence"])
axes[1].axvline(prev, color=viz.CRITICAL, ls=(0, (4, 3)), lw=1.4, zorder=2)
axes[1].annotate(f"no-skill floor\n({prev:.0%} prevalence)", xy=(prev, ypos[0] + 0.45),
                 xytext=(6, 0), textcoords="offset points", fontsize=8.5,
                 color=viz.CRITICAL, va="center", ha="left")

drop_roc = sub.loc["v2_leaky_clean", "roc_auc"] - sub.loc["v3_screening", "roc_auc"]
drop_pr = sub.loc["v2_leaky_clean", "pr_auc"] - sub.loc["v3_screening", "pr_auc"]
viz.fig_title(fig,
    f"Removing the diagnostic criteria costs {drop_roc:.2f} ROC AUC \u2014 and {drop_pr:.2f} PR-AUC",
    f"ROC AUC falls {drop_roc:.2f} and looks survivable. PR-AUC, the metric that matters at "
    f"{prev:.0%} prevalence, falls {drop_pr:.2f}\n"
    "— from strong to barely above chance. Bars show the mean of "
    f"{C.N_SEEDS} seeds; whiskers show ±1 SD.",
    x=0.045, y=1.0)
viz.footnote(fig, "Held-out test sets, never used for model or threshold selection. "
                  "The ADA questionnaire is a reduced 4-of-7-item version (see sugar.clinical).")
viz.save(fig, "03_performance_cliff.png")

(C.TABLES_DIR / "model_comparison_summary.json").write_text(json.dumps({
    "roc_drop": float(drop_roc), "pr_drop": float(drop_pr),
    "prevalence": prev, "n_seeds": C.N_SEEDS,
}, indent=2))
print()
