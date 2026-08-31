#!/usr/bin/env python3
"""Stage 3 - clinical evaluation of the screening model.

Answers the questions an accuracy table cannot: are the probabilities honest,
where should the decision threshold sit, is acting on the model better than the
default policy, and does it work as well for every subgroup.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from sugar import config as C            # noqa: E402
from sugar import viz                     # noqa: E402
from sugar.data import load_analysis      # noqa: E402
from sugar.evaluate import (              # noqa: E402
    bootstrap_ci, calibration_table, choose_threshold, decision_curve, evaluate,
    subgroup_report, threshold_sweep,
)

viz.use_house_style()
print("\n" + "=" * 78 + "\nSTAGE 3 - CLINICAL EVALUATION\n" + "=" * 78)

P = np.load(C.MODELS_DIR / "predictions.npz")
y_val, p_val = P["scr_y_val"], P["scr_val"]
y_test, p_test = P["scr_y_test"], P["scr_test"]
p_smote, p_ada = P["smote_test"], P["ada_test"]
df, _ = load_analysis()
test_df = df.loc[P["scr_test_index"]].reset_index(drop=True)

# --------------------------------------------------------------------------- #
# 1. Threshold selection - decided on validation, then frozen
# --------------------------------------------------------------------------- #
print("\n--- Operating points (chosen on validation, scored on test) ---")
print(f"{'strategy':16s} {'thresh':>7s} {'precision':>10s} {'recall':>8s} {'spec':>7s} "
      f"{'flagged':>8s} {'missed':>7s}")
ops = {}
for strat in ("default", "f1", "target_recall", "cost"):
    ch = choose_threshold(y_val, p_val, strat)
    ev = evaluate(y_test, p_test, ch["threshold"], strat)
    ops[strat] = {**ch, **{f"test_{k}": v for k, v in ev.items()}}
    print(f"{strat:16s} {ch['threshold']:7.3f} {ev['precision']:10.3f} {ev['recall']:8.3f} "
          f"{ev['specificity']:7.3f} {(ev['tp']+ev['fp'])/ev['n']:8.1%} {ev['fn']:7d}")

CHOSEN = "target_recall"
thr = ops[CHOSEN]["threshold"]
print(f"\n  Operating point adopted: {CHOSEN} at p >= {thr:.3f}")
print("  Rationale: a screening tool exists to rule out. Missing a case delays diagnosis")
print("  by years; a false positive costs one confirmatory HbA1c test.")

# --------------------------------------------------------------------------- #
# 1b. Uncertainty on the headline metrics
# --------------------------------------------------------------------------- #
print("\n--- Bootstrap 95% CIs (2,000 resamples of the test set) ---")
cis = {}
for name, pr in [("screening model", p_test), ("ADA questionnaire", p_ada)]:
    for metric in ("roc_auc", "pr_auc"):
        ci = bootstrap_ci(y_test, pr, metric=metric)
        cis[f"{name}|{metric}"] = ci
        print(f"  {name:20s} {metric:8s} {ci['point']:.4f}  [{ci['lo']:.4f}, {ci['hi']:.4f}]")
lo_m = cis["screening model|pr_auc"]["lo"]
hi_a = cis["ADA questionnaire|pr_auc"]["hi"]
print(f"\n  PR-AUC intervals {'do NOT overlap' if lo_m > hi_a else 'OVERLAP'} "
      f"(model lo {lo_m:.3f} vs ADA hi {hi_a:.3f}) -> the improvement over the "
      f"published questionnaire is {'statistically supported' if lo_m > hi_a else 'NOT clearly separable'}.")

# --------------------------------------------------------------------------- #
# 2. Calibration - are the probabilities honest?
# --------------------------------------------------------------------------- #
cal_plain = calibration_table(y_test, p_test)
cal_smote = calibration_table(y_test, p_smote)
plain_ev = evaluate(y_test, p_test, thr, "screening")
smote_ev = evaluate(y_test, p_smote, thr, "screening+SMOTE")
print("\n--- Calibration ---")
print(f"  no resampling   Brier {plain_ev['brier']:.4f}   ECE {plain_ev['ece']:.4f}")
print(f"  with SMOTE      Brier {smote_ev['brier']:.4f}   ECE {smote_ev['ece']:.4f}")
print(f"  => SMOTE inflates predicted risk by {smote_ev['ece']/max(plain_ev['ece'],1e-9):.0f}x on ECE; "
      "it trains on a 50/50 world that does not exist.")

# --------------------------------------------------------------------------- #
# 3. Decision curve analysis
# --------------------------------------------------------------------------- #
dca = decision_curve(y_test, p_test)
dca_ada = decision_curve(y_test, p_ada)
useful = dca[dca.advantage > 0]
rng = (float(useful.threshold.min()), float(useful.threshold.max())) if len(useful) else (np.nan, np.nan)
print("\n--- Decision curve analysis ---")
print(f"  Model beats both treat-all and treat-none for threshold probabilities "
      f"{rng[0]:.0%} to {rng[1]:.0%}.")
print(f"  Chosen operating point p={thr:.3f} sits "
      f"{'INSIDE' if rng[0] <= thr <= rng[1] else 'OUTSIDE'} that useful range.")

# --------------------------------------------------------------------------- #
# 4. Subgroups
# --------------------------------------------------------------------------- #
test_df["age_band"] = pd.cut(test_df.age, [18, 35, 50, 65, 200],
                             labels=["18-34", "35-49", "50-64", "65+"], right=False)
print("\n--- Subgroup performance at the adopted threshold ---")
sub_frames = {}
for by in ("gender", "age_band", "smoking_history"):
    r = subgroup_report(test_df, y_test, p_test, by, thr)
    sub_frames[by] = r
    print(f"\n  by {by}:")
    print(r[["group", "n", "prevalence", "roc_auc", "precision", "recall", "reliable"]]
          .to_string(index=False, na_rep="--"))
    r.to_csv(C.TABLES_DIR / f"subgroup_{by}.csv", index=False)

# --------------------------------------------------------------------------- #
# FIGURE 4 - calibration
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(6.6, 5.4))
fig.subplots_adjust(top=0.78)
lim = max(cal_plain.predicted.max(), cal_plain.observed.max(),
          cal_smote.predicted.max(), cal_smote.observed.max()) * 1.08
ax.plot([0, lim], [0, lim], color=viz.INK_MUTED, ls=(0, (4, 3)), lw=1.2, zorder=2)
ax.annotate("perfect calibration", xy=(lim * 0.62, lim * 0.62), xytext=(0, -14),
            textcoords="offset points", fontsize=8.5, color=viz.INK_MUTED, rotation=38)
for tab, color, name in [(cal_plain, viz.BLUE, "No resampling"), (cal_smote, viz.ORANGE, "With SMOTE")]:
    ax.plot(tab.predicted, tab.observed, "-o", color=color, ms=6, zorder=3, label=name)
    r = tab.iloc[-1]
    viz.label_end(ax, r.predicted, r.observed, name, color, dx=8, dy=6)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Predicted probability of diabetes")
ax.set_ylabel("Observed frequency of diabetes")
ax.legend(loc="upper left")
viz.title(ax, "SMOTE buys recall by lying about risk",
          f"Without resampling the curve tracks the diagonal (ECE {plain_ev['ece']:.3f}).\n"
          f"SMOTE trains on an artificial 50/50 world, so every probability it emits\n"
          f"is inflated (ECE {smote_ev['ece']:.3f}) — unusable as a number shown to a patient.")
viz.footnote(fig, f"Deciles of predicted risk, held-out test set (n = {len(y_test):,}). "
                  "Ranking ability is nearly unchanged; only the probability scale breaks.")
viz.save(fig, "04_calibration.png")

# --------------------------------------------------------------------------- #
# FIGURE 5 - threshold
# --------------------------------------------------------------------------- #
sweep = threshold_sweep(y_test, p_test)
fig, ax = plt.subplots(figsize=(8.6, 5.2))
fig.subplots_adjust(top=0.76)
ax.plot(sweep.threshold, sweep.recall, color=viz.BLUE, zorder=3)
ax.plot(sweep.threshold, sweep.precision, color=viz.ORANGE, zorder=3)
LX = 0.15  # a region where the two curves are far apart, so labels cannot collide
viz.label_end(ax, LX, float(sweep.loc[(sweep.threshold - LX).abs().idxmin(), "recall"]),
              "Recall", viz.BLUE, dx=8, dy=8)
viz.label_end(ax, LX, float(sweep.loc[(sweep.threshold - LX).abs().idxmin(), "precision"]),
              "Precision", viz.ORANGE, dx=8, dy=-8)
for strat, color, dy in [("default", viz.CRITICAL, 0), (CHOSEN, viz.GOOD, 0)]:
    t = ops[strat]["threshold"]
    ax.axvline(t, color=color, ls=(0, (4, 3)), lw=1.4, zorder=2)
    ax.annotate(f"{'default 0.5' if strat=='default' else 'adopted'}\np = {t:.3f}\n"
                f"recall {ops[strat]['test_recall']:.0%}",
                xy=(t, 1.02), xytext=(6 if strat == "default" else 6, 0),
                textcoords="offset points", fontsize=8.5, color=color,
                va="bottom", ha="left", fontweight="600")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.16)
ax.set_yticks([0, .25, .5, .75, 1.0]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Decision threshold (predicted probability)")
ax.set_ylabel("Precision / recall on held-out test set")
# Legend below the plot so it cannot overlap either curve or the threshold markers.
ax.legend(["Recall (cases found)", "Precision (flags that are real)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=2.4)
viz.title(ax, "The default 0.5 threshold misses 94% of cases",
          f"At p >= 0.5 the model finds {ops['default']['test_tp']} of "
          f"{ops['default']['test_tp'] + ops['default']['test_fn']:,} true cases. Moving to p >= {thr:.3f}\n"
          f"— chosen on validation data, not here — recovers {ops[CHOSEN]['test_recall']:.0%} of them.")
viz.footnote(fig, "Threshold selected on the validation split and frozen before touching the test set. "
                  f"Screening economics assumed: one missed case costs {C.FN_TO_FP_COST_RATIO} false alarms.")
viz.save(fig, "05_threshold.png")

# --------------------------------------------------------------------------- #
# FIGURE 6 - decision curve
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(8.6, 5.2))
fig.subplots_adjust(top=0.76)
ax.plot(dca.threshold, dca.net_benefit_model, color=viz.BLUE, zorder=4)
ax.plot(dca_ada.threshold, dca_ada.net_benefit_model, color=viz.AQUA, zorder=3)
ax.plot(dca.threshold, dca.net_benefit_all, color=viz.ORANGE, zorder=3)
ax.axhline(0, color=viz.INK_MUTED, lw=1.2, zorder=2)
ax.set_ylim(-0.03, float(dca.net_benefit_model.max()) * 1.35)
ax.set_xlim(0.01, 0.5)
# Anchor each direct label to the last point where that curve is still on-scale,
# so a series that dives below the axis is still named next to its own line.
ymin = ax.get_ylim()[0]
for series, xs, txt, col, dy in [
    (dca.net_benefit_model, dca.threshold, "Screening model", viz.BLUE, 10),
    (dca_ada.net_benefit_model, dca_ada.threshold, "ADA questionnaire", viz.AQUA, -12),
    (dca.net_benefit_all, dca.threshold, "Treat everyone", viz.ORANGE, 10),
]:
    on = np.where(series.to_numpy() > ymin + 0.004)[0]
    if not len(on):
        continue
    i = on[len(on) // 2] if txt == "Screening model" else on[-1]
    ha = "left" if txt == "Screening model" else "right"
    ax.annotate(txt, xy=(xs.iloc[i], series.iloc[i]),
                xytext=(8 if ha == "left" else -8, dy), textcoords="offset points",
                color=col, fontsize=9, fontweight="600", va="center", ha=ha)
ax.annotate("Treat nobody", xy=(0.42, 0), xytext=(0, 6), textcoords="offset points",
            fontsize=9, color=viz.INK_SECONDARY, fontweight="600")
ax.axvline(thr, color=viz.GOOD, ls=(0, (4, 3)), lw=1.4, zorder=2)
ax.annotate(f"adopted\np = {thr:.3f}", xy=(thr, ax.get_ylim()[1]), xytext=(6, -4),
            textcoords="offset points", fontsize=8.5, color=viz.GOOD, va="top", fontweight="600")
ax.set_xlabel("Threshold probability (false positives a clinician will accept per case found)")
ax.set_ylabel("Net benefit")
ax.legend(["Screening model", "ADA questionnaire", "Treat everyone", "Treat nobody"],
          loc="upper right")
viz.title(ax, "The model is worth acting on — but only in a narrow band",
          f"Net benefit exceeds both default policies between {rng[0]:.0%} and {rng[1]:.0%} threshold\n"
          "probability. Outside that band, screening everyone or nobody does just as well.")
viz.footnote(fig, "Decision curve analysis (Vickers & Elkin, Med Decis Making 2006;26:565-74). "
                  "Net benefit = TP/n - (FP/n) x pt/(1-pt).")
viz.save(fig, "06_decision_curve.png")

# --------------------------------------------------------------------------- #
# FIGURE 7 - subgroups
# --------------------------------------------------------------------------- #
gs = pd.concat([sub_frames["gender"].assign(dim="Sex"),
                sub_frames["age_band"].assign(dim="Age band")], ignore_index=True)
gs = gs[gs.n > 0].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(top=0.74, left=0.20)
ypos = np.arange(len(gs))[::-1]
overall = plain_ev["roc_auc"]
ax.axvline(overall, color=viz.INK_MUTED, ls=(0, (4, 3)), lw=1.2, zorder=2)
ax.annotate(f"overall\n{overall:.3f}", xy=(overall, ypos[-1]), xytext=(7, 0),
            textcoords="offset points", fontsize=8.5, color=viz.INK_SECONDARY,
            va="center", fontweight="600")
colors = [viz.BLUE if r.reliable else viz.INK_MUTED for r in gs.itertuples()]
ax.scatter(gs.roc_auc.fillna(0), ypos, s=90, color=colors, zorder=4)
for yp, r in zip(ypos, gs.itertuples()):
    if r.reliable:
        ax.annotate(f"{r.roc_auc:.3f}", xy=(r.roc_auc, yp), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9,
                    color=viz.INK_SECONDARY, fontweight="600")
    else:
        ax.annotate(f"n = {r.n} — too few to estimate", xy=(0.5, yp), xytext=(0, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=viz.CRITICAL, style="italic")
ax.set_yticks(ypos)
ax.set_yticklabels([f"{r.dim}: {r.group}  (n={r.n:,})" for r in gs.itertuples()], fontsize=9)
ax.set_xlim(0.45, 0.95); ax.set_xlabel("ROC AUC within subgroup")
ax.grid(axis="y", visible=False)
age_aucs = sub_frames["age_band"].dropna(subset=["roc_auc"]).roc_auc
viz.title(ax, "Inside every age band, the model is much weaker than its headline",
          f"Overall ROC AUC is {overall:.3f}, but within each age band it falls to "
          f"{age_aucs.min():.2f}\u2013{age_aucs.max():.2f}.\n"
          "Most of the apparent discrimination is the model separating young from old, not sick\n"
          "from healthy. Small groups are shown and marked, never dropped.")
viz.footnote(fig, f"Held-out test set, threshold p >= {thr:.3f}. "
                  "A group needs n >= 100 and both classes present to be scored.")
viz.save(fig, "07_subgroups.png")

json.dump({"operating_points": ops, "chosen": CHOSEN, "threshold": thr,
           "bootstrap_ci": cis,
           "calibration": {"plain_brier": plain_ev["brier"], "plain_ece": plain_ev["ece"],
                           "smote_brier": smote_ev["brier"], "smote_ece": smote_ev["ece"]},
           "dca_useful_range": rng},
          open(C.TABLES_DIR / "clinical_evaluation.json", "w"), indent=2, default=float)
pd.DataFrame(ops).T.to_csv(C.TABLES_DIR / "operating_points.csv")
print()
