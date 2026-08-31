#!/usr/bin/env python3
"""Stage 1 - dataset forensics.

Establishes the central claim: most of this benchmark's labels are a function of
two columns. Writes reports/tables/audit_*.csv|json and two figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C            # noqa: E402
from sugar import viz                     # noqa: E402
from sugar.audit import joint_determinism, leakage_audit  # noqa: E402
from sugar.data import assign_cohort, clean, load_raw, rule_only_prediction  # noqa: E402

viz.use_house_style()
print("\n" + "=" * 78 + "\nSTAGE 1 - DATASET FORENSICS\n" + "=" * 78)

raw = load_raw()
print(f"\nRaw dataset: {len(raw):,} rows x {raw.shape[1]} columns")

# --------------------------------------------------------------------------- #
# 1. Per-feature leakage audit
# --------------------------------------------------------------------------- #
report = leakage_audit(raw, C.TARGET)
report.to_csv(C.TABLES_DIR / "audit_feature_leakage.csv", index=False)
print("\n--- Per-feature leakage audit ---")
print(report[["feature", "n_unique", "correlation", "frac_rows_determined",
              "frac_positives_determined", "severity"]].to_string(index=False))

# --------------------------------------------------------------------------- #
# 2. Joint determinism of the two diagnostic columns
# --------------------------------------------------------------------------- #
joint = joint_determinism(raw, C.TARGET, C.DIAGNOSTIC_FEATURES)
print("\n--- Joint determinism (HbA1c + glucose) ---")
for k, v in joint.items():
    print(f"  {k:30s} {v}")
assert joint["purity_positive"] == 1.0 and joint["purity_negative"] == 0.0, \
    "partition is not deterministic - the central claim would need restating"

# --------------------------------------------------------------------------- #
# 3. The no-ML baseline
# --------------------------------------------------------------------------- #
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402

rule = rule_only_prediction(raw)
rule_metrics = {
    "accuracy": accuracy_score(raw[C.TARGET], rule),
    "precision": precision_score(raw[C.TARGET], rule),
    "recall": recall_score(raw[C.TARGET], rule),
    "f1": f1_score(raw[C.TARGET], rule),
}
print("\n--- Four-line rule, zero machine learning ---")
for k, v in rule_metrics.items():
    print(f"  {k:12s} {v:.4f}")

# --------------------------------------------------------------------------- #
# 3b. Naive baselines — the floor any model must clear
# --------------------------------------------------------------------------- #
from sugar.evaluate import naive_baselines  # noqa: E402

base = naive_baselines(raw, C.TARGET, single_feature="HbA1c_level")
base.to_csv(C.TABLES_DIR / "naive_baselines.csv", index=False)
print("\n--- Naive baselines (no machine learning) ---")
print(base.round(4).to_string(index=False))
maj_acc = float(base.iloc[0]["accuracy"])
print(f"\n  Any model reporting accuracy below {maj_acc:.1%} is worse than predicting")
print("  'no diabetes' for every patient. Accuracy is therefore never headlined here.")

# --------------------------------------------------------------------------- #
# 4. Value-level outcome tables (the evidence)
# --------------------------------------------------------------------------- #
tables = {}
for feat in C.DIAGNOSTIC_FEATURES:
    t = raw.groupby(feat)[C.TARGET].agg(n="count", p_diabetes="mean").reset_index()
    t["zone"] = np.where(t.p_diabetes == 1.0, "always diabetic",
                np.where(t.p_diabetes == 0.0, "never diabetic", "mixed"))
    tables[feat] = t
    t.to_csv(C.TABLES_DIR / f"audit_outcome_by_{feat}.csv", index=False)
    print(f"\n--- P(diabetes) by {feat} ({t[feat].nunique()} distinct values) ---")
    print(t.to_string(index=False))

# --------------------------------------------------------------------------- #
# 5. Data-quality fingerprints
# --------------------------------------------------------------------------- #
_, rep = clean(raw)
quality = {
    "n_raw": len(raw),
    "n_exact_duplicates": rep.n_exact_duplicates,
    "n_contradictory_duplicates": rep.n_contradictory_duplicates,
    "n_under_18": int((raw.age < 18).sum()),
    "n_under_1": int((raw.age < 1).sum()),
    "min_age": float(raw.age.min()),
    "bmi_sentinel_value": C.IMPUTED_BMI_SENTINEL,
    "n_bmi_sentinel": int((raw.bmi == C.IMPUTED_BMI_SENTINEL).sum()),
    "frac_bmi_sentinel": float((raw.bmi == C.IMPUTED_BMI_SENTINEL).mean()),
    "n_gender_other": int((raw.gender == "Other").sum()),
    "hba1c_distinct": int(raw.HbA1c_level.nunique()),
    "glucose_distinct": int(raw.blood_glucose_level.nunique()),
    "glucose_158_p_diabetes": float(raw.loc[raw.blood_glucose_level == 158, C.TARGET].mean()),
    "glucose_155_p_diabetes": float(raw.loc[raw.blood_glucose_level == 155, C.TARGET].mean()),
    "glucose_159_p_diabetes": float(raw.loc[raw.blood_glucose_level == 159, C.TARGET].mean()),
}
print("\n--- Data-quality fingerprints ---")
for k, v in quality.items():
    print(f"  {k:28s} {v}")

# --------------------------------------------------------------------------- #
# 6. Does the generator follow real clinical criteria?
# --------------------------------------------------------------------------- #
ada_rule = ((raw.HbA1c_level >= C.ADA_HBA1C_DIAGNOSTIC) |
            (raw.blood_glucose_level >= C.ADA_FASTING_GLUCOSE_DIAGNOSTIC)).astype(int)
ada_agreement = {
    "ada_rule_precision": float(precision_score(raw[C.TARGET], ada_rule)),
    "ada_rule_recall": float(recall_score(raw[C.TARGET], ada_rule)),
    "ada_rule_accuracy": float(accuracy_score(raw[C.TARGET], ada_rule)),
    "generator_hba1c_cut": C.DETERMINISTIC_POSITIVE["HbA1c_level"],
    "ada_hba1c_cut": C.ADA_HBA1C_DIAGNOSTIC,
}
print("\n--- Real ADA diagnostic criteria applied to this data ---")
for k, v in ada_agreement.items():
    print(f"  {k:24s} {v}")
print("  => the generator's cut-points are NOT the clinical ones; the labels are synthetic.")

summary = {"joint_determinism": joint, "rule_only_metrics": rule_metrics,
           "naive_baselines": base.to_dict(orient="records"),
           "data_quality": quality, "ada_criteria_check": ada_agreement,
           "cleaning": rep.to_dict()}
(C.TABLES_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2))

# --------------------------------------------------------------------------- #
# FIGURE 1 - the step function
# --------------------------------------------------------------------------- #
zone_color = {"never diabetic": viz.BLUE, "mixed": viz.INK_MUTED, "always diabetic": viz.ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
fig.subplots_adjust(top=0.80, wspace=0.22)

for ax, feat, nice in zip(axes, C.DIAGNOSTIC_FEATURES, ["HbA1c (%)", "Blood glucose (mg/dL)"]):
    t = tables[feat]
    ax.bar(range(len(t)), t.p_diabetes, color=[zone_color[z] for z in t.zone],
           width=0.74, zorder=3)
    # Zero-height bars would render invisibly, so mark them with a baseline stub;
    # the 0% annotation directly above keeps the reading unambiguous.
    for i, (p, z) in enumerate(zip(t.p_diabetes, t.zone)):
        if p == 0.0:
            ax.bar([i], [0.008], color=zone_color[z], width=0.74, zorder=3)
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels([f"{v:g}" for v in t[feat]], rotation=90)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(nice)
    ax.grid(axis="x", visible=False)

    # Label each contiguous run once, centred, rather than every bar.
    zones = list(t.zone)
    i = 0
    while i < len(zones):
        j = i
        while j + 1 < len(zones) and zones[j + 1] == zones[i]:
            j += 1
        if zones[i] != "mixed":
            mid = (i + j) / 2
            yv = t.p_diabetes.iloc[i]
            ax.annotate(f"{yv:.0%}", xy=(mid, yv), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=9.5,
                        fontweight="700", color=zone_color[zones[i]])
        i = j + 1

axes[0].set_ylabel("Share of patients with diabetes")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in zone_color.values()]
axes[1].legend(handles, list(zone_color), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.16), columnspacing=1.2, handlelength=1.1)
viz.fig_title(fig,
    "The label is a step function of two lab values",
    "Every distinct value is either 0% or 100% diabetic, or sits at the ~8% base rate. There is no\n"
    "transition band between them \u2014 the signature of a generated label, not a measured outcome.",
    x=0.045, y=1.0)
viz.footnote(fig, f"n = {len(raw):,} rows, Kaggle diabetes-prediction dataset. "
                  "Glucose = 158 reads 0% while its neighbours 155 and 159 read ~8% \u2014 a generator artifact.")
viz.save(fig, "01_leakage_step_function.png")

# --------------------------------------------------------------------------- #
# FIGURE 2 - how much of the dataset is settled without a model
# --------------------------------------------------------------------------- #
coh = assign_cohort(raw).value_counts()
order = ["deterministic_negative", "deterministic_positive", "ambiguous"]
nice = {"deterministic_negative": "Settled: always negative",
        "deterministic_positive": "Settled: always positive",
        "ambiguous": "Genuinely uncertain"}
colors = {"deterministic_negative": viz.BLUE, "deterministic_positive": viz.ORANGE,
          "ambiguous": viz.AQUA}

fig, ax = plt.subplots(figsize=(11, 2.6))
fig.subplots_adjust(top=0.60, bottom=0.34)
left = 0
for k in order:
    v = coh[k]
    ax.barh([0], [v], left=left, color=colors[k], height=0.42, zorder=3)
    # Label beneath the bar so a narrow segment cannot clip its own text; a colour
    # swatch carries identity while the text stays in ink tokens.
    mid = left + v / 2
    ax.plot([mid - len(raw) * 0.012, mid + len(raw) * 0.012], [-0.34, -0.34],
            color=colors[k], lw=3, solid_capstyle="butt", clip_on=False, zorder=4)
    ax.annotate(f"{nice[k]}\n{v:,}  ({v / len(raw):.1%})", xy=(mid, -0.44),
                ha="center", va="top", fontsize=9.5, color=viz.INK_SECONDARY,
                linespacing=1.5, annotation_clip=False)
    left += v
ax.set_xlim(0, len(raw)); ax.set_ylim(-0.9, 0.35)
ax.set_yticks([]); ax.set_xticks([])
ax.grid(visible=False)
for sp in ax.spines.values():
    sp.set_visible(False)
viz.fig_title(fig,
    f"{joint['frac_determined']:.0%} of this benchmark needs no model at all",
    f"A four-line rule over HbA1c and glucose fixes {joint['n_determined']:,} of {len(raw):,} labels exactly, capturing\n"
    f"{joint['frac_positives_determined']:.0%} of all positive cases. Only the remaining {joint['n_ambiguous']:,} rows "
    f"({joint['ambiguous_prevalence']:.1%} diabetic) pose a prediction problem.",
    x=0.045, y=0.99)
viz.footnote(fig, "Rule: HbA1c >= 6.8 or glucose >= 220 -> diabetic; HbA1c <= 5.0 or glucose <= 100 or glucose = 158 -> not diabetic. "
                  "Purity within the settled zones is exactly 100% / 0%.")
viz.save(fig, "02_determinism_share.png")

print(f"\n[done] tables -> {C.TABLES_DIR.relative_to(C.ROOT)}/audit_*\n")
