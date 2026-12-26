#!/usr/bin/env python3
"""Stage 4 - what each model actually keys on.

SHAP is used here for a specific purpose: to show side by side that the leaky
model spends nearly all of its attributed importance on the two diagnostic
columns, while the screening model distributes it across genuine risk factors.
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

from sugar import config as C   # noqa: E402
from sugar import viz            # noqa: E402
from sugar.data import load_analysis  # noqa: E402
from sugar.features import get_xy     # noqa: E402

import shap  # noqa: E402

viz.use_house_style()
print("\n" + "=" * 78 + "\nSTAGE 4 - FEATURE ATTRIBUTION\n" + "=" * 78)

df, _ = load_analysis()
SAMPLE = 4000
rng = np.random.default_rng(C.SEED)


def mean_abs_shap(model_path: Path, feature_set: str) -> pd.Series:
    """Mean |SHAP| per original column, summing one-hot columns back together."""
    pipe = joblib.load(model_path)
    X, _ = get_xy(df, feature_set)
    Xs = X.iloc[rng.choice(len(X), min(SAMPLE, len(X)), replace=False)]
    Xt = pipe.named_steps["pre"].transform(Xs)
    vals = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xt)
    if isinstance(vals, list):
        vals = vals[1]
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    per_col = pd.Series(np.abs(vals).mean(axis=0), index=list(Xt.columns))
    # Fold "cat__gender_Male" etc. back onto "gender" so the two models compare.
    out = {}
    for name, v in per_col.items():
        base = name.split("__", 1)[1] if "__" in name else name
        for orig in C.ALL_FEATURES:
            if base == orig or base.startswith(orig + "_"):
                out[orig] = out.get(orig, 0.0) + v
                break
    return pd.Series(out).sort_values(ascending=False)


leaky = mean_abs_shap(C.MODELS_DIR / "leaky_model.pkl", "all")
scr = mean_abs_shap(C.MODELS_DIR / "screening_model.pkl", "screening")

diag_share = leaky[C.DIAGNOSTIC_FEATURES].sum() / leaky.sum()
print(f"\n  Leaky model: {diag_share:.1%} of total attribution goes to the two "
      "diagnostic columns.")
print("\n  --- mean |SHAP| ---")
comp = pd.DataFrame({"leaky_model": leaky, "screening_model": scr}).fillna(0)
comp["leaky_share"] = comp.leaky_model / comp.leaky_model.sum()
comp["screening_share"] = comp.screening_model / comp.screening_model.sum()
print(comp.round(4).to_string())
comp.to_csv(C.TABLES_DIR / "shap_importance.csv")

# --------------------------------------------------------------------------- #
# FIGURE 8 - attribution, side by side, as shares so the panels are comparable
# --------------------------------------------------------------------------- #
order = comp.sort_values("leaky_share", ascending=True).index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
fig.subplots_adjust(top=0.74, wspace=0.08)
ypos = np.arange(len(order))

for ax, col, color, name in [(axes[0], "leaky_share", viz.ORANGE, "Leaky model (all features)"),
                             (axes[1], "screening_share", viz.BLUE, "Screening model (no lab criteria)")]:
    vals = comp.loc[order, col].to_numpy()
    is_diag = [o in C.DIAGNOSTIC_FEATURES for o in order]
    bars = ax.barh(ypos, vals, height=0.62, zorder=3,
                   color=[viz.CRITICAL if d and col == "leaky_share" else color for d in is_diag])
    for b, v, o in zip(bars, vals, order):
        if v > 0.001:
            ax.annotate(f"{v:.0%}", xy=(v, b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9, color=viz.INK_SECONDARY, fontweight="600")
        elif col == "screening_share" and o in C.DIAGNOSTIC_FEATURES:
            # A zero-length bar would read as "missing"; say why it is absent.
            ax.annotate("excluded from this model", xy=(0, b.get_y() + b.get_height() / 2),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=viz.INK_MUTED, style="italic")
    ax.set_xlim(0, 0.62)
    ax.set_xticks([0, .2, .4, .6]); ax.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax.set_xlabel(name)
    ax.grid(axis="y", visible=False)

axes[0].set_yticks(ypos)
axes[0].set_yticklabels(order, fontsize=9.5)
viz.fig_title(fig,
    f"The leaky model spends {diag_share:.0%} of its attention on the two columns that define the label",
    "Share of total mean |SHAP| per feature. Red marks the diagnostic criteria. Strip them out and the\n"
    "model redistributes onto age, BMI and comorbidity — the factors a screening tool is supposed to use.",
    x=0.045, y=1.0)
viz.footnote(fig, f"TreeSHAP on {SAMPLE:,} patients sampled from the analysis cohort, including training rows. One-hot columns are summed back to their "
                  "source variable so the two panels are directly comparable.")
viz.save(fig, "08_shap_attribution.png")

(C.TABLES_DIR / "shap_summary.json").write_text(json.dumps(
    {"diagnostic_attribution_share_leaky": float(diag_share),
     "top_screening_feature": str(scr.index[0]),
     "top_screening_share": float(scr.iloc[0] / scr.sum())}, indent=2))
print()
