#!/usr/bin/env python3
"""Survival by diabetes status in NHANES 1999-2018, followed to 31 Dec 2019.

Writes reports/tables/survival_*.csv and figures 09-11. Needs the four NHANES
modules in data/nhanes (or $NHANES_DIR); see `make nhanes`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz                                   # noqa: E402
from sugar.nhanes import GROUPS, NHANES_DIR, build_cohort, load_raw_nhanes  # noqa: E402
from sugar.survival import (                                        # noqa: E402
    cumulative_incidence, curve_with_ci, kaplan_meier, logrank_test, replicate_weights,
)

HORIZON = 15
TIMES = np.arange(0, HORIZON + 1 / 12, 1 / 12)
N_BOOT = 200
COLORS = dict(zip(GROUPS, [viz.BLUE, viz.ORANGE, viz.AQUA]))
AGE_BANDS = [("Age 20-44", 20, 45), ("Age 45-64", 45, 65), ("Age 65 and over", 65, 200)]
SOURCE = "NHANES 1999-2018 linked to death records to 31 Dec 2019. Survey-weighted; bands are 95% intervals from resampled clusters."


def km(df, w):
    return kaplan_meier(df["years"], df["death"], w)


def pct(ax, lo, hi, step):
    ticks = np.arange(lo, hi + 1e-9, step)
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_ylim(lo, hi)


def draw(ax, curve, color):
    ax.fill_between(curve.time, curve.lo, curve.hi, step="post", color=color, alpha=0.18, lw=0)
    ax.step(curve.time, curve.estimate, where="post", color=color)


def main() -> None:
    viz.use_house_style()
    cohort, flow = build_cohort(load_raw_nhanes())
    cohort.to_csv(NHANES_DIR / "cohort.csv", index=False)
    flow.to_csv(C.TABLES_DIR / "survival_cohort_flow.csv", index=False)
    print(flow.to_string(index=False))
    reps = replicate_weights(cohort, N_BOOT)
    member = {g: (cohort["group"] == g).to_numpy() for g in GROUPS}

    def estimate(mask, fn, start):
        return curve_with_ci(cohort[mask], reps[mask], TIMES, fn, start)

    # ---- Table 1 ------------------------------------------------------------
    rows = []
    for g in GROUPS:
        d = cohort[member[g]]
        w = d["weight"]
        rows.append({"group": g, "n": len(d), "deaths": int(d["death"].sum()),
                     "weighted_share": w.sum() / cohort["weight"].sum(),
                     "mean_age": np.average(d["age"], weights=w),
                     "male": np.average(d["male"], weights=w),
                     "median_followup_years": d["years"].median()})
    pd.DataFrame(rows).round(4).to_csv(C.TABLES_DIR / "survival_groups.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---- Figure 09: Kaplan-Meier with numbers at risk -------------------------
    curves = {g: estimate(member[g], km, 1.0) for g in GROUPS}
    fig, (ax, risk) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [5, 1], "hspace": 0.12})
    for g in GROUPS:
        draw(ax, curves[g], COLORS[g])
        viz.label_end(ax, HORIZON, curves[g].estimate.iloc[-1], g, COLORS[g])
    ax.set_xlim(0, HORIZON)
    pct(ax, 0.4, 1.0, 0.1)
    ax.set_ylabel("Still alive (axis starts at 40%)")
    test = logrank_test(cohort, reps)
    print("log-rank", test)
    p_text = "p < 0.001" if test["p"] < 0.001 else f"p = {test['p']:.3f}"
    s10 = {g: curves[g].estimate.iloc[120] for g in GROUPS}
    viz.title(ax, "Ten years on, survival is lowest with diagnosed diabetes",
              f"Alive at 10 years: {s10['No diabetes']:.0%} without diabetes, "
              f"{s10['Undiagnosed']:.0%} undiagnosed, {s10['Diagnosed']:.0%} diagnosed.\n"
              f"Weighted log-rank {p_text}. Not adjusted for age, and people with diabetes are older.")
    for i, g in enumerate(GROUPS):
        for t in range(0, HORIZON + 1, 3):
            risk.text(t, -i, f"{(cohort.loc[member[g], 'years'] >= t).sum():,}", fontsize=9,
                      ha="center", va="center", color=COLORS[g])
        risk.text(-0.9, -i, g, fontsize=9, ha="right", va="center", color=COLORS[g])
    risk.text(-0.9, 1, "People at risk", fontsize=9, ha="right", va="center", color=viz.INK_SECONDARY)
    risk.set_ylim(-2.6, 1.4); risk.set_yticks([]); risk.grid(False)
    risk.spines[["left", "bottom"]].set_visible(False)
    risk.set_xticks(range(0, HORIZON + 1, 3)); risk.set_xlabel("Years since examination")
    viz.footnote(fig, SOURCE)
    viz.save(fig, "09_kaplan_meier.png")

    # ---- Figure 10: the same comparison inside age bands ----------------------
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    fig.subplots_adjust(top=0.74, wspace=0.08)
    table = [{"age": "All ages", "group": g, "years": y, **curves[g].iloc[y * 12][["estimate", "lo", "hi"]]}
             for g in GROUPS for y in (5, 10, 15)]
    for ax, (label, lo, hi) in zip(axes, AGE_BANDS):
        band = cohort["age"].between(lo, hi - 1).to_numpy()
        for g in GROUPS:
            c = estimate(band & member[g], km, 1.0)
            draw(ax, c, COLORS[g])
            table += [{"age": label, "group": g, "years": y, **c.iloc[y * 12][["estimate", "lo", "hi"]]}
                      for y in (5, 10, 15)]
        ax.set_title(label, fontsize=11, pad=8)
        ax.set_xlim(0, HORIZON); ax.set_xticks(range(0, HORIZON + 1, 5))
        ax.set_xlabel("Years since examination")
    pct(axes[0], 0.0, 1.0, 0.25)
    axes[0].set_ylabel("Still alive")
    handles = [plt.Line2D([], [], color=COLORS[g], label=g) for g in GROUPS]
    axes[0].legend(handles=handles, loc="lower left")
    viz.fig_title(fig, "Age explains much of the gap, but not all of it",
                  "Kaplan-Meier curves within age bands. Comparing people of similar age is fairer than the overall curves.",
                  x=0.125, y=0.95)
    viz.footnote(fig, SOURCE)
    viz.save(fig, "10_kaplan_meier_by_age.png")
    pd.DataFrame(table).round(4).to_csv(C.TABLES_DIR / "survival_km.csv", index=False)

    # ---- Figure 11: competing causes -------------------------------------------
    known = cohort["cause"].notna().to_numpy()
    print(f"deaths with no recorded cause, left out of the cause analysis: {(~known).sum()}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    fig.subplots_adjust(top=0.76, wspace=0.08)
    table = []
    for ax, cause, label in zip(axes, (1, 2), ("Heart disease", "Any other cause")):
        for g in GROUPS:
            c = estimate(known & member[g],
                         lambda d, w: cumulative_incidence(d["years"], d["cause"], w)[cause], 0.0)
            draw(ax, c, COLORS[g])
            table += [{"cause": label, "group": g, "years": y, **c.iloc[y * 12][["estimate", "lo", "hi"]]}
                      for y in (5, 10, 15)]
        ax.set_title(label, fontsize=11, pad=8)
        ax.set_xlim(0, HORIZON); ax.set_xticks(range(0, HORIZON + 1, 5))
        ax.set_xlabel("Years since examination")
    pct(axes[0], 0, 0.4, 0.1)
    axes[0].set_ylabel("Died of this cause")
    axes[0].legend(handles=handles, loc="upper left")
    viz.fig_title(fig, "Most deaths in every group are from causes other than heart disease",
                  "Cumulative incidence with the two causes competing. Not adjusted for age.",
                  x=0.125, y=0.95)
    viz.footnote(fig, SOURCE)
    viz.save(fig, "11_competing_causes.png")
    pd.DataFrame(table).round(4).to_csv(C.TABLES_DIR / "survival_cumulative_incidence.csv", index=False)

    # ---- Cox models ------------------------------------------------------------
    x = pd.DataFrame({
        "years": cohort["years"], "death": cohort["death"],
        "weight": cohort["weight"] / cohort["weight"].mean(),
        "cluster": cohort["stratum"] * 10 + cohort["psu"],
        "undiagnosed": member["Undiagnosed"].astype(int),
        "diagnosed": member["Diagnosed"].astype(int),
        "age10": (cohort["age"] - 50) / 10,
        "age10_sq": ((cohort["age"] - 50) / 10) ** 2,
        "male": cohort["male"],
    })
    eth = pd.get_dummies(cohort["ethnicity"], dtype=int).drop(columns="Non-Hispanic White")
    base = ["years", "death", "weight", "cluster", "undiagnosed", "diagnosed"]
    full = pd.concat([x, eth], axis=1)

    def fit(d, name):
        m = CoxPHFitter().fit(d, "years", "death", weights_col="weight",
                              cluster_col="cluster", robust=True)
        s = m.summary.loc[["undiagnosed", "diagnosed"],
                          ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]]
        s.columns = ["hazard_ratio", "lo", "hi"]
        return s.rename_axis("group").reset_index().assign(model=name, n=len(d), deaths=int(d["death"].sum()))

    early = full.assign(death=full["death"] * (full["years"] <= 5), years=full["years"].clip(upper=5))
    late = full[full["years"] > 5].assign(years=lambda d: d["years"] - 5)
    cox = pd.concat([fit(x[base], "Unadjusted"),
                     fit(full, "Adjusted for age, sex, ethnicity"),
                     fit(early, "Adjusted, years 0-5"),
                     fit(late, "Adjusted, after year 5")])
    cox = cox[["model", "group", "hazard_ratio", "lo", "hi", "n", "deaths"]].round(4)
    cox.to_csv(C.TABLES_DIR / "survival_cox.csv", index=False)
    print(cox.to_string(index=False))


if __name__ == "__main__":
    main()
