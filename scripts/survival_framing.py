#!/usr/bin/env python3
"""Two framing mistakes, measured on NHANES: how censoring and time zero go wrong.

1. Treating 10-year death as yes/no classification, which has no good answer for
   people followed for less than 10 years.
2. Starting the clock at diabetes diagnosis although people were only sampled
   later, which counts the years in between as years nobody could have died.

Needs cohort.csv from scripts/survival_analysis.py. Writes figure 13 and
reports/tables/survival_framing.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz                                   # noqa: E402
from sugar.nhanes import GROUPS, NHANES_DIR                          # noqa: E402
from sugar.survival import at_times, curve_with_ci, kaplan_meier, replicate_weights  # noqa: E402

T = 10
YEARS = np.arange(0, 25 + 1e-9, 0.25)


def ten_year_risk(d: pd.DataFrame) -> dict:
    """Risk of death within 10 years under three treatments of short follow-up."""
    w, died = d["weight"], (d["death"] == 1) & (d["years"] <= T)
    known = died | (d["years"] >= T)
    return {"Kaplan-Meier": 1 - at_times(kaplan_meier(d["years"], d["death"], w), [T], 1.0)[0],
            "Drop people with short follow-up": np.average(died[known], weights=w[known]),
            "Count them as alive": np.average(died, weights=w)}


def main() -> None:
    viz.use_house_style()
    cohort = pd.read_csv(NHANES_DIR / "cohort.csv")
    rows = [{"demo": "10-year risk of death", "group": g, "method": m, "estimate": v}
            for g in GROUPS for m, v in ten_year_risk(cohort[cohort["group"] == g]).items()]

    # Adult-onset cases only; the clock starts at diagnosis, observation at the exam.
    d = cohort[(cohort["group"] == "Diagnosed") & (cohort["age_diagnosed"] >= 20)].copy()
    d["entry"] = d["age"] - d["age_diagnosed"]
    d["since_diagnosis"] = d["entry"] + d["years"]
    reps = replicate_weights(cohort)[d.index]
    curves = {
        "Immortal time counted": curve_with_ci(
            d, reps, YEARS, lambda x, w: kaplan_meier(x["since_diagnosis"], x["death"], w), 1.0),
        "Delayed entry": curve_with_ci(
            d, reps, YEARS, lambda x, w: kaplan_meier(x["since_diagnosis"], x["death"], w, x["entry"]), 1.0),
    }
    for m, c in curves.items():
        rows += [{"demo": "Survival after diagnosis", "group": "Diagnosed", "method": f"{m}, {y} years",
                  **c.set_index("time").loc[y, ["estimate", "lo", "hi"]]} for y in (10, 20)]
    out = pd.DataFrame(rows)
    out.round(4).to_csv(C.TABLES_DIR / "survival_framing.csv", index=False)
    print(f"{len(d):,} people diagnosed at 20 or older; median years from diagnosis to exam "
          f"{d['entry'].median():.0f}")
    print(out.round(3).to_string(index=False))

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(top=0.72, wspace=0.25)
    risk = out[out["demo"] == "10-year risk of death"].pivot(index="group", columns="method", values="estimate")
    methods = ["Kaplan-Meier", "Drop people with short follow-up", "Count them as alive"]
    for i, (m, color) in enumerate(zip(methods, [viz.BLUE, viz.ORANGE, viz.INK_MUTED])):
        x = np.arange(3) + (i - 1) * 0.27
        a.bar(x, risk.loc[GROUPS, m], 0.25, color=color, label=m)
        for xi, v in zip(x, risk.loc[GROUPS, m]):
            a.text(xi, v + 0.006, f"{v:.0%}", ha="center", fontsize=9, color=viz.INK_SECONDARY)
    a.set_xticks(range(3), GROUPS)
    a.set_yticks([0, .2, .4, .6], ["0%", "20%", "40%", "60%"]); a.set_ylim(0, 0.68)
    a.set_ylabel("Died within 10 years")
    a.set_title("Yes/no classification mishandles censoring", fontsize=11, pad=8)
    a.legend(loc="upper left")
    for (m, c), color in zip(curves.items(), [viz.ORANGE, viz.BLUE]):
        b.fill_between(c.time, c.lo, c.hi, step="post", color=color, alpha=0.18, lw=0)
        b.step(c.time, c.estimate, where="post", color=color, label=m)
    b.set_xlim(0, 25); b.set_ylim(0, 1)
    b.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    b.set_xlabel("Years since diabetes diagnosis"); b.set_ylabel("Still alive")
    b.set_title("Starting the clock before people were observed", fontsize=11, pad=8)
    b.legend(loc="lower left")
    ten = out[out["method"].str.endswith(", 10 years")]["estimate"].tolist()
    viz.fig_title(fig, "Two framing mistakes, and how far off they are",
                  "Left: dropping short follow-up inflates risk; counting it as survival hides deaths still to come.\n"
                  f"Right: counting pre-exam years as survival gives {ten[0]:.0%} alive at 10 years, against {ten[1]:.0%} done properly.",
                  x=0.125, y=0.97)
    viz.footnote(fig, "NHANES 1999-2018, survey-weighted. Right: diagnosed at age 20 or older, age at diagnosis as recalled.")
    viz.save(fig, "13_framing_mistakes.png")


if __name__ == "__main__":
    main()
