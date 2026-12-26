#!/usr/bin/env python3
"""Figure 12, from the tables written by scripts/cox_diagnostics.R."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz   # noqa: E402
from sugar.nhanes import GROUPS      # noqa: E402

viz.use_house_style()
lml = pd.read_csv(C.TABLES_DIR / "cox_loglog.csv")
mart = pd.read_csv(C.TABLES_DIR / "cox_martingale.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
fig.subplots_adjust(top=0.74, wspace=0.25)
for g, color in zip(GROUPS, viz.SERIES):
    d = lml[lml["group"] == g]
    a.plot(d["years"], d["lml"], color=color, label=g)
a.set_xscale("log")
a.set_xticks([0.5, 1, 2, 5, 10, 15], ["0.5", "1", "2", "5", "10", "15"])
a.minorticks_off()
a.set_xlabel("Years since examination (log scale)")
a.set_ylabel("log(-log(survival))")
a.set_title("Proportional hazards: parallel is good", fontsize=11, pad=8)
a.legend(loc="lower right")
for (name, d), color in zip(mart.groupby("model", sort=False), [viz.INK_MUTED, viz.ORANGE, viz.BLUE]):
    b.plot(d["age"], d["residual"], "-o", ms=4, color=color, label=name)
b.axhline(0, color=viz.AXIS, lw=1, zorder=1)
b.set_xlabel("Age at examination")
b.set_ylabel("Mean martingale residual")
b.set_title("Shape of age: flat at zero is good", fontsize=11, pad=8)
b.legend(loc="upper left")
viz.fig_title(fig, "The diabetes groups are close to proportional; age needs a curve",
              "Left: gaps between groups stay roughly constant after the first year. "
              "Right: a spline fits well up to 75; ages 80+ are recorded as 80, so the end stays off.", x=0.125, y=0.95)
viz.footnote(fig, "NHANES 1999-2018, survey-weighted. Formal tests are in reports/tables/cox_ph_tests.csv.")
viz.save(fig, "12_cox_diagnostics.png")
