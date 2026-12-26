#!/usr/bin/env python3
"""Describe the population: diabetes prevalence, Table 1, and what is missing.

First reproduces a published CDC estimate to show the weights are used correctly.
Needs `make nhanes`. Writes figure 14 and reports/tables/population_*.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz                                   # noqa: E402
from sugar.nhanes import COTININE_SMOKER, GROUPS, NHANES_DIR, load_raw_nhanes  # noqa: E402
from sugar.survival import replicate_weights                         # noqa: E402

AGE = [("20-39", 20, 40), ("40-59", 40, 60), ("60 and over", 60, 200)]
# NCHS standard: share of each age group in the projected 2000 US population.
STANDARD = np.array([0.3966, 0.3718, 0.2316])
CYCLES = [f"{y}-{y + 1}" for y in range(1999, 2018, 2)]
# Data Brief 319, adults 20+, 2013-2016. https://www.cdc.gov/nchs/products/databriefs/db319.htm
CDC = {("Crude", "Diagnosed"): 10.5, ("Crude", "Undiagnosed"): 4.5, ("Crude", "Total"): 15.0,
       ("Age-adjusted", "Diagnosed"): 9.7, ("Age-adjusted", "Undiagnosed"): 4.3,
       ("Age-adjusted", "Total"): 14.0}


def mean(x, w):
    """Weighted mean for the point weights (1-D) or every replicate (2-D)."""
    return (x[:, None] * w).sum(0) / w.sum(0)


def adjusted(x, w, age):
    """Prevalence with each age group given its standard share."""
    return sum(s * mean(x[k], w[k]) for s, k in
               zip(STANDARD, [(age >= lo) & (age < hi) for _, lo, hi in AGE]))


def summary(values):
    """Column 0 is the estimate, the rest are bootstrap replicates."""
    lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"estimate": values[0], "lo": lo, "hi": hi}


def with_replicates(d, weight):
    """Weight plus replicates, resampled over the full design, then restricted."""
    design = d.assign(weight=d[weight].fillna(0))
    return np.column_stack([design["weight"], replicate_weights(design)])


def main() -> None:
    viz.use_house_style()
    raw = load_raw_nhanes()
    raw = raw[raw["SDDSRVYR"] > 0].rename(columns={"SDMVSTRA": "stratum", "SDMVPSU": "psu"})
    fasting = (pd.read_csv(NHANES_DIR / "weights_clean.csv", usecols=["SEQN_new", "WTSAF2YR"])
               .merge(pd.read_csv(NHANES_DIR / "response_clean.csv", usecols=["SEQN_new", "LBXGLU"]), how="outer"))
    raw = raw.merge(fasting, on="SEQN_new", how="left")
    adult = (raw["RIDAGEYR"] >= 20) & (raw["RIDEXPRG"] != 1)
    age = raw["RIDAGEYR"].to_numpy()

    # ---- 1. Reproduce the CDC figure -------------------------------------------
    d = raw[raw["SDDSRVYR"].isin([8, 9])]
    w = with_replicates(d, "WTSAF2YR")
    keep = (adult[d.index] & (d["WTSAF2YR"] > 0)).to_numpy()
    diagnosed = (d["DIQ010"] == 1).to_numpy()
    high = ((d["LBXGH"] >= 6.5) | (d["LBXGLU"] >= 126)).to_numpy()
    status = {"Diagnosed": diagnosed, "Undiagnosed": ~diagnosed & high, "Total": diagnosed | high}
    rows = []
    for name, x in status.items():
        x = x[keep].astype(float)
        for kind, v in (("Crude", mean(x, w[keep])),
                        ("Age-adjusted", adjusted(x, w[keep], age[raw.index.isin(d.index)][keep]))):
            rows.append({"measure": kind, "status": name, "n": int(keep.sum()),
                         **{k: 100 * z for k, z in summary(v).items()}, "cdc": CDC[kind, name]})
    check = pd.DataFrame(rows).sort_values(["measure", "status"]).round(2)
    check.to_csv(C.TABLES_DIR / "population_cdc_check.csv", index=False)
    print(check.to_string(index=False))

    # ---- 2. Trend, with the HbA1c-only definition used in the survival cohort ----
    w = with_replicates(raw, "WTMEC2YR")
    base = (adult & (raw["WTMEC2YR"] > 0) & raw["LBXGH"].notna() & raw["DIQ010"].isin([1, 2, 3])).to_numpy()
    diagnosed = (raw["DIQ010"] == 1).to_numpy()
    status = {"Diagnosed": diagnosed, "Undiagnosed": ~diagnosed & (raw["LBXGH"] >= 6.5).to_numpy()}
    rows = []
    for i, cycle in enumerate(CYCLES, 1):
        k = base & (raw["SDDSRVYR"] == i).to_numpy()
        for name, x in status.items():
            x = x[k].astype(float)
            rows += [{"cycle": cycle, "status": name, "measure": "Age-adjusted", **summary(adjusted(x, w[k], age[k]))},
                     {"cycle": cycle, "status": name, "measure": "Crude", **summary(mean(x, w[k]))},
                     {"cycle": cycle, "status": name, "measure": "Unweighted", "estimate": x.mean()}]
    trend = pd.DataFrame(rows)
    trend.round(4).to_csv(C.TABLES_DIR / "population_prevalence.csv", index=False)
    print(trend[trend["cycle"].isin([CYCLES[0], CYCLES[-1]])].round(3).to_string(index=False))

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(top=0.74, wspace=0.25)
    x = np.arange(10)
    for name, color in (("Diagnosed", viz.AQUA), ("Undiagnosed", viz.ORANGE)):
        t = trend[(trend["status"] == name) & (trend["measure"] == "Age-adjusted")]
        a.errorbar(x, t["estimate"], [t["estimate"] - t["lo"], t["hi"] - t["estimate"]],
                   fmt="-o", ms=5, color=color, label=name)
    a.set_title("Age-adjusted prevalence, adults 20 and over", fontsize=11, pad=8)
    for kind, color in (("Unweighted", viz.INK_MUTED), ("Crude", viz.AQUA)):
        t = trend[(trend["status"] == "Diagnosed") & (trend["measure"] == kind)]
        b.plot(x, t["estimate"], "-o", ms=5, color=color,
               label="Share of the sample" if kind == "Unweighted" else "Share of US adults (weighted)")
    b.set_title("Diagnosed diabetes with and without weights", fontsize=11, pad=8)
    for ax in (a, b):
        ax.set_xticks(x[::2], [c for c in CYCLES[::2]])
        ax.set_ylim(0, 0.2)
        ax.set_yticks([0, .05, .1, .15, .2], ["0%", "5%", "10%", "15%", "20%"])
        ax.legend(loc="upper left")
    first, last = (trend[(trend["status"] == "Diagnosed") & (trend["measure"] == "Age-adjusted")]["estimate"].iloc[i]
                   for i in (0, -1))
    viz.fig_title(fig, "Diagnosed diabetes has risen; undiagnosed has moved much less",
                  f"Diagnosed went from {first:.1%} to {last:.1%} after adjusting for age. "
                  "Ignoring the survey weights overstates how common it is.", x=0.125, y=0.95)
    viz.footnote(fig, "NHANES 1999-2018. Undiagnosed means HbA1c of 6.5% or more without a diagnosis. Bars are 95% intervals.")
    viz.save(fig, "14_diabetes_prevalence.png")

    # ---- 3. Table 1 and missing data in the survival cohort --------------------
    c = pd.read_csv(NHANES_DIR / "cohort.csv")
    w = np.column_stack([c["weight"], replicate_weights(c)])
    smoker = (c["log_cotinine"] >= np.log(COTININE_SMOKER)).where(c["log_cotinine"].notna()).astype(float)
    items = {"Age, years": c["age"], "Male": c["male"],
             **{e: (c["ethnicity"] == e) for e in ["Non-Hispanic White", "Non-Hispanic Black", "Mexican American",
                                                   "Other Hispanic", "Other"]},
             "College degree": (c["education"] == 4).where(c["education"].notna()),
             "Income to poverty ratio": c["income_ratio"], "Current smoker (cotinine)": smoker,
             "Body mass index, kg/m2": c["bmi"], "Systolic blood pressure, mm Hg": c["systolic_bp"],
             "Total cholesterol, mg/dL": c["cholesterol"], "HDL cholesterol, mg/dL": c["hdl"],
             "Told of high blood pressure": c["told_high_bp"], "Heart disease or stroke": c["heart_or_stroke"],
             "Cancer": c["cancer"]}
    rows = []
    for label, x in items.items():
        x = x.astype(float).to_numpy()
        for g in GROUPS:
            k = (c["group"] == g).to_numpy() & ~np.isnan(x)
            rows.append({"characteristic": label, "group": g, **summary(mean(x[k], w[k]))})
    table1 = pd.DataFrame(rows)
    table1.round(4).to_csv(C.TABLES_DIR / "population_table1.csv", index=False)
    print(table1.pivot(index="characteristic", columns="group", values="estimate").loc[list(items), GROUPS].round(3))

    risk = ["income_ratio", "education", "log_cotinine", "bmi", "systolic_bp", "cholesterol", "hdl", "heart_or_stroke"]
    rows = []
    for v in risk + ["any of these"]:
        gap = c[risk].isna().any(axis=1) if v == "any of these" else c[v].isna()
        rows.append({"variable": v, "n_missing": int(gap.sum()), "missing": gap.mean(),
                     **{f"missing_{g}": gap[c["group"] == g].mean() for g in GROUPS},
                     "died_if_missing": c.loc[gap, "death"].mean(), "died_if_observed": c.loc[~gap, "death"].mean(),
                     "age_if_missing": c.loc[gap, "age"].mean(), "age_if_observed": c.loc[~gap, "age"].mean()})
    miss = pd.DataFrame(rows)
    miss.round(4).to_csv(C.TABLES_DIR / "population_missing.csv", index=False)
    print(miss.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
