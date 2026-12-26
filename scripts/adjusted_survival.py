#!/usr/bin/env python3
"""Adjust the diabetes hazard ratios for more risk factors, handling missing data.

Compares dropping incomplete rows with multiple imputation, and tests what
happens if the missing incomes are lower than they look. Needs cohort.csv from
scripts/survival_analysis.py. Writes figure 15 and reports/tables/adjusted_cox.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz                                   # noqa: E402
from sugar.missing import impute, nelson_aalen, pool                 # noqa: E402
from sugar.nhanes import COTININE_SMOKER, NHANES_DIR                 # noqa: E402

M = 10
CONFOUNDERS = ["smoker", "education_2", "education_3", "education_4", "income_ratio"]
CLINICAL = ["bmi10", "bmi10_sq", "systolic_bp10", "cholesterol10", "hdl10", "heart_or_stroke"]
INCOMPLETE = ["income_ratio", "education", "log_cotinine", "bmi", "systolic_bp", "cholesterol", "hdl", "heart_or_stroke"]
MODELS = {
    "Age, sex, ethnicity": [],
    "+ smoking, education, income": CONFOUNDERS,
    "+ BMI, blood pressure, cholesterol, heart disease": CONFOUNDERS + CLINICAL,
}


def base_columns(c: pd.DataFrame) -> pd.DataFrame:
    age = (c["age"] - 50) / 10
    eth = pd.get_dummies(c["ethnicity"], dtype=float).drop(columns="Non-Hispanic White")
    return pd.concat([pd.DataFrame({
        "undiagnosed": (c["group"] == "Undiagnosed").astype(float),
        "diagnosed": (c["group"] == "Diagnosed").astype(float),
        "age10": age, "age10_sq": age ** 2, "male": c["male"].astype(float)}), eth], axis=1)


def derive(z: pd.DataFrame) -> pd.DataFrame:
    """Model terms, computed after imputation so they agree with the filled values."""
    edu = pd.DataFrame({f"education_{k}": (z["education"] == k).astype(float).where(z["education"].notna())
                        for k in (2, 3, 4)})
    bmi = (z["bmi"] - 28) / 10
    return pd.concat([edu, pd.DataFrame({
        "smoker": (z["log_cotinine"] >= np.log(COTININE_SMOKER)).astype(float).where(z["log_cotinine"].notna()),
        "income_ratio": z["income_ratio"], "bmi10": bmi, "bmi10_sq": bmi ** 2,
        "systolic_bp10": (z["systolic_bp"] - 120) / 10, "cholesterol10": (z["cholesterol"] - 190) / 10,
        "hdl10": (z["hdl"] - 50) / 10, "heart_or_stroke": z["heart_or_stroke"]})], axis=1)


def fit(design: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    d = pd.concat([design, x], axis=1).dropna()
    m = CoxPHFitter().fit(d, "years", "death", weights_col="weight", cluster_col="cluster", robust=True)
    return pd.DataFrame({"coef": m.params_, "var": m.standard_errors_ ** 2, "n": len(d), "deaths": d["death"].sum()})


def main() -> None:
    viz.use_house_style()
    c = pd.read_csv(NHANES_DIR / "cohort.csv")
    base = base_columns(c)
    design = pd.DataFrame({"years": c["years"], "death": c["death"], "weight": c["weight"] / c["weight"].mean(),
                           "cluster": c["stratum"] * 10 + c["psu"]})
    helper = base.assign(cycle=c["cycle"], log_weight=np.log(c["weight"]), hba1c=c["hba1c"],
                         death=c["death"], hazard=nelson_aalen(c["years"], c["death"]))
    copies = impute(pd.concat([c[INCOMPLETE], helper], axis=1), m=M)
    poorer = [z.assign(income_ratio=z["income_ratio"].where(c["income_ratio"].notna(),
                                                            (z["income_ratio"] - 1).clip(lower=0))) for z in copies]

    jobs, labels = [], []
    names = list(MODELS)
    for name, extra in MODELS.items():
        labels.append((name, "Complete rows only")); jobs.append((c, extra))
        if extra:
            labels += [(name, "Multiple imputation")] * M; jobs += [(z, extra) for z in copies]
    labels += [(names[1], "Imputation, missing incomes 1 point lower")] * M
    jobs += [(z, MODELS[names[1]]) for z in poorer]
    fits = Parallel(n_jobs=4)(delayed(fit)(design, pd.concat([base, derive(z)[extra]], axis=1)) for z, extra in jobs)

    rows = []
    for key in dict.fromkeys(labels):
        got = [f for f, k in zip(fits, labels) if k == key]
        if len(got) > 1:
            p = pool([g["coef"] for g in got], [g["var"] for g in got])
        else:
            half = 1.96 * np.sqrt(got[0]["var"])
            p = {"estimate": got[0]["coef"], "lo": got[0]["coef"] - half, "hi": got[0]["coef"] + half,
                 "missing_information": np.zeros(len(half))}
        out = pd.DataFrame({k: np.asarray(v) for k, v in p.items() if k != "se"}, index=got[0].index)
        out[["estimate", "lo", "hi"]] = np.exp(out[["estimate", "lo", "hi"]])
        rows.append(out.rename_axis("term").reset_index().assign(
            model=key[0], method=key[1], n=int(got[0]["n"].iloc[0]), deaths=int(got[0]["deaths"].iloc[0])))
    table = pd.concat(rows).rename(columns={"estimate": "hazard_ratio"})
    table = table[["model", "method", "term", "hazard_ratio", "lo", "hi", "missing_information", "n", "deaths"]]
    table.round(4).to_csv(C.TABLES_DIR / "adjusted_cox.csv", index=False)
    main_terms = table[table["term"].isin(["undiagnosed", "diagnosed"])]
    print(main_terms.round(3).to_string(index=False))
    print(table[(table["model"] == names[2]) & (table["method"] == "Multiple imputation")].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    fig.subplots_adjust(top=0.74, wspace=0.08, left=0.27)
    style = {"Complete rows only": (viz.ORANGE, -0.13), "Multiple imputation": (viz.BLUE, 0.13)}
    for ax, term, label in zip(axes, ("undiagnosed", "diagnosed"), ("Undiagnosed diabetes", "Diagnosed diabetes")):
        for method, (color, shift) in style.items():
            t = main_terms[(main_terms["term"] == term) & (main_terms["method"] == method)]
            y = [names.index(m) + (shift if m != names[0] else 0) for m in t["model"]]
            ax.errorbar(t["hazard_ratio"], y, xerr=[t["hazard_ratio"] - t["lo"], t["hi"] - t["hazard_ratio"]],
                        fmt="o", ms=6, color=color, label=method)
        ax.axvline(1, color=viz.AXIS, lw=1, zorder=1)
        ax.set_title(label, fontsize=11, pad=8)
        ax.set_xlim(0.9, 2.1)
        ax.set_xlabel("Hazard ratio against no diabetes")
    axes[0].set_yticks(range(3), names); axes[0].set_ylim(2.5, -0.5)
    axes[0].legend(loc="upper right")
    d = main_terms[(main_terms["term"] == "diagnosed") & (main_terms["method"] == "Multiple imputation")]["hazard_ratio"].tolist()
    viz.fig_title(fig, "Smoking, education and income explain little of the gap",
                  f"Diagnosed diabetes: {d[0]:.2f} times the death rate after adding them, {d[1]:.2f} after clinical factors too.",
                  x=0.02, y=0.95)
    viz.footnote(fig, f"NHANES 1999-2018, survey-weighted. Bars are 95% intervals. {M} imputed copies, pooled with Rubin's rules.")
    viz.save(fig, "15_adjusted_hazard_ratios.png")


if __name__ == "__main__":
    main()
