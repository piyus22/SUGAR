#!/usr/bin/env python3
"""Had current smokers with diabetes quit, how many fewer would die within 10 years?

Follows docs/protocol_smoking.md. Needs cohort.csv from scripts/survival_analysis.py.
Writes figures 22-24 and reports/tables/smoking_*.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar import config as C, viz                                                    # noqa: E402
from sugar.causal import (                                                            # noqa: E402
    HORIZON, ILLNESS, LATER, balance, design, e_value, effects, load_smokers, pseudo_deaths, quitter_weights,
)
from sugar.missing import impute, nelson_aalen, pool                                  # noqa: E402
from sugar.nhanes import NHANES_DIR                                                   # noqa: E402
from sugar.survival import at_times, kaplan_meier, replicate_weights                  # noqa: E402

M, BOOT = 10, 200
GAPPY = ["education", "income_ratio", "age_started", "diabetes_years", *ILLNESS, *LATER]
ETHNICITY = ["Mexican American", "Other Hispanic", "Non-Hispanic Black", "Other"]


def summarise(c, copies, weights, keep, extra=ILLNESS, quit=None, cut=None) -> pd.DataFrame:
    """Risks, difference and log ratio for each method, pooled over the copies. ``weights`` has the estimate first."""
    quit = (c["quit"] if quit is None else quit).to_numpy()[keep]
    years, death = c["years"].to_numpy()[keep], c["death"].to_numpy()[keep]
    risk, w = pseudo_deaths(years, death), weights[keep]

    def one(z):
        x = design(z[keep], extra).to_numpy()
        return [effects(x, quit, risk, years, death, w[:, b], cut) for b in range(w.shape[1])]

    runs = Parallel(n_jobs=4)(delayed(one)(z) for z in copies)
    rows = []
    for method in runs[0][0]:
        a = np.array([[r[method] for r in run] for run in runs])            # copies x resamples x (smoking, had quit)
        q = np.stack([a[..., 0], a[..., 1], a[..., 1] - a[..., 0], np.log(a[..., 1] / a[..., 0])], axis=-1)
        p = pool(q[:, 0], q[:, 1:].var(axis=1, ddof=1)) if len(copies) > 1 else None
        if p is None:
            se = q[0, 1:].std(axis=0, ddof=1)
            p = {"estimate": q[0, 0], "lo": q[0, 0] - 1.96 * se, "hi": q[0, 0] + 1.96 * se}
        for i, name in enumerate(("Risk as smokers", "Risk had they quit", "Difference", "Ratio")):
            f = np.exp if name == "Ratio" else (lambda v: v)
            rows.append({"method": method, "quantity": name, **{k: f(np.asarray(p[k])[i]) for k in ("estimate", "lo", "hi")}})
    return pd.DataFrame(rows).assign(people=int(keep.sum()), smokers=int((quit == 0).sum()), deaths=int(death.sum()))


def main() -> None:
    viz.use_house_style()
    c, flow = load_smokers()
    flow.to_csv(C.TABLES_DIR / "smoking_cohort_flow.csv", index=False)
    print(flow.to_string(index=False))
    full = pd.read_csv(NHANES_DIR / "cohort.csv", usecols=["id", "stratum", "psu", "weight"])
    row = pd.Series(np.arange(len(full)), index=full["id"])[c["id"]].to_numpy()
    w = np.column_stack([c["weight"], replicate_weights(full, BOOT)[row]])
    base = c["weight"].to_numpy()

    known = pd.concat([c[["quit", "age", "male", "cycle", "death"]], pd.DataFrame(
        {**{e: c["ethnicity"] == e for e in ETHNICITY}, "log_weight": np.log(c["weight"]),
         "hazard": nelson_aalen(c["years"], c["death"])})], axis=1).astype(float)
    print("missing", c[GAPPY].isna().mean().round(3).to_dict())
    copies = impute(pd.concat([c[GAPPY], known], axis=1), m=M)

    # ---- Balance and overlap, before any outcome ------------------------------------
    x = design(copies[0], ILLNESS)
    quit = c["quit"].to_numpy()
    odds = quitter_weights(x.to_numpy(), quit, base)
    b = balance(x, quit, base, odds)
    b.round(4).to_csv(C.TABLES_DIR / "smoking_balance.csv", index=False)
    print(b.round(3).to_string(index=False))
    q = quit == 1
    size = lambda v: v.sum() ** 2 / (v ** 2).sum()
    print(f"former smokers {q.sum()}, worth {size(base[q]):.0f} by survey weight and {size((base * odds)[q]):.0f} after weighting")

    # ---- Main result ------------------------------------------------------------------
    everyone = np.ones(len(c), bool)
    main_result = summarise(c, copies, w, everyone)
    main_result.round(4).to_csv(C.TABLES_DIR / "smoking_effect.csv", index=False)
    print(main_result.round(3).to_string(index=False))

    # ---- Checks listed in the protocol ----------------------------------------------
    complete = c[GAPPY[:4] + ILLNESS].notna().all(axis=1).to_numpy()
    recoded = c["quit"].where(~(c["nicotine"] == 1), 0)
    smoker = quit == 0
    cases = {
        "Main analysis": dict(keep=everyone),
        "Leave out deaths in the first 2 years": dict(keep=~((c["death"] == 1) & (c["years"] < 2)).to_numpy()),
        "Do not adjust for illness": dict(keep=everyone, extra=[]),
        "Also adjust for BMI, blood pressure, HbA1c": dict(keep=everyone, extra=ILLNESS + LATER),
        "Former smokers with nicotine count as smokers": dict(keep=everyone, quit=recoded),
        "Exams 1999-2008, full 10-year follow-up": dict(keep=(c["cycle"] <= 5).to_numpy()),
        "Complete rows only": dict(keep=complete, one=True),
        "Largest weights cut": dict(keep=everyone, cut=0.99),
        "Quit under 5 years ago": dict(keep=smoker | (c["years_quit"] < 5).to_numpy()),
        "Quit 5 to 14 years ago": dict(keep=smoker | c["years_quit"].between(5, 15, inclusive="left").to_numpy()),
        "Quit 15 or more years ago": dict(keep=smoker | (c["years_quit"] >= 15).to_numpy()),
    }
    rows = []
    for name, k in cases.items():
        one = k.pop("one", False)
        r = summarise(c, copies[:1] if one else copies, w, **k)
        rows.append(r[(r["method"] == "Doubly robust") & r["quantity"].isin(["Difference", "Ratio"])].assign(check=name))
    checks = pd.concat(rows)[["check", "quantity", "estimate", "lo", "hi", "people", "smokers", "deaths"]]
    checks.round(4).to_csv(C.TABLES_DIR / "smoking_checks.csv", index=False)
    print(checks.round(3).to_string(index=False))

    ratio = main_result.set_index(["method", "quantity"]).loc[("Doubly robust", "Ratio")]
    near = ratio["hi"] if ratio["estimate"] < 1 else ratio["lo"]
    crosses = ratio["lo"] <= 1 <= ratio["hi"]
    ev = pd.DataFrame([{"for": "Estimate", "e_value": e_value(ratio["estimate"])},
                       {"for": "End of the interval nearest no effect", "e_value": 1.0 if crosses else e_value(near)}])
    ev.round(3).to_csv(C.TABLES_DIR / "smoking_e_value.csv", index=False)
    print(ev.round(2).to_string(index=False))

    figures(c, b, base, odds, main_result, checks)


def figures(c, b, base, odds, main_result, checks) -> None:
    quit = c["quit"].to_numpy()
    q, s = quit == 1, quit == 0
    names = {"male": "Male", "age": "Age", "age squared": "Age squared", "age x male": "Age for men", "income": "Income",
             "cycle": "Exam year", "age started": "Age started smoking", "diabetes years": "Years with diabetes",
             "education 2": "High school", "education 3": "Some college", "education 4": "College degree",
             "Other": "Other ethnicity", "heart_or_stroke": "Heart disease or stroke", "cancer": "Cancer"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(top=0.8, left=0.2, wspace=0.22)
    o = b.reindex(b["before"].abs().sort_values().index)
    y = np.arange(len(o))
    axes[0].axvspan(-0.1, 0.1, color=viz.GRID, alpha=0.6, lw=0)
    axes[0].hlines(y, o["before"], o["after"], color=viz.AXIS, lw=1)
    axes[0].plot(o["before"], y, "o", ms=7, color=viz.ORANGE, label="Before weighting")
    axes[0].plot(o["after"], y, "o", ms=7, color=viz.BLUE, label="After weighting")
    axes[0].axvline(0, color=viz.AXIS, lw=1)
    axes[0].set_yticks(y, [names.get(v, v) for v in o["variable"]])
    axes[0].set(xlabel="Former minus current smokers, in standard deviations", title="Balance")
    axes[0].legend(loc="lower right", fontsize=9)
    ages = np.arange(20, 86, 5)
    for k, w, label, color in ((s, base, "Current smokers", viz.INK_MUTED), (q, base, "Former smokers", viz.ORANGE),
                               (q, base * odds, "Former, weighted", viz.BLUE)):
        h = np.histogram(c["age"].to_numpy()[k], ages, weights=w[k])[0]
        axes[1].stairs(h / h.sum(), ages, color=color, lw=2.2, label=label)
    axes[1].set(xlabel="Age at the exam", ylabel="Share of the group", title="Age", ylim=(0, 0.26), yticks=np.arange(0, 0.26, 0.05))
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[1].legend(loc="upper left", fontsize=9)
    viz.fig_title(fig, "Weighting makes former smokers comparable to current smokers",
                  "Adults with diagnosed diabetes. The shaded band is the limit set in the protocol, 0.1.", x=0.02, y=0.96)
    viz.save(fig, "22_smoking_balance.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(top=0.8, right=0.78)
    t = np.linspace(0, HORIZON, 121)
    years, death = c["years"].to_numpy(), c["death"].to_numpy()
    for k, w, label, color, style, lift in ((s, base, "Current smokers", viz.INK, "-", -9), (q, base * odds, "Had they quit", viz.BLUE, "-", 9),
                                            (q, base, "Former smokers,\nnot weighted", viz.ORANGE, "--", 0)):
        v = at_times(kaplan_meier(years[k], death[k], w[k]), t, 1.0)
        ax.step(t, v, where="post", color=color, lw=2.2, ls=style)
        ax.annotate(f"{label}\n{v[-1]:.0%}", (HORIZON, v[-1]), xytext=(8, lift), textcoords="offset points", va="center", fontsize=9, color=viz.INK_SECONDARY)
    ax.set(xlabel="Years after the exam", ylabel="Alive", xlim=(0, HORIZON), ylim=(0.4, 1))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    viz.fig_title(fig, "Survival of current smokers with diabetes, and had they quit", "Kaplan-Meier, survey-weighted. NHANES 1999-2018.", x=0.02, y=0.96)
    viz.save(fig, "23_smoking_survival.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, gridspec_kw={"height_ratios": [4, 11]})
    fig.subplots_adjust(top=0.84, left=0.4, hspace=0.12)
    top = main_result[main_result["quantity"] == "Difference"].rename(columns={"method": "check"})
    for ax, d in ((axes[0], top), (axes[1], checks[checks["quantity"] == "Difference"])):
        y = np.arange(len(d))
        color = [viz.BLUE if k in ("Doubly robust", "Main analysis") else viz.INK_MUTED for k in d["check"]]
        for i, (_, r) in enumerate(d.iterrows()):
            ax.errorbar(100 * r.estimate, i, xerr=[[100 * (r.estimate - r.lo)], [100 * (r.hi - r.estimate)]], fmt="o", ms=7, color=color[i])
        ax.axvline(0, color=viz.AXIS, lw=1)
        ax.set_yticks(y, d["check"]); ax.set_ylim(len(d) - 0.5, -0.5)
    axes[1].set_xlabel("Deaths within 10 years per 100 smokers, had they quit minus as they are")
    viz.fig_title(fig, "Four ways to estimate it, and how it holds up", "Below zero means fewer deaths after quitting. Bars are 95% intervals.", x=0.02, y=0.96)
    viz.save(fig, "24_smoking_effect.png")


if __name__ == "__main__":
    main()
