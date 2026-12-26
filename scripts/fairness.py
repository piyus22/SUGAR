#!/usr/bin/env python3
"""Check the two models in the web app, and the readmission model, group by group.

Every person is scored by a model that did not learn from them. The two app models are
also refitted without ethnicity, to see what that input does and for whom, and scored in
JavaScript with only the answers the app collects, to see what its short form costs.
Needs `make nhanes survival detection survival-ml readmission`. Writes figures 25-26
and reports/tables/fairness_*.csv.
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import detect_undiagnosed as detect                                       # noqa: E402
import readmission as stays                                               # noqa: E402
import survival_ml                                                        # noqa: E402
from sugar import config as C, viz                                        # noqa: E402
from sugar.detection import FULL, load_detection                          # noqa: E402
from sugar.fairness import by_group                                       # noqa: E402
from sugar.readmission import load_stays, patient_weights                 # noqa: E402
from sugar.survival import replicate_weights                              # noqa: E402
from sugar.survival_ml import BINARY, NUMERIC, TEST, TRAIN, load_ten_year  # noqa: E402

DATA = ROOT / "web" / "public" / "data"
SAME = "Non-Hispanic White"         # giving everyone one value removes ethnicity as an input


def nhanes_groups(d) -> pd.DataFrame:
    cut = lambda v, edges, names: pd.cut(v, edges, right=False, labels=names)
    return pd.DataFrame({
        "Sex": np.where(d["male"] == 1, "Men", "Women"),
        "Age": cut(d["age"], [20, 45, 65, 200], ["20 to 44", "45 to 64", "65 and over"]),
        "Ethnicity": d["ethnicity"].astype(object),
        "Income": cut(d["income_ratio"], [0, 1.3, 3.5, 99], ["Low income", "Middle income", "High income"]),
        "Education": d["education"].map({1: "Below high school", 2: "High school", 3: "Some college", 4: "College degree"}).astype(
            pd.CategoricalDtype(["Below high school", "High school", "Some college", "College degree"], ordered=True)),
    }, index=d.index)


def in_browser(**people) -> dict:
    """Score people with the app's own code. Questions its forms do not ask are left blank."""
    blank = {"survival": [], "detection": []}
    r = subprocess.run(["node", str(ROOT / "scripts" / "score_app_models.mjs")], capture_output=True, text=True, check=True,
                       input=json.dumps(blank | {k: json.loads(v.to_json(orient="records", double_precision=15)) for k, v in people.items()}))
    return {k: np.array(v) for k, v in json.loads(r.stdout).items()}


def optional(d) -> pd.DataFrame:
    """The app's three optional questions, answered. Income has three levels, scored as in web/public/index.html."""
    level = pd.cut(d["income_ratio"], [0, 1.3, 3.5, 99], right=False, labels=[0.8, 2.3, 4.8]).astype(float)
    return pd.DataFrame({"income_ratio": level, "education": d["education"], "ethnicity": d["ethnicity"].astype(object)})


def detection() -> list:
    main_years, _ = load_detection()
    reps = np.column_stack([main_years["weight"], replicate_weights(main_years)])
    ok = main_years["eligible"].to_numpy()
    d, reps = main_years[ok].reset_index(drop=True), reps[ok]
    saved = json.loads((DATA / "detection_model.json").read_text())
    train, late = d["cycle"].isin(detect.TRAIN).to_numpy(), d["cycle"].isin(detect.TEST).to_numpy()

    def predict(frame):
        """2015-2018 from the final model. Each earlier cycle from a model fitted without it."""
        make = lambda: detect.logistic(FULL, saved["C"])
        p = np.zeros(len(frame))
        early = frame[train].reset_index(drop=True)
        p[train] = detect.out_of_fold(make, early, FULL)
        p[late] = make().fit(early[FULL], early["outcome"]).predict_proba(frame.loc[late, FULL])[:, 1]
        order = np.argsort(-p[train])
        w = early["weight"].to_numpy()[order]
        return p, p[train][order], w.cumsum() / w.sum()

    p, _, _ = predict(d)
    flag = p >= saved["cutoff"]
    # Without ethnicity, the cut-off is moved to flag the same share of the training years.
    q, ranked, share = predict(d.assign(ethnicity=pd.Categorical([SAME] * len(d), categories=d["ethnicity"].cat.categories)))
    cut = ranked[np.searchsorted(share, np.average(flag[train], weights=d["weight"][train]))]
    y, g = d["outcome"].to_numpy(), nhanes_groups(d)
    jobs = []
    for sample, k in (("2015-2018", late), ("2007-2018", np.ones(len(d), bool))):
        jobs += [("Undiagnosed diabetes", sample, "All inputs", y[k], p[k], g[k], reps[k], flag[k]),
                 ("Undiagnosed diabetes", sample, "Without ethnicity", y[k], q[k], g[k], reps[k], (q >= cut)[k])]
    waist = saved["waist_from_bmi"]
    form = d.loc[late, ["age", "male", "bmi", "height", "told_high_bp", "family_history", "gestational", "active", "leisure_active"]]
    form = form.assign(waist=waist["intercept"] + waist["bmi"] * form["bmi"] + waist["male"] * form["male"])
    for version, answers in (("App, optional questions blank", form), ("App, all answered", form.join(optional(d[late])))):
        a = in_browser(detection=answers)["detection"]
        jobs.append(("Undiagnosed diabetes", "2015-2018", version, y[late], a, g[late], reps[late], a >= saved["cutoff"]))
    cuts = age_cutoffs(jobs[0], (y[train], p[train], reps[train, 0], g.loc[train, "Age"]))
    cuts.round(4).to_csv(C.TABLES_DIR / "fairness_age_cutoffs.csv", index=False)
    print(cuts.assign(v=cuts["estimate"].round(3)).pivot(index=["rule", "group"], columns="metric", values="v").to_string())
    return jobs


def age_cutoffs(job_app, d_train) -> pd.DataFrame:
    """One cut-off for all, against one per age group that finds 80% of cases in the training years."""
    *_, y, p, g, reps, flag = job_app
    ty, tp, tw, tage = d_train
    own = np.zeros(len(y), bool)
    for a in tage.cat.categories:
        k = ((tage == a) & (ty == 1)).to_numpy()
        order = np.argsort(-tp[k])
        cum = tw[k][order].cumsum() / tw[k].sum()
        own |= (g["Age"] == a).to_numpy() & (p >= tp[k][order][np.searchsorted(cum, 0.8)])
    rows = [by_group(y, p, g[["Age"]], reps, f).assign(rule=r) for r, f in (("One cut-off", flag), ("A cut-off per age group", own))]
    t = pd.concat(rows)
    return t[t["metric"].isin(["flagged", "sensitivity", "specificity", "ppv"])][["rule", "group", "people", "cases", "metric", "estimate", "lo", "hi"]]


def survival() -> list:
    d = load_ten_year()
    train, test = (d[d["cycle"].isin(c)].reset_index(drop=True) for c in (TRAIN, TEST))
    reps = np.column_stack([test["weight"], replicate_weights(test)])
    t = pd.read_csv(C.TABLES_DIR / "survival_ml_tuning.csv")
    t = t[t["model"] == "Penalised Cox"]
    params = json.loads(t.loc[t["integrated_brier"].idxmin(), "params"])
    medians = train[NUMERIC + BINARY].median()

    def risk(blank):
        a, b = (x.assign(ethnicity=SAME) if blank else x for x in (train, test))
        return 1 - survival_ml.fit("Penalised Cox", params, a, medians)[0](b)[:, -1]

    y, g = test["event10"].to_numpy(), nhanes_groups(test)
    g["Diabetes"] = test["group"].astype(pd.CategoricalDtype(["No diabetes", "Undiagnosed", "Diagnosed"], ordered=True))
    form = test[["age", "male", "bmi", "systolic_bp", "undiagnosed", "diagnosed", "former_smoker", "current_smoker",
                 "told_high_bp", "heart_or_stroke", "cancer"]].copy()
    typical = json.loads((DATA / "survival_model.json").read_text())["hba1c_by_group"]
    form["hba1c"] = test["group"].map(typical)
    app = lambda answers: 1 - in_browser(survival=answers)["survival"][:, -1]
    return [("Death within 10 years", "2005-2008", version, y, p, g, reps, None)
            for version, p in (("All inputs", risk(False)), ("Without ethnicity", risk(True)), ("App, optional questions blank", app(form)),
                               ("App, all answered", app(form.join(optional(test)))))]


def readmission() -> list:
    d, _ = load_stays()
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(d, groups=d["patient"]))
    train, test = d.iloc[a], d.iloc[b].reset_index(drop=True)
    t = pd.read_csv(C.TABLES_DIR / "readmission_tuning.csv")
    t = t[t["model"] == "LightGBM"]
    model = stays.make("LightGBM", json.loads(t.loc[t["log_loss"].idxmin(), "params"]))
    p = model.fit(train[stays.INPUTS], train["outcome"]).predict_proba(test[stays.INPUTS])[:, 1]
    g = pd.DataFrame({"Sex": np.where(test["male"] == 1, "Men", "Women"),
                      "Age": pd.cut(test["age"], [20, 50, 70, 200], right=False, labels=["20 to 49", "50 to 69", "70 and over"]),
                      "Ethnicity": test["race"].replace({"AfricanAmerican": "Black", "Caucasian": "White"})})
    reps = np.column_stack([np.ones(len(test)), patient_weights(test["patient"], 200)])
    return [("Readmission within 30 days", "Held-out patients", "LightGBM", test["outcome"].to_numpy(), p, g, reps,
             p >= np.quantile(p, 1 - stays.FLAGGED))]


def main() -> None:
    viz.use_house_style()
    jobs = detection() + survival() + readmission()
    parts = Parallel(n_jobs=4)(delayed(by_group)(y, p, g, r, f) for *_, y, p, g, r, f in jobs)
    out = pd.concat([t.assign(model=m, sample=s, version=v) for t, (m, s, v, *_) in zip(parts, jobs)])
    out = out[["model", "sample", "version", *[c for c in out if c not in ("model", "sample", "version")]]]
    out.round(4).to_csv(C.TABLES_DIR / "fairness_groups.csv", index=False)
    text = out.assign(v=out.apply(lambda r: f"{r.estimate:.3f} ({r.lo:.3f}, {r.hi:.3f})" + ("*" if r.gap_lo > 0 or r.gap_hi < 0 else ""), axis=1))
    for key, t in text.groupby(["model", "sample", "version"], sort=False):
        print("\n", *key, " * = differs from everyone outside the group")
        print(t.pivot(index=["by", "group", "people", "cases"], columns="metric", values="v").to_string())
    figures(out)


def forest(axes, t, metrics, color, offset=0.0, label=None) -> list:
    """One row per group, one panel per metric."""
    rows = t.drop_duplicates(["by", "group"])[["by", "group"]].reset_index(drop=True)
    y = np.arange(len(rows)) + (rows["by"] != rows["by"].shift()).cumsum() * 0.7
    for ax, m in zip(axes, metrics):
        r = rows.merge(t[t["metric"] == m], on=["by", "group"], how="left")
        ax.errorbar(r["estimate"], y + offset, xerr=[r["estimate"] - r["lo"], r["hi"] - r["estimate"]], fmt="o", ms=5, lw=1.4, color=color, label=label)
    axes[0].set_yticks(y, rows["group"])
    axes[0].set_ylim(y.max() + 0.8, y.min() - 0.8)
    return list(y)


def figures(out) -> None:
    percent = lambda v, _: f"{v:.0%}"
    t = out[(out["model"] == "Undiagnosed diabetes") & (out["sample"] == "2007-2018") & (out["version"] == "All inputs")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 7), sharey=True)
    fig.subplots_adjust(top=0.82, left=0.16, wspace=0.12)
    forest(axes, t, ["sensitivity", "specificity", "ppv", "expected_over_observed"], viz.BLUE)
    for ax, name in zip(axes, ("Cases found", "Others not flagged", "Flagged who have it", "Predicted / actual")):
        ax.set_title(name, fontsize=11, pad=8)
    for ax in axes[:3]:
        ax.xaxis.set_major_formatter(percent)
    axes[3].axvline(1, color=viz.AXIS, lw=1.2)
    viz.fig_title(fig, "One cut-off for undiagnosed diabetes treats age groups very differently",
                  "Adults without a diagnosis, 2007-2018, each scored by a model that never saw their survey years.", x=0.02, y=0.97)
    viz.footnote(fig, "NHANES, survey-weighted. Low income is under 1.3 times the poverty line, high is 3.5 times or more. Bars are 95% intervals from resampled clusters.")
    viz.save(fig, "25_fairness_detection.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True)
    fig.subplots_adjust(top=0.8, left=0.2, wspace=0.1)
    for v, color, off in (("All inputs", viz.BLUE, -0.22), ("App, optional questions blank", viz.ORANGE, 0), ("App, all answered", viz.AQUA, 0.22)):
        t = out[(out["model"] == "Death within 10 years") & (out["version"] == v)]
        forest(axes, t, ["expected_over_observed", "roc_auc"], color, off, v)
    axes[0].axvline(1, color=viz.AXIS, lw=1.2)
    axes[0].set_title("Predicted / actual deaths: 1 is right", fontsize=11, pad=8)
    axes[1].set_title("ROC AUC at 10 years: higher is better", fontsize=11, pad=8)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.06), ncol=3, fontsize=9)
    viz.fig_title(fig, "Are the 10-year survival predictions right for everyone?", "Penalised Cox model. Trained on 1999-2004, tested on 2005-2008.", x=0.02, y=0.97)
    viz.footnote(fig, "NHANES, survey-weighted. Low income is under 1.3 times the poverty line, high is 3.5 times or more. Bars are 95% intervals from resampled clusters.")
    viz.save(fig, "26_fairness_survival.png")


if __name__ == "__main__":
    main()
