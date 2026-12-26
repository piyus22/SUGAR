#!/usr/bin/env python3
"""Write the data behind the web app in web/public.

Run last: it needs the cohort and the tables from `make survival population
detection survival-ml`. Only survey-weighted summaries and model coefficients
leave this script, never a row about a person.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from detect_undiagnosed import TRAIN, logistic, out_of_fold               # noqa: E402
from sugar import config as C                                             # noqa: E402
from sugar.detection import FULL, full_ada_score, load_detection          # noqa: E402
from sugar.nhanes import NHANES_DIR                                       # noqa: E402
from sugar.survival import curve_with_ci, kaplan_meier, replicate_weights  # noqa: E402

OUT = ROOT / "web" / "public" / "data"
GROUPS = ["No diabetes", "Undiagnosed", "Diagnosed"]
BANDS = [("All ages", 20, 200), ("Age 20 to 44", 20, 45), ("Age 45 to 64", 45, 65), ("Age 65 and over", 65, 200)]
YEARS = np.arange(0, 15.01, 0.25)


def survival_curves() -> list[dict]:
    d = pd.read_csv(NHANES_DIR / "cohort.csv")
    w = replicate_weights(d)
    out = []
    for band, lo, hi in BANDS:
        curves = []
        for g in GROUPS:
            k = (d["age"].between(lo, hi - 1) & (d["group"] == g)).to_numpy()
            c = curve_with_ci(d[k], w[k], YEARS, lambda x, v: kaplan_meier(x["years"], x["death"], v), 1.0)
            curves.append({"group": g, **{m: c[m].round(4).tolist() for m in ("estimate", "lo", "hi")},
                           "at_risk": [int((d.loc[k, "years"] >= t).sum()) for t in (0, 5, 10, 15)]})
        out.append({"band": band, "curves": curves})
    return out


def detection_model() -> dict:
    """Flatten the tuned logistic pipeline into numbers the browser can add up."""
    tuning = pd.read_csv(C.TABLES_DIR / "detection_tuning.csv")
    tuning = tuning[(tuning["model"] == "Logistic regression") & (tuning["inputs"] == "All inputs")]
    c = eval(tuning.loc[tuning["log_loss"].idxmin(), "params"], {"__builtins__": {}})["C"]
    d, _ = load_detection()
    d = d[d["eligible"] & d["cycle"].isin(TRAIN)].reset_index(drop=True)
    pipe = logistic(FULL, c).fit(d[FULL], d["outcome"])
    pre, clf = pipe[0], pipe[-1]
    coef, at = clf.coef_[0], 0
    model = {"C": c, "curved": {}, "linear": {}, "intercept": float(clf.intercept_[0])}

    impute, scale, spline = pre.named_transformers_["curved"]
    for j, f in enumerate(pre.transformers_[0][2]):
        b = spline.bsplines_[j]
        n = len(b.t) - b.k - 1
        model["curved"][f] = {"median": float(impute.statistics_[j]), "mean": float(scale.mean_[j]),
                              "scale": float(scale.scale_[j]), "knots": b.t.tolist(), "coef": coef[at:at + n].tolist()}
        at += n
    impute, scale = pre.named_transformers_["other"]
    for j, f in enumerate(pre.transformers_[1][2]):
        slope = coef[at] / scale.scale_[j]
        model["linear"][f] = {"median": float(impute.statistics_[j]), "coef": float(slope)}
        model["intercept"] -= float(slope * scale.mean_[j])
        at += 1
    model["ethnicity"] = dict(zip(pre.named_transformers_["ethnicity"].categories_[0], coef[at:].tolist()))
    # Ethnicity left blank counts as the US adult mix.
    share = {e: np.average(d["ethnicity"] == e, weights=d["weight"]) for e in model["ethnicity"]}
    model["ethnicity"]["Not given"] = float(sum(v * share[e] for e, v in model["ethnicity"].items()))

    # For people who have not measured their waist.
    k = d[["bmi", "waist"]].notna().all(axis=1)
    a, b, m = np.linalg.lstsq(np.column_stack([np.ones(k.sum()), d.loc[k, "bmi"], d.loc[k, "male"]]),
                              d.loc[k, "waist"], rcond=None)[0]
    model["waist_from_bmi"] = {"intercept": float(a), "bmi": float(b), "male": float(m)}

    # The cut-off flags the same share of training adults as the ADA test does.
    p = out_of_fold(lambda: logistic(FULL, c), d, FULL)
    order = np.argsort(-p)
    share = np.average(full_ada_score(d) >= 5, weights=d["weight"])
    cum = d["weight"].to_numpy()[order].cumsum() / d["weight"].sum()
    model["cutoff"] = float(p[order][np.searchsorted(cum, share)])
    model["average_risk"] = float(np.average(d["outcome"], weights=d["weight"]))
    return model


def check_exports() -> None:
    """The exported models must score real people as the original ones did."""
    import subprocess

    from sugar.survival_ml import TEST, load_ten_year

    d = load_ten_year()
    d = d[d["cycle"].isin(TEST)].reset_index(drop=True)
    found, _ = load_detection()
    train = found[found["eligible"] & found["cycle"].isin(TRAIN)].reset_index(drop=True)
    people = lambda t: json.loads(t.to_json(orient="records", double_precision=15))
    r = subprocess.run(["node", str(ROOT / "scripts" / "score_app_models.mjs")], capture_output=True, text=True, check=True,
                       input=json.dumps({"survival": people(d), "detection": people(train[FULL])}))
    got = json.loads(r.stdout)
    died = 1 - np.array(got["survival"])[:, -1]
    ratio = np.average(died, weights=d["weight"]) / np.average(d["event10"], weights=d["weight"])
    m = pd.read_csv(C.TABLES_DIR / "survival_ml_metrics.csv").set_index(["model", "metric"])["estimate"]
    assert abs(ratio - m["Penalised Cox", "expected_over_observed"]) < 2e-3, ratio
    c = json.loads((OUT / "detection_model.json").read_text())["C"]
    p = logistic(FULL, c).fit(train[FULL], train["outcome"]).predict_proba(train[FULL])[:, 1]
    np.testing.assert_allclose(got["detection"], p, rtol=1e-6)
    print(f"browser models match Python on {len(d):,} and {len(train):,} people")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = lambda name: pd.read_csv(C.TABLES_DIR / f"{name}.csv").replace({np.nan: None}).to_dict("records")
    results = {"years": YEARS.tolist(), "survival": survival_curves(),
               "framing": table("survival_framing"), "models": table("survival_ml_metrics")}
    (OUT / "results.json").write_text(json.dumps(results, separators=(",", ":")))
    (OUT / "detection_model.json").write_text(json.dumps(detection_model(), indent=1))
    check_exports()
    for f in sorted(OUT.glob("*.json")):
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
