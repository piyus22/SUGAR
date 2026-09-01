"""Export reference distributions so the site can place a patient in context.

A probability on its own is hard to read. "9.3%" means little until you know
that it sits above three quarters of comparable patients. This writes, per sex:

  * the distribution of screening-model risk across the analysis cohort
  * the distribution of HbA1c, which is discrete here (18 values), so exact

Honest limitation, carried into the artifact rather than hidden: gender="Other"
has 14 patients. Any percentile computed from it would be noise, so the group is
exported with reliable=false and the site falls back to the whole cohort and
says so -- the same policy sugar.evaluate.subgroup_report uses.

The reference is the full analysis cohort, which the model was partly trained
on. That is appropriate for a descriptive "where do you sit" comparison; it is
not an evaluation, and no performance claim is made from it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sugar import config as C          # noqa: E402
from sugar.data import load_analysis   # noqa: E402
from sugar.features import get_xy      # noqa: E402

OUT = ROOT / "site" / "distributions.json"
MIN_N = 100          # below this a subgroup percentile is not reportable
N_BINS = 60
PROB_HI = 0.90       # observed maximum sits just under this
N_QUANTILES = 1001   # 0.1% resolution for percentile lookup


def _group(probs: np.ndarray, hba1c: np.ndarray, y: np.ndarray, levels: np.ndarray) -> dict:
    counts, _ = np.histogram(probs, bins=N_BINS, range=(0.0, PROB_HI))
    q = np.quantile(probs, np.linspace(0, 1, N_QUANTILES))
    return {
        "n": int(len(probs)),
        "prevalence": round(float(y.mean()), 4),
        "reliable": bool(len(probs) >= MIN_N),
        "prob": {
            "lo": 0.0, "hi": PROB_HI,
            "bins": [int(c) for c in counts],
            "q": [round(float(v), 5) for v in q],
        },
        # HbA1c takes 18 distinct values in this dataset, so store the exact
        # PMF rather than a histogram -- no binning error in the percentile.
        "hba1c": {
            "values": [float(v) for v in levels],
            "counts": [int((hba1c == v).sum()) for v in levels],
        },
    }


def main() -> None:
    df, _ = load_analysis()
    X, y = get_xy(df, "screening")
    model = joblib.load(C.MODELS_DIR / "screening_model.pkl")
    probs = model.predict_proba(X)[:, 1]

    hba1c = df["HbA1c_level"].to_numpy()
    levels = np.sort(df["HbA1c_level"].unique())
    gender = df["gender"].to_numpy()
    yv = y.to_numpy()

    groups = {"All": _group(probs, hba1c, yv, levels)}
    for g in sorted(set(gender)):
        m = gender == g
        groups[str(g)] = _group(probs[m], hba1c[m], yv[m], levels)

    payload = {
        "schema": 1,
        "n_total": int(len(df)),
        "min_n": MIN_N,
        "source": "analysis cohort (cleaned), scored with screening_model.pkl",
        "groups": groups,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    print(f"[web] {OUT.relative_to(ROOT)}  {OUT.stat().st_size/1024:.0f} KB")
    for name, g in groups.items():
        flag = "" if g["reliable"] else f"  <- n < {MIN_N}, not reportable"
        print(f"       {name:7s} n={g['n']:6,d}  prevalence={g['prevalence']:.3f}{flag}")


if __name__ == "__main__":
    main()
