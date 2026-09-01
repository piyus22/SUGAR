"""Export the screening pipeline to plain JSON so it can be scored in a browser.

The static site has no Python at runtime. Everything the model needs -- the
imputation medians, the scaler statistics, the one-hot category lists and the
LightGBM tree ensemble -- is a finite set of numbers, so it can be serialised
and walked in JavaScript instead.

Parity with the Python pipeline is asserted by tests/test_web_parity.py; this
script only writes the artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sugar import config as C  # noqa: E402

SITE = ROOT / "site"
MODELS = {"screening_model.pkl": "model.json", "leaky_model.pkl": "model_full.json"}


def _node(n: dict) -> dict:
    """Compact one LightGBM tree node. Leaves become floats, splits stay dicts."""
    if "leaf_value" in n:
        return {"v": float(n["leaf_value"])}
    return {
        "f": int(n["split_feature"]),
        "t": float(n["threshold"]),
        "d": n.get("decision_type", "<="),
        "dl": bool(n.get("default_left", True)),
        "l": _node(n["left_child"]),
        "r": _node(n["right_child"]),
    }


def export(pkl_name: str, out_name: str) -> None:
    model = joblib.load(C.MODELS_DIR / pkl_name)
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]

    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])
    num, cat = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    ohe = cat.named_steps["onehot"]

    dumped = clf.booster_.dump_model()
    trees = [_node(t["tree_structure"]) for t in dumped["tree_info"]]

    payload = {
        "schema": 1,
        "source": pkl_name,
        "n_features": int(clf.booster_.num_feature()),
        # Column order out of the ColumnTransformer: numeric block, then the
        # one-hot block in category order. This IS the model's input order.
        "numeric": {
            "cols": num_cols,
            "impute_median": [float(v) for v in num.named_steps["impute"].statistics_],
            "mean": [float(v) for v in num.named_steps["scale"].mean_],
            "scale": [float(v) for v in num.named_steps["scale"].scale_],
        },
        "categorical": {
            "cols": cat_cols,
            "impute_most_frequent": [str(v) for v in cat.named_steps["impute"].statistics_],
            "categories": [[str(c) for c in arr] for arr in ohe.categories_],
        },
        "trees": trees,
        # LightGBM's binary objective carries a sigmoid coefficient; read it
        # rather than assuming 1.0.
        "sigmoid": float(
            next((p.split(":")[1] for p in dumped["objective"].split() if p.startswith("sigmoid:")), 1.0)
        ),
        "objective": dumped["objective"],
    }

    out = SITE / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[web] {out.relative_to(ROOT)}  {out.stat().st_size/1e6:.2f} MB  "
          f"{len(trees)} trees, {payload['n_features']} features  <- {pkl_name}")


def main() -> None:
    for pkl_name, out_name in MODELS.items():
        export(pkl_name, out_name)


if __name__ == "__main__":
    main()
