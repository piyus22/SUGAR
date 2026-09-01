"""Render the static site from the same tables and figures `make all` produces.

The page hard-codes no results. Every number below is read out of
reports/tables/ at build time, so the site cannot drift from the analysis --
the same guarantee the Streamlit app had, without needing a Python runtime to
serve it.

Usage:  python scripts/build_site.py     (after: python scripts/export_web_model.py)
"""
from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sugar import config as C  # noqa: E402

SITE = ROOT / "site"
ASSETS = SITE / "assets"

FIGURES = [
    ("01_leakage_step_function.png",
     "P(diabetes) against each diagnostic column. Not a gradient — a step."),
    ("02_determinism_share.png",
     "Share of rows whose label is fixed outright by each column, alone and combined."),
    ("03_performance_cliff.png",
     "The same model, with and without the two diagnostic columns."),
    ("08_shap_attribution.png",
     "Where each model looks. The leaky model reads the label; the screening model reads the patient."),
    ("04_calibration.png",
     "Predicted against observed risk. SMOTE buys recall and destroys calibration."),
    ("05_threshold.png",
     "Precision, recall and cost across the threshold range. Chosen on validation only."),
    ("06_decision_curve.png",
     "Net benefit against treat-all and treat-none — is acting on this model better than the default policy?"),
    ("07_subgroups.png",
     "Performance within strata. Overall AUC overstates what holds inside any one age band."),
]


def _fmt(n, digits=0):
    return f"{n:,.{digits}f}"


def build_context() -> dict[str, str]:
    audit = json.loads((C.TABLES_DIR / "audit_summary.json").read_text())
    clin = json.loads((C.TABLES_DIR / "clinical_evaluation.json").read_text())
    comp = pd.read_csv(C.TABLES_DIR / "model_comparison.csv").set_index("variant")
    leak = pd.read_csv(C.TABLES_DIR / "audit_feature_leakage.csv").set_index("feature")

    j, q, cl = audit["joint_determinism"], audit["data_quality"], audit["cleaning"]
    op = clin["operating_points"][clin["chosen"]]
    ci = clin["bootstrap_ci"]
    hba1c, glu = leak.loc["HbA1c_level"], leak.loc["blood_glucose_level"]

    def ci_str(key):
        d = ci[key]
        return f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"

    return {
        # --- the leak ---
        "FRAC_DETERMINED": f"{j['frac_determined']:.0%}",
        "FRAC_POS_DETERMINED": f"{j['frac_positives_determined']:.0%}",
        "N_DETERMINED": _fmt(j["n_determined"]),
        "N_AMBIGUOUS": _fmt(j["n_ambiguous"]),
        "AMBIG_PREV": f"{j['ambiguous_prevalence']:.1%}",
        "FRAC_AMBIGUOUS": f"{1 - j['frac_determined']:.0%}",
        "HBA1C_DISTINCT": str(q["hba1c_distinct"]),
        # Only the values at or above the cut-point are pure, not all 18.
        "HBA1C_PURE_POS_N": str(len(ast.literal_eval(hba1c["pure_positive_values"]))),
        "HBA1C_PURE_NEG_N": str(len(ast.literal_eval(hba1c["pure_negative_values"]))),
        "HBA1C_CORR": f"{hba1c['correlation']:.2f}",
        "HBA1C_FRAC_ROWS": f"{hba1c['frac_rows_determined']:.0%}",
        "GLU_CORR": f"{glu['correlation']:.2f}",
        "GLU_FRAC_ROWS": f"{glu['frac_rows_determined']:.0%}",
        "ADA_PRECISION": f"{audit['ada_criteria_check']['ada_rule_precision']:.0%}",
        # --- data quality ---
        "N_RAW": _fmt(q["n_raw"]),
        "N_FINAL": _fmt(cl["n_final"]),
        "N_DUPES": _fmt(q["n_exact_duplicates"]),
        "N_CONTRA": _fmt(q["n_contradictory_duplicates"]),
        "N_UNDER_18": _fmt(q["n_under_18"]),
        "MIN_AGE": str(q["min_age"]),
        "BMI_SENTINEL": str(q["bmi_sentinel_value"]),
        "N_BMI_SENTINEL": _fmt(q["n_bmi_sentinel"]),
        "FRAC_BMI_SENTINEL": f"{q['frac_bmi_sentinel']:.1%}",
        "N_GENDER_OTHER": str(q["n_gender_other"]),
        # --- models ---
        "V1_ROC": f"{comp.loc['v1_leaky_raw','roc_auc']:.3f}",
        "V1_PR": f"{comp.loc['v1_leaky_raw','pr_auc']:.3f}",
        "V3_ROC": f"{comp.loc['v3_screening','roc_auc']:.3f}",
        "V3_PR": f"{comp.loc['v3_screening','pr_auc']:.3f}",
        "D_ROC": f"{comp.loc['v3_screening','roc_auc'] - comp.loc['v1_leaky_raw','roc_auc']:+.3f}",
        "D_PR": f"{comp.loc['v3_screening','pr_auc'] - comp.loc['v1_leaky_raw','pr_auc']:+.3f}",
        "PREVALENCE": f"{comp.loc['v3_screening','prevalence']:.1%}",
        # --- clinical ---
        "THRESHOLD": f"{clin['threshold']:.3f}",
        "THRESHOLD_PCT": f"{clin['threshold']:.1%}",
        "TEST_RECALL": f"{op['test_recall']:.0%}",
        "TEST_PRECISION": f"{op['test_precision']:.0%}",
        "PLAIN_ECE": f"{clin['calibration']['plain_ece']:.3f}",
        "SMOTE_ECE": f"{clin['calibration']['smote_ece']:.3f}",
        "SCR_PR_CI": ci_str("screening model|pr_auc"),
        "ADA_PR_CI": ci_str("ADA questionnaire|pr_auc"),
        "MODEL_MB": f"{(SITE / 'model.json').stat().st_size / 1e6:.2f}",
    }


def main() -> None:
    if not (SITE / "model.json").exists():
        raise SystemExit("site/model.json missing — run scripts/export_web_model.py first")

    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, _ in FIGURES:
        shutil.copy2(C.FIGURES_DIR / name, ASSETS / name)
    logo = ROOT / "app" / "assets" / "logo.jpeg"
    if logo.exists():
        shutil.copy2(logo, ASSETS / "logo.jpeg")

    ctx = build_context()
    ctx["FIGURE_BLOCKS"] = ""  # figures are placed inline in the template

    html = (SITE / "template.html").read_text(encoding="utf-8")
    missing = []
    for key, val in ctx.items():
        html = html.replace("{{" + key + "}}", val)
    import re
    leftover = sorted(set(re.findall(r"\{\{([A-Z_0-9]+)\}\}", html)))
    if leftover:
        raise SystemExit(f"template has unfilled tokens: {leftover}")

    (SITE / "index.html").write_text(html, encoding="utf-8")
    kb = (SITE / "index.html").stat().st_size / 1024
    print(f"[site] site/index.html  {kb:.0f} KB   ({len(ctx)} values substituted)")
    print(f"[site] site/assets/     {len(FIGURES)} figures")
    print(f"[site] site/model.json  {ctx['MODEL_MB']} MB")


if __name__ == "__main__":
    main()
