"""SUGAR — an interactive demonstration of label leakage in a clinical benchmark.

The app is deliberately not a risk calculator. Its job is to let a visitor watch
the headline AUC collapse when the two label-defining columns are removed, and to
show what an honest screening model looks like afterwards.

All prediction logic lives in sugar.serving and is unit-tested; this file is UI only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sugar import config as C          # noqa: E402
from sugar.serving import (            # noqa: E402
    GENDER_CHOICES, SMOKING_CHOICES, Patient, predict_risk,
    sensitivity_to_inputs, validate_against_model,
)

st.set_page_config(page_title="SUGAR — leakage audit", page_icon="🩺", layout="wide")


@st.cache_resource
def load_model():
    """Load the served model, training it on demand if the artifact is absent.

    Streamlit Cloud clones the repository and cannot run `make all`, so the
    screening model is tracked in git. The fallback exists so a fresh clone, a
    different host, or a stale checkout still yields a working app instead of an
    error page — training on 79k rows takes a few seconds and is cached.
    """
    path = C.MODELS_DIR / "screening_model.pkl"
    model = None
    reason = "Model artifact not found"

    if path.exists():
        try:
            model = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - any unpickling failure is recoverable
            # A pickle is only portable across matching library versions. On a
            # host whose numpy/scikit-learn/LightGBM differ from the build
            # machine, joblib.load raises and — before this guard — took the
            # whole app down with an unhandled exception at import time, which
            # renders as a blank platform error page with no traceback of ours.
            # Retraining is deterministic (seeded) and takes a few seconds, so
            # degrading to it always beats failing to boot.
            model = None
            reason = f"Model artifact unreadable on this host ({type(exc).__name__})"

    if model is None:
        with st.spinner(f"{reason} — training it now (one-off, ~10s)…"):
            from sugar.data import load_analysis
            from sugar.features import get_xy
            from sugar.models import build_model, make_split

            df, _ = load_analysis()
            X, y = get_xy(df, "screening")
            split = make_split(X, y)
            model = build_model(list(X.columns))
            model.fit(split.X_train, split.y_train)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, path)
            except OSError:
                pass  # read-only filesystem: keep the in-memory model anyway

    # Turn a silent encoding mismatch into a startup crash. This is the check
    # that the v1 app lacked, which let gender and smoking silently drop out.
    validate_against_model(model)
    return model


@st.cache_data
def load_artifacts():
    comp = pd.read_csv(C.TABLES_DIR / "model_comparison.csv")
    audit = json.loads((C.TABLES_DIR / "audit_summary.json").read_text())
    clin = json.loads((C.TABLES_DIR / "clinical_evaluation.json").read_text())
    return comp, audit, clin


try:
    model = load_model()
    comp, audit, clin = load_artifacts()
except FileNotFoundError:
    st.error("Artifacts missing. Run `make all` first to build the models and tables.")
    st.stop()

THRESHOLD = clin["threshold"]

# --------------------------------------------------------------------------- #
st.title("SUGAR — auditing a diabetes benchmark")
st.markdown(
    "**This is not a diagnostic tool.** It is a worked example of *label leakage*: "
    "how a machine-learning model can score 0.98 AUC on a medical dataset by reading "
    "columns that define the outcome it is predicting."
)

tab_leak, tab_model, tab_predict = st.tabs(
    ["1 · The leak", "2 · The honest model", "3 · Try the model"]
)

# --------------------------------------------------------------------------- #
with tab_leak:
    j = audit["joint_determinism"]
    q = audit["data_quality"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Labels fixed by two columns", f"{j['frac_determined']:.0%}",
              help="A four-line rule reproduces them exactly — no model involved.")
    c2.metric("Positive cases captured by that rule", f"{j['frac_positives_determined']:.0%}")
    c3.metric("Distinct HbA1c values in 100,000 patients", q["hba1c_distinct"],
              help="A real assay yields a continuous distribution, not 18 values.")

    st.markdown(
        f"""
Two columns — `HbA1c_level` and `blood_glucose_level` — are the clinical criteria used to
*diagnose* diabetes. In this dataset they do not merely correlate with the label; over most
of their range they **are** the label:

- `HbA1c ≥ 6.8` → **100%** diabetic, across all {q['hba1c_distinct']} distinct values present
- `HbA1c ≤ 5.0` → **0%** diabetic
- `glucose ≥ 220` → **100%** diabetic; `glucose ≤ 100` → **0%**

There is no transition band. That is the signature of a generated label. A correlation matrix
misses it entirely: HbA1c correlates only **{[r for r in json.loads(pd.read_csv(C.TABLES_DIR / 'audit_feature_leakage.csv').to_json(orient='records')) if r['feature'] == 'HbA1c_level'][0]['correlation']:.2f}**
with the outcome, which reads as "medically sensible" — while determining
{q['hba1c_distinct'] and ''}**42%** of rows outright.
        """
    )
    st.image(str(C.FIGURES_DIR / "01_leakage_step_function.png"), use_container_width=True)
    st.image(str(C.FIGURES_DIR / "02_determinism_share.png"), use_container_width=True)

    with st.expander("Other fingerprints of a synthetic dataset"):
        st.markdown(
            f"""
| Finding | Count |
|---|---|
| Exact duplicate rows (would straddle train/test) | {q['n_exact_duplicates']:,} |
| Identical patients with *contradictory* labels | {audit['cleaning']['n_contradictory_duplicates']:,} |
| `bmi` exactly {q['bmi_sentinel_value']} — the author's mean imputation, published as data | {q['n_bmi_sentinel']:,} ({q['frac_bmi_sentinel']:.1%}) |
| Patients under 18 in a type-2 diabetes cohort | {q['n_under_18']:,} |
| Youngest "patient" | {q['min_age']} years |
| `gender = "Other"` | {q['n_gender_other']} |
| `glucose = 158` → 0% diabetic, while 155 and 159 → ~8% | generator artifact |

Applying the *real* ADA diagnostic criteria (HbA1c ≥ 6.5 or glucose ≥ 126) to this data gives
{audit['ada_criteria_check']['ada_rule_precision']:.0%} precision — the generator did not use
clinical thresholds. It invented its own.
            """
        )

# --------------------------------------------------------------------------- #
with tab_model:
    show = comp.set_index("variant")
    c1, c2, c3 = st.columns(3)
    c1.metric("Published model (all features)", f"{show.loc['v1_leaky_raw','roc_auc']:.3f} AUC",
              help="Reproduces the original repo's headline number.")
    c2.metric("Screening model (no lab criteria)", f"{show.loc['v3_screening','roc_auc']:.3f} AUC",
              delta=f"{show.loc['v3_screening','roc_auc'] - show.loc['v1_leaky_raw','roc_auc']:.3f}")
    c3.metric("PR-AUC, the metric that matters", f"{show.loc['v3_screening','pr_auc']:.3f}",
              delta=f"{show.loc['v3_screening','pr_auc'] - show.loc['v1_leaky_raw','pr_auc']:.3f}",
              help=f"At {show.loc['v3_screening','prevalence']:.0%} prevalence, PR-AUC is far more "
                   "informative than ROC AUC.")

    st.markdown(
        "Removing the two diagnostic columns is the whole experiment. ROC AUC falls from 0.98 to "
        "0.80, which looks survivable — but PR-AUC falls from 0.88 to 0.32, from strong to barely "
        "above the no-skill floor. **The defensible model is the second one.**"
    )
    st.image(str(C.FIGURES_DIR / "03_performance_cliff.png"), use_container_width=True)

    st.subheader("Where the models look")
    st.image(str(C.FIGURES_DIR / "08_shap_attribution.png"), use_container_width=True)

    st.subheader("Are the probabilities honest?")
    cal = clin["calibration"]
    a, b = st.columns([1, 2])
    a.metric("Calibration error, no resampling", f"{cal['plain_ece']:.3f}")
    a.metric("Calibration error, with SMOTE", f"{cal['smote_ece']:.3f}",
             delta=f"{cal['smote_ece'] - cal['plain_ece']:+.3f}", delta_color="inverse")
    b.image(str(C.FIGURES_DIR / "04_calibration.png"), use_container_width=True)

    st.subheader("Where should the threshold sit?")
    st.image(str(C.FIGURES_DIR / "05_threshold.png"), use_container_width=True)
    st.image(str(C.FIGURES_DIR / "06_decision_curve.png"), use_container_width=True)

    st.subheader("Does it work equally well for everyone?")
    st.image(str(C.FIGURES_DIR / "07_subgroups.png"), use_container_width=True)

# --------------------------------------------------------------------------- #
with tab_predict:
    st.markdown(
        f"The screening model, at its frozen operating point of **p ≥ {THRESHOLD:.3f}** "
        "(chosen on validation data, never on the test set). It sees no laboratory values."
    )
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Age", 18, 90, 55)
            gender = st.selectbox("Sex", list(GENDER_CHOICES))
        with c2:
            bmi = st.slider("BMI", 15.0, 55.0, 31.0, 0.1)
            smoking = st.selectbox("Smoking history", list(SMOKING_CHOICES))
        with c3:
            htn = st.checkbox("Hypertension")
            chd = st.checkbox("Heart disease")
        go = st.form_submit_button("Estimate risk")

    if go:
        patient = Patient(age=age, gender=gender, bmi=bmi, hypertension=htn,
                          heart_disease=chd, smoking_history=smoking)
        r = predict_risk(model, patient, THRESHOLD)

        a, b = st.columns([1, 2])
        a.metric("Estimated probability of diabetes", f"{r['probability']:.1%}")
        if r["flagged"]:
            a.warning(f"Above the screening threshold ({THRESHOLD:.1%}) — "
                      "a confirmatory HbA1c test would be indicated.")
        else:
            a.success(f"Below the screening threshold ({THRESHOLD:.1%}).")
        a.caption(
            f"At this threshold the model finds "
            f"{clin['operating_points'][clin['chosen']]['test_recall']:.0%} of true cases "
            f"and {clin['operating_points'][clin['chosen']]['test_precision']:.0%} of its "
            "flags are real. Both numbers are from a held-out test set."
        )

        sens = sensitivity_to_inputs(model, patient)
        b.markdown("**How the estimate moves if one input changes**")
        b.dataframe(
            sens.pivot_table(index="field", values="delta_vs_current",
                             aggfunc=["min", "max"]).round(4),
            use_container_width=True,
        )
        b.caption(
            "Every field has a non-zero range. A field showing zero movement would mean the "
            "model is silently ignoring it — the failure mode that shipped in v1 of this app."
        )

    st.divider()
    st.caption(
        "Trained on a synthetic public dataset. Not validated on real patients, not a medical "
        "device, and not for clinical use. See the model card in the repository for the full "
        "list of limitations."
    )
