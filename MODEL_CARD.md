# Model card — SUGAR screening model

This card covers the model trained on the synthetic Kaggle data. The two models in the web app have [their own card](docs/model_card_app.md).

Structured against **TRIPOD+AI** (Collins et al., *BMJ* 2024;385:e078378), the reporting standard for clinical prediction models developed with machine learning. Items that cannot be satisfied are marked **not satisfied** rather than omitted.

> **This model must not be used clinically.** It is trained on a synthetic dataset with a demonstrably artificial label ([FINDINGS.md](FINDINGS.md)) and has never been validated on real patients.

---

## 1. Title and abstract

**Model.** SUGAR screening model — a LightGBM classifier estimating the probability of a diabetes label from six non-laboratory variables.

**Purpose.** Methodological demonstration. It exists to show what performance remains after removing two label-defining columns from a benchmark that reports 0.98 AUC with them.

**Version.** 2.0.0 · **Reproduced.** `make all` · **Licence.** MIT

---

## 2. Background and objectives

| Item | |
|---|---|
| Clinical problem addressed | Identifying individuals warranting a confirmatory HbA1c test, from information available before any blood draw |
| Why a model | The comparator is the ADA/CDC paper risk questionnaire; the question is whether a learned model on the same inputs improves on it |
| Intended users | None clinically. Researchers and practitioners studying label leakage and low-prevalence evaluation |
| Intended setting | None clinically. Educational and methodological |
| Existing models | Reduced 4-of-7-item ADA Prediabetes Risk Test, implemented in [`sugar.clinical`](src/sugar/clinical.py) and reported alongside every result |

---

## 3. Data

| Item | |
|---|---|
| Source | [Kaggle `iammustafatz/diabetes-prediction-dataset`](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset), 100,000 rows |
| Provenance | **Unknown and undocumented.** No collection protocol, geography, date range, or consent basis is published |
| Nature | **Synthetic.** Labels follow a deterministic rule over two columns (see §11) |
| Study design | Cross-sectional; no temporal component, so no temporal validation is possible |
| Eligibility applied | Age ≥ 18; BMI in [12, 70]; exact duplicates removed |
| Participants after cleaning | 79,427 (from 100,000) |
| Missing data | No explicit missingness. **However** `bmi == 27.32` in 25.5% of rows is the dataset mean published as observed data — undeclared imputation with no indicator |
| Outcome definition | Binary `diabetes` column. **Definition unknown**; not reproducible from ADA criteria (those give 11% precision on this data) |
| Outcome ascertainment | Unknown. Not blinded to predictors — the outcome is a function of two predictors |
| Prevalence | 8.5% raw; 10.6% after excluding children |

### Predictors

| Predictor | Type | In screening model | Note |
|---|---|---|---|
| `age` | continuous | yes | Range 0.08–80 raw; restricted to ≥ 18 |
| `gender` | categorical (3) | yes | `Other` n=18 raw, n=5 in test |
| `bmi` | continuous | yes | 25.5% are the imputed sentinel value |
| `hypertension` | binary | yes | |
| `heart_disease` | binary | yes | |
| `smoking_history` | categorical (6) | yes | 36% `No Info` |
| `HbA1c_level` | 18 discrete values | **excluded** | Diagnostic criterion — determines 41.8% of labels |
| `blood_glucose_level` | 18 discrete values | **excluded** | Diagnostic criterion — determines 38.5% of labels |

The two exclusions are the central design decision. Including them yields 0.98 AUC that reflects label leakage, not prediction.

---

## 4. Analytical methods

| Item | |
|---|---|
| Split | 64 / 16 / 20 train / validation / test, stratified on outcome, random |
| Selection discipline | Model family and settings fixed in advance; decision threshold chosen on **validation**. The test set is used only for reporting |
| Preprocessing | Median imputation + standardisation (numeric); mode imputation + one-hot (categorical). Fit **inside** the pipeline, so statistics never cross folds |
| Algorithm | LightGBM, 300 trees, learning rate 0.05, defaults otherwise |
| Class imbalance | **No resampling.** Handled by threshold selection instead. SMOTE and class weights were both tested and rejected on calibration grounds (§6) |
| Randomness | 5 seeds; all metrics reported as mean ± SD |
| Explainability | TreeSHAP, one-hot columns summed back to source variables |

### Operating point

Chosen on validation as the highest threshold achieving ≥ 85% recall, giving **p ≥ 0.071**.

**Rationale.** A screening tool exists to rule out. A false positive costs one confirmatory HbA1c test; a false negative costs years of undiagnosed disease. A cost-minimising alternative at 20:1 (p ≥ 0.051, 90% recall) is also reported. The default 0.5 is documented as unusable — it recovers 7% of cases.

---

## 5. Participants

| | Train | Validation | Test |
|---|---|---|---|
| n | 50,832 | 12,709 | 15,886 |
| Positives | 5,370 | 1,342 | 1,678 |
| Prevalence | 10.6% | 10.6% | 10.6% |

---

## 6. Model performance

### Discrimination and calibration (held-out test set)

| Metric | Value | Note |
|---|---|---|
| ROC AUC | **0.797** (95% CI 0.786–0.807) | Flattering at this prevalence |
| PR-AUC | **0.324** (95% CI 0.303–0.347) | Primary metric; no-skill floor is 0.106 |
| Majority-class accuracy floor | 0.915 | Any accuracy below this is worse than no model |
| Brier score | 0.082 | |
| Expected calibration error | **0.006** | Well calibrated |

### At the adopted threshold (p ≥ 0.071)

| | Value |
|---|---|
| Sensitivity (recall) | 0.84 |
| Specificity | 0.59 |
| Precision (PPV) | 0.20 |
| Negative predictive value | 0.97 |
| Flag rate | 45.5% of patients |
| Cases missed | 264 of 1,678 |

The 45.5% flag rate is the honest cost of 84% sensitivity at this discrimination. A deployment would need to accept referring nearly half the population for confirmatory testing.

### Comparison with the published instrument

| | ROC AUC | PR-AUC |
|---|---|---|
| SUGAR screening model | 0.797 | 0.322 |
| Reduced ADA questionnaire | 0.779 | 0.260 |

+0.018 ROC AUC, +0.062 PR-AUC (24% relative). Real, but modest — reported as such.

### Clinical utility

Decision curve analysis (Vickers & Elkin 2006): net benefit exceeds both *screen everyone* and *screen nobody* for threshold probabilities between 1% and 49%. The adopted operating point is inside that range.

### Resampling comparison

| | PR-AUC | Brier | ECE |
|---|---|---|---|
| No resampling (adopted) | 0.322 | **0.082** | **0.006** |
| Class weights | **0.325** | 0.178 | 0.263 |
| SMOTE | 0.280 | 0.115 | 0.145 |

Class weights give the best ranking by a negligible margin (+0.003 PR-AUC) but the
worst calibration of the three (ECE 0.263). SMOTE is worse on both. Because the
intended use displays a probability, calibration decides: no resampling, with the
operating point set by threshold instead. v1 of this project used SMOTE throughout.

### Uncertainty

Bootstrap 95% CIs, 2,000 resamples of the test set:

| | Point | 95% CI |
|---|---|---|
| ROC AUC | 0.797 | [0.786, 0.807] |
| PR-AUC | 0.324 | [0.303, 0.347] |
| ADA PR-AUC | 0.260 | [0.244, 0.277] |

The model and ADA PR-AUC intervals do not overlap.

---

## 7. Fairness and subgroup performance

| Subgroup | n | ROC AUC | Recall |
|---|---|---|---|
| Overall | 15,886 | 0.797 | 0.84 |
| Female | 9,679 | 0.813 | 0.83 |
| Male | 6,202 | 0.768 | 0.86 |
| `gender = Other` | 5 | **not estimable** | — |
| Age 18–34 | 4,138 | 0.702 | 0.28 |
| Age 35–49 | 4,044 | 0.723 | 0.54 |
| Age 50–64 | 4,216 | 0.715 | 0.86 |
| Age 65+ | 3,488 | 0.676 | 0.97 |

**Three fairness concerns, stated plainly.**

1. **Within-stratum performance is much worse than overall.** Every age band scores 0.68–0.72 against an overall 0.797. The aggregate is inflated by between-band separation: the model is substantially an age detector (age carries 46% of SHAP attribution). Deployed within one age group it would underperform its headline.
2. **Recall varies from 0.28 to 0.97 across age bands** at a single global threshold. Young patients are systematically under-flagged. An age-stratified threshold would be required for equitable sensitivity.
3. **`gender = "Other"` cannot be evaluated** — 18 rows in the full dataset, 5 in test. The model emits predictions for this group that no evidence supports. Reported, not suppressed.

No race, ethnicity, or socioeconomic variables exist in the dataset, so those axes are **entirely unexamined**.

---

## 8. Intended use and limitations

**In scope:** methodological illustration of label leakage; teaching material on PR-AUC, calibration, threshold selection and decision curves at low prevalence; a reference implementation of a reusable leakage audit.

**Out of scope:** any clinical, diagnostic, screening, triage, insurance, or employment use. Any inference about real diabetes epidemiology. Any use for `gender = "Other"`, or for anyone under 18.

**Principal limitations**

1. **The training data is synthetic** with an artificial label rule. This is the binding limitation; nothing else can be fixed while it holds.
2. **No external validation.** No temporal, geographic, or independent-cohort test exists.
3. **The comparator is reduced.** Three of seven ADA items are absent and scored zero, biasing it downward. It is a relative benchmark only.
4. **A quarter of BMI values are undeclared imputation** and are modelled as if measured.
5. **`smoking_history` is 36% `No Info`**, treated as a category rather than as missingness.
6. **Aggregate performance is age-driven** (§7) and overstates within-stratum utility.
7. **No prospective evaluation**, no clinician-in-the-loop study, no assessment of how a displayed probability changes behaviour.

---

## 9. Maintenance

| | |
|---|---|
| Retraining | None planned; the dataset is static and synthetic |
| Monitoring | Not applicable — not deployed for clinical use |
| Regression protection | The test suite runs in CI, including the serving-contract suite that catches the v1 encoding bug |
| Reproducibility | `make all` regenerates every artifact from the raw CSV; CI runs the tests on Python 3.12 but does not rerun the full pipeline |

---

## 10. Ethical and regulatory considerations

No ethics approval was sought or required: the data is public and synthetic, with no human subjects. **No regulatory clearance exists.** Deployed as a clinical decision support tool this would likely be regulated software (FDA SaMD, EU MDR) and would need clinical validation, quality-management documentation, and post-market surveillance — none of which apply to a methodological demonstration.

The demo application carries a non-diagnostic disclaimer, presents the leakage finding before any prediction interface, and reports its own subgroup limitations.

---

## 11. The leakage finding

Summarised here because TRIPOD+AI requires outcome definition to be stated, and here it cannot be.

`HbA1c_level` and `blood_glucose_level` each take 18 distinct values. Below one cut-point the outcome is 0% across every value; above another it is 100%. A four-line rule reproduces **64.2%** of all labels exactly and captures **66.9%** of positives, and on the same held-out rows it matches a tuned LightGBM: accuracy 0.9723 vs 0.9714, F1 0.8053 vs 0.8077. Real ADA criteria applied to the same data give 11% precision, so the generator's thresholds are invented.

Full evidence: **[FINDINGS.md](FINDINGS.md)**. Assertions: [`tests/test_audit.py`](tests/test_audit.py).

---

*Maintainer: [Piyus Mohanty](https://www.linkedin.com/in/piyus-mohanty/) · Last updated 2026-08-29 · TRIPOD+AI (BMJ 2024;385:e078378)*
