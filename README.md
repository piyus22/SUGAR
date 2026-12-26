# SUGAR — auditing a diabetes benchmark

**A widely used medical ML benchmark reports 0.98 AUC. A four-line `if` statement matches it, and edges it on accuracy. This repository proves that, removes the leak, and shows the honest model still outperforms a published clinical risk instrument with non-overlapping confidence intervals.**

[![CI](https://github.com/piyus22/SUGAR/actions/workflows/ci.yml/badge.svg)](https://github.com/piyus22/SUGAR/actions/workflows/ci.yml)

```bash
pip install -r requirements.txt && pip install -e .
make all          # reproduces every audit number and figure below from the raw CSV
```

### Headline results

| | |
|---|---|
| **The leak** | 64.2% of labels are fixed exactly by a rule over two columns. On the *same* 20,000 held-out rows that rule matches a tuned LightGBM: **accuracy 0.9723 vs 0.9714**, F1 0.8053 vs 0.8077 |
| **Why it was missed** | The leaking column correlates just **0.40** with the outcome. A correlation matrix structurally cannot detect this — the leak lives in the tails, and trees partition rather than average |
| **The cost of removing it** | ROC AUC 0.978 → 0.797. PR-AUC **0.881 → 0.322** — the metric that matters at 10.6% prevalence falls to just above the no-skill floor |
| **What survives** | The leakage-free model still beats the published ADA risk questionnaire on identical inputs: **PR-AUC 0.324 [0.303, 0.347] vs 0.260 [0.244, 0.277]**. The intervals do not overlap |

**So the result is not only that the dataset is broken.** It is that the dataset is
broken *and* the honest model still beats a published clinical instrument, with
statistical support. A negative finding and a positive result, and the second one is
what was actually built.

---

## The finding

The [Kaggle diabetes-prediction dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) (100,000 patients) contains `HbA1c_level` and `blood_glucose_level` — the two laboratory criteria used to *diagnose* diabetes. Over most of their range they do not correlate with the outcome; they **are** the outcome.

![Label is a step function of two lab values](reports/figures/01_leakage_step_function.png)

Each column takes only 18 distinct values. Below a cut-point, 0% of patients are diabetic. Above another, 100% are. No transition band exists between them.

![64% of the benchmark needs no model](reports/figures/02_determinism_share.png)

Both scored on the **same 20,000-row held-out test set**:

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Tuned LightGBM (SMOTE, 30-iteration randomised search) | 0.9714 | 0.945 | 0.705 | **0.8077** |
| Fixed-setting LightGBM (SMOTE) | 0.9707 | 0.933 | 0.706 | 0.8038 |
| `if HbA1c >= 6.8 or glucose >= 220: return 1` | **0.9723** | **1.000** | 0.674 | 0.8053 |

**The rule edges the tuned model on accuracy (+0.0009) and trails it on F1 (-0.0023)**,
with perfect precision. It beats the fixed-setting model on both. These gaps are small:
the finding is that a rule with no learning matches the model, not that it is clearly
better. An earlier version of this table labelled the fixed-setting model "tuned" and
claimed a win on both metrics; that was wrong. Full evidence in **[FINDINGS.md](FINDINGS.md)**.

### What zero machine learning already gets you

| Baseline | Accuracy | ROC AUC | PR-AUC | F1 |
|---|---|---|---|---|
| Predict "no diabetes" for everyone | **91.5%** | 0.500 | 0.085 | 0.000 |
| Best single threshold on HbA1c (≥ 6.8) | 95.4% | 0.839 | 0.569 | 0.629 |
| Two-column rule (HbA1c + glucose) | **97.2%** | — | — | **0.805** |
| Fixed-setting LightGBM, all features | 97.1% | 0.978 | 0.881 | 0.804 |

**Accuracy is never headlined in this repository, and this table is why.** The
do-nothing baseline is 91.5%, so any accuracy figure below that is worse than not
building a model at all. The two-column rule reaches 97.2% — *higher* than the
LightGBM's 97.1%, on the same rows.

### Why the usual leakage check misses it

`HbA1c` correlates just **0.40** with the outcome — unremarkable, and medically plausible. But correlation averages across a feature's range, while the leak lives in the tails, and a gradient-boosted tree finds a pure region on its first split.

So the audit asks a different question: *is there any band of this feature in which the outcome never varies?* That check is [`sugar.audit.leakage_audit`](src/sugar/audit.py), it is dataset-agnostic, and it is tested against both an injected synthetic leak and a clean control.

```python
from sugar.audit import leakage_audit
leakage_audit(df, target="diabetes")
```

| feature | correlation | frac_rows_determined | severity |
|---|---|---|---|
| HbA1c_level | 0.40 | 0.418 | **high** |
| blood_glucose_level | 0.42 | 0.385 | **high** |
| age | 0.26 | 0.000 | none |
| bmi | 0.21 | 0.000 | none |

---

## The honest model

Removing the two diagnostic columns leaves a genuine screening problem: *estimate diabetes risk from what you know before ordering a blood test.*

![Performance cliff](reports/figures/03_performance_cliff.png)

| Model | ROC AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| As published (all features, raw data) | 0.978 ± 0.001 | 0.881 ± 0.004 | 0.024 | 0.010 |
| All features, cleaned data | 0.973 ± 0.001 | 0.882 ± 0.005 | 0.029 | 0.006 |
| **Screening model — no diagnostic criteria** | **0.797 ± 0.005** | **0.322 ± 0.008** | **0.082** | **0.006** |
| Screening model + class weights | 0.796 ± 0.005 | 0.325 ± 0.008 | 0.178 | 0.263 |
| Screening model + SMOTE | 0.785 ± 0.005 | 0.280 ± 0.004 | 0.115 | 0.145 |
| Ambiguous cohort only, all features | 0.779 ± 0.004 | 0.273 ± 0.004 | 0.081 | 0.016 |
| Reduced ADA questionnaire (published instrument) | 0.779 | 0.260 | — | — |

Mean ± SD over 5 seeds, held-out test sets never used for model or threshold selection.

**Three things this table says that the headline number hid:**

1. **ROC AUC understates the damage.** It falls 0.18, which looks survivable. PR-AUC — the metric that matters at 11% prevalence — falls **0.56**, from strong to barely above the no-skill floor.
2. **The diagnostic columns carry no graded risk information.** On the ambiguous cohort, adding them back changes ROC AUC by 0.002. They contribute *only* through the deterministic partition.
3. **The learned model beats the published clinical questionnaire, modestly but real.** Against a reduced [ADA risk test](src/sugar/clinical.py) on identical inputs, with 2,000-resample bootstrap 95% CIs:

   | | ROC AUC | PR-AUC |
   |---|---|---|
   | Screening model | 0.797 [0.786, 0.807] | **0.324 [0.303, 0.347]** |
   | Reduced ADA questionnaire | 0.779 [0.769, 0.789] | **0.260 [0.244, 0.277]** |

   The PR-AUC intervals do not overlap, so the 24% relative gain is statistically supported rather than noise. That is the honest size of the contribution.

![SHAP attribution](reports/figures/08_shap_attribution.png)

The leaky model spends **83%** of its attributed importance on the two label-defining columns. Strip them and it redistributes onto age, BMI and comorbidity.

---

## Clinical evaluation

### The default threshold is unusable

![Threshold analysis](reports/figures/05_threshold.png)

| Operating point | Threshold | Precision | Recall | Cases missed (of 1,678) |
|---|---|---|---|---|
| Default 0.5 | 0.497 | 0.50 | **0.07** | **1,566** |
| Max F1 | 0.197 | 0.30 | 0.52 | 814 |
| **Adopted — 85% target recall** | **0.071** | **0.20** | **0.84** | **264** |
| Min expected cost (20:1) | 0.051 | 0.17 | 0.90 | 175 |

At `p ≥ 0.5` the model finds 112 of 1,678 cases. A screening instrument exists to *rule out*: a false positive costs one confirmatory HbA1c test, a false negative costs years of undiagnosed disease. The threshold is chosen on validation data and frozen before the test set is touched.

### SMOTE trades calibration for recall

![Calibration](reports/figures/04_calibration.png)

Three ways of handling the 10.6% class imbalance, same features, same data:

| Strategy | PR-AUC | Brier | ECE |
|---|---|---|---|
| **No resampling** (adopted) | 0.322 | **0.082** | **0.006** |
| Class weights | **0.325** | 0.178 | 0.263 |
| SMOTE | 0.280 | 0.115 | 0.145 |

Two separate conclusions, and they point in different directions:

- **For ranking**, class weights edge out doing nothing (0.325 vs 0.322) and SMOTE is clearly worst. This matches the usual advice that `scale_pos_weight` beats resampling for tree models.
- **For calibrated probabilities**, doing nothing wins overwhelmingly — ECE 0.006 against 0.263 for weights and 0.145 for SMOTE. Both rebalancing methods teach the model a base rate that does not exist, so both inflate every probability they emit.

Since this is a screening tool that would *display* a risk number, calibration decides it: **no resampling, and fix the operating point with a threshold instead**. That gets the sensitivity rebalancing was meant to buy without distorting the probability scale. The v1 pipeline used SMOTE throughout.

### Is acting on the model better than the default policy?

![Decision curve](reports/figures/06_decision_curve.png)

Decision curve analysis (Vickers & Elkin, *Med Decis Making* 2006;26:565–74) is the question accuracy cannot answer. The model's net benefit exceeds both *screen everyone* and *screen nobody* between **1% and 49%** threshold probability, and the adopted operating point sits inside that band.

### The model is largely an age detector

![Subgroups](reports/figures/07_subgroups.png)

| Subgroup | n | ROC AUC |
|---|---|---|
| Overall | 15,886 | **0.797** |
| Female / Male | 9,679 / 6,202 | 0.813 / 0.768 |
| Age 18–34 | 4,138 | 0.702 |
| Age 35–49 | 4,044 | 0.723 |
| Age 50–64 | 4,216 | 0.715 |
| Age 65+ | 3,488 | 0.676 |
| `gender = "Other"` | 5 | *too few to estimate* |

Overall AUC is 0.797, but **within every age band it falls to 0.68–0.72**. Most of the apparent discrimination comes from separating young patients from old ones, not sick from healthy — consistent with age taking 46% of SHAP attribution. A model deployed inside a single age stratum would perform substantially worse than the headline implies. This is Simpson's paradox in an evaluation metric, and it is invisible unless you stratify.

The 4.5-point sex gap and the n=5 subgroup are reported rather than suppressed. Hiding small groups is how bias stays invisible.

---

## A silent bug in v1, and the test that now prevents it

The previously deployed Streamlit app built its model input with integer-coded `gender` and `smoking_history`, then passed it to a pipeline whose `OneHotEncoder` was fitted on strings with `handle_unknown="ignore"`. Unknown categories encode to all-zeros, so **both variables silently dropped out of every prediction**:

```
gender=Female smoking=never    -> app returned 26.10%   correct: 28.24%
gender=Male   smoking=never    -> app returned 26.10%   correct: 34.16%   (8.1 pp error)
gender=Other  smoking=former   -> app returned 26.10%   correct: 25.48%
                                  ^^^^^^ identical for all nine combinations
```

No exception was raised. Nothing in the v1 repository could have caught it — the logic lived inside a UI callback with no test surface.

The fix is structural, not a patch: all serving logic moved to [`sugar.serving`](src/sugar/serving.py) as plain functions over plain data, with [`tests/test_serving.py`](tests/test_serving.py) asserting the invariant **"if a categorical input does not move the prediction, the encoding is broken."** Reintroducing the bug fails four tests. `validate_against_model()` also runs at app startup, so an unknown category becomes a crash instead of silence.

The general lesson: a serving path that cannot be unit-tested will eventually disagree with the training path, and `handle_unknown="ignore"` converts that disagreement into silence.

---

## Survival with diabetes: real people, real deaths

The benchmark above is synthetic and has no follow-up, so it cannot say what happens to
people. This part uses NHANES 1999-2018, a US health survey linked to death records:
**48,249 adults and 7,702 deaths**, followed to the end of 2019. "Undiagnosed" means
HbA1c of 6.5% or more in someone who had never been told they have diabetes.

![Kaplan-Meier curves](reports/figures/09_kaplan_meier.png)

| | No diabetes | Undiagnosed | Diagnosed |
|---|---|---|---|
| Alive at 10 years | 91.3% | 80.4% | 72.1% |
| Hazard ratio, unadjusted | 1 | 2.55 | 3.71 |
| **Hazard ratio, adjusted for age, sex and ethnicity** | 1 | **1.32 (1.15-1.51)** | **1.80 (1.68-1.92)** |

At any point in follow-up, an adult with diagnosed diabetes had about 1.8 times the death
rate of someone of the same age, sex and ethnicity without it. Most of the raw gap was
age. Adding smoking, education and income lowers it to 1.70, and adding weight, blood
pressure, cholesterol and heart disease to 1.57 ([figure](reports/figures/15_adjusted_hazard_ratios.png)).
These are associations, not proof of cause.

- **Checked against CDC.** The same code gives 14.9% total diabetes prevalence for 2013-2016;
  [CDC published 15.0%](https://www.cdc.gov/nchs/products/databriefs/db319.htm)
  ([table](reports/tables/population_cdc_check.csv)).
- **Missing data.** 15% of people lack at least one added risk factor, and they died more often
  (22% against 15%). Gaps are filled by multiple imputation; dropping those people
  instead moves the undiagnosed ratio from 1.22 to 1.31 ([table](reports/tables/adjusted_cox.csv)).
- **Survey design.** Estimates are weighted, and intervals account for clustered sampling.
  Hazard ratios match R's `survey` package to three decimals ([table](reports/tables/survival_r_check.csv)).
- **Assumptions.** The diabetes groups pass the proportional hazards test (p = 0.12); age and
  sex fail it. Stratifying by both fixes that and leaves the hazard ratios at 1.31 and 1.81.
  Splines, an accelerated failure time model and removing outliers do not change the
  conclusion ([figure](reports/figures/12_cox_diagnostics.png), [table](reports/tables/cox_sensitivity.csv)).
- **Competing risks.** Ten-year heart disease death is 2.0%, 5.6% and 8.4% across the groups
  ([figure](reports/figures/11_competing_causes.png)). The Fine-Gray ratio for diagnosed
  diabetes is 1.98 (1.72-2.29).
- **Framing.** Recasting this as yes/no classification and dropping people with short
  follow-up turns a 28% ten-year risk into 38%. Starting the clock at diagnosis without
  delayed entry turns 83% ten-year survival into 94% ([figure](reports/figures/13_framing_mistakes.png)).

```bash
make nhanes       # about 1.9 GB, no Kaggle account needed
make survival     # about 2 minutes
make population   # about 8 minutes
make survival-r   # optional; needs R with the survey package
```

The rules for who is included and what is compared are in the [protocol](docs/protocol_survival.md),
written after the analysis. Walkthroughs with exercises: [survival analysis](notebooks/04_survival_analysis.ipynb), then
[population and missing data](notebooks/05_population_and_missing_data.ipynb).

**Limits.** Everything was measured once, at the exam. Smoking comes from a blood marker, so
ex-smokers count as non-smokers. All censoring comes from the study
ending; deaths the record linkage missed count as alive. Diabetes status rests on one
HbA1c test. Causes of death are only heart disease or other here.

## Finding undiagnosed diabetes without a blood test

The same question as the screening model above, now on real people. Trained on NHANES
2007-2014 and tested on later years, using only questions and body measurements.

| ROC AUC (95% interval) | 2015-2018, all inputs | 2021-2023, inputs asked in both periods |
|---|---|---|
| ADA risk test | 0.748 (0.714-0.783) | 0.777 (0.744-0.817), 4 of 7 items |
| LightGBM, tuned | 0.770 (0.734-0.814) | 0.813 (0.771-0.851) |
| **Logistic regression** | **0.775 (0.740-0.819)** | **0.817 (0.771-0.856)** |

The gain over the ADA test is small but holds in both periods: 0.027 (0.009-0.049) and
0.041 (0.014-0.062). LightGBM did not beat logistic regression. With either tool, about 10
blood tests find one case ([calibration and decision curves](reports/figures/16_detection_calibration_benefit.png)).

Run `make detection` (about 1 minute) after `make nhanes`. Walkthrough:
[`notebooks/06_detecting_undiagnosed_diabetes.ipynb`](notebooks/06_detecting_undiagnosed_diabetes.ipynb).

## Predicting 10-year survival

Five models trained on exams from 1999-2004 and tested on 9,482 people examined in 2005-2008.
Settings were tuned by leaving out one survey cycle at a time.

| | C-index (95% interval) | AUC at 10 years | Integrated Brier score | Predicted / actual deaths |
|---|---|---|---|---|
| Age and sex only | 0.859 (0.845-0.873) | 0.876 | 0.0354 | 1.14 |
| **Penalised Cox** | **0.889 (0.875-0.901)** | 0.907 | 0.0335 | 1.11 |
| Random survival forest | 0.885 (0.874-0.897) | 0.903 | 0.0335 | 1.12 |
| Gradient boosting | 0.886 (0.874-0.900) | 0.904 | 0.0330 | 1.13 |
| Neural network (DeepSurv, in NumPy) | 0.890 (0.878-0.901) | 0.908 | 0.0335 | 1.13 |

The C-index takes two people, where one is known to have died first, and asks how often the
model gave that person the higher risk: 0.5 is a coin flip and 1 is perfect.

Machine learning did not rank people better than the Cox model. Every model predicts 11% to
14% too many deaths, because people examined later died less often. The web app uses the Cox model.

Run `make survival-ml` (about 25 minutes) after `make survival`. Walkthrough:
[`notebooks/07_survival_machine_learning.ipynb`](notebooks/07_survival_machine_learning.ipynb).

## Predicting readmission after a hospital stay

98,490 hospital stays by 69,311 people with diabetes, from
[130 US hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296). 11% were followed by
another stay within 30 days. Predictions are made at discharge and tested on 19,657 stays by
patients the models never saw.

| | ROC AUC (95% interval) | Readmissions found by following up 20% of stays |
|---|---|---|
| LACE index (approximate) | 0.573 (0.559-0.588) | 27% |
| Past inpatient visits only | 0.610 (0.598-0.624) | 34% |
| Logistic regression | 0.674 (0.662-0.686) | 39% |
| Extra trees | 0.670 (0.658-0.682) | 38% |
| **LightGBM** | 0.683 (0.671-0.696) | 39% |
| Stacked | 0.682 (0.670-0.694) | 40% |

LightGBM beats logistic regression by a small margin, 0.010 (0.004-0.015), and stacking the
models adds nothing. Balancing the classes keeps the ranking but predicts four times too many
readmissions ([calibration and decision curve](reports/figures/20_readmission_calibration_benefit.png)).

- **Whole patients are held out.** 41% of stays would otherwise share a patient with the
  training data. Here that changed the AUC by less than 0.002 ([table](reports/tables/readmission_split.csv)).
- **Not survival analysis.** The file says only "within 30 days", "later" or "no", never the day.
- **Limits.** Returns to other hospitals and deaths after discharge are not recorded, planned
  returns cannot be told apart, and there are no dates to test on later years.

Run `make readmission`. Walkthrough:
[`notebooks/08_hospital_readmission.ipynb`](notebooks/08_hospital_readmission.ipynb).

## Would quitting smoking help people with diabetes live longer?

A causal question, planned in a [protocol](docs/protocol_smoking.md) that was committed before any
deaths were compared. It imitates a trial in 2,943 adults with diagnosed diabetes who had smoked
regularly: 932 still smoked and 2,011 had quit.

| Risk of death within 10 years | Still smoking | Had they quit | Difference (95% interval) |
|---|---|---|---|
| Raw comparison | 27.0% | 36.1% | +9.2 points (4.5 to 13.8) |
| Weighting | 27.0% | 23.1% | -3.8 (-9.4 to 1.7) |
| Outcome model | 27.0% | 23.7% | -3.3 (-8.6 to 2.1) |
| **Doubly robust** | 27.0% | 23.1% | **-3.9 (-9.5 to 1.7)** |

**The raw comparison points the wrong way**, because former smokers are nine years older. After
adjustment the estimate favours having quit, about 4 fewer deaths per 100 smokers, but the interval
includes no effect. The data point towards a benefit and cannot rule out none.

- **Balance.** After weighting, every variable is within 0.05 standard deviations ([figure](reports/figures/22_smoking_balance.png)).
- **Checks.** Changing the variables, weights or years gives 2.8 to 4.6 fewer deaths ([figure](reports/figures/24_smoking_effect.png)).
- **Limits.** This is the effect of having quit, often years ago, not of quitting today. Drinking and
  exercise are not adjusted for, and an unmeasured cause with a risk ratio of 1.6 to both quitting and
  death would explain the estimate away (the E-value).

Run `make smoking` after `make survival`. Walkthrough:
[`notebooks/09_smoking_causal_effect.ipynb`](notebooks/09_smoking_causal_effect.ipynb).

## Do the models work for everyone?

Each model was checked by sex, age and ethnicity, and the two in the app by income and education too.

- **One cut-off misses young people.** The diabetes model finds 62% of cases under 45 and 94% over 65.
  A cut-off per age group narrows the gap but finds fewer cases overall ([figure](reports/figures/25_fairness_detection.png)).
- **Ethnic groups have similar shares of cases found**, 82% to 88%. Refitting without ethnicity made that worse, so it
  stays as an input.
- **The survival model predicts too many deaths**, most of all in adults under 45 and in Mexican American
  and high-income adults ([figure](reports/figures/26_fairness_survival.png)).
- **Blank answers shift error onto poorer people.** If income, education and ethnicity are left out, AUC barely
  changes, but low-income adults are given 71% of their real risk of undiagnosed diabetes and 84% of
  their real risk of death. The app now asks, as optional questions. Answered, the figures are 102% and 94%.

Details are in the [model card](docs/model_card_app.md) and the [table](reports/tables/fairness_groups.csv).
Run `make fairness`. Walkthrough: [`notebooks/10_fairness.ipynb`](notebooks/10_fairness.ipynb).

---

## Repository

```
src/sugar/
  audit.py       leakage_audit() — the reusable, dataset-agnostic detector
  data.py        loading, cleaning, cohort assignment, the four-line rule
  features.py    preprocessing, always fit inside the pipeline
  models.py      64/16/20 split protocol and model construction
  evaluate.py    PR-AUC, ECE, threshold sweeps, decision curves, subgroups
  clinical.py    reduced ADA risk questionnaire comparator
  serving.py     testable serving layer (the v1 bug lived here, untested)
  viz.py         house chart style
  nhanes.py      NHANES cohort, survey weights, diabetes groups
  detection.py   inputs, outcome and weighted metrics for undiagnosed diabetes
  missing.py     multiple imputation and Rubin's rules
  neural.py      DeepSurv, a neural network with a Cox loss, in NumPy
  survival_ml.py inputs and weighted metrics for the 10-year models
  readmission.py hospital stays, inputs, LACE score and patient-level bootstrap
  fairness.py    metrics by group and the gap to everyone else, with intervals
  causal.py      smokers with diabetes, weighting, doubly robust estimate, E-value
  survival.py    weighted Kaplan-Meier, competing risks, log-rank, delayed entry
scripts/         run_audit -> train -> evaluate_clinical -> explain
notebooks/       narrative walkthroughs (00_legacy_* = the original v1 work, kept for contrast)
tests/           audit claims, metrics, ADA scoring, serving contract, survival estimators
reports/         every table and figure, regenerated by the commands below
web/             the web app, deployed to Cloudflare
app/             the original Streamlit demo
```

| Command | |
|---|---|
| `make all` | reproduce the audit from the raw CSV |
| `make nhanes survival population detection survival-ml` | download NHANES and reproduce the NHANES studies |
| `make readmission` | download the hospital stays and reproduce the readmission study |
| `make smoking` | estimate the effect of having quit smoking (after `make survival`) |
| `make fairness` | check the models group by group |
| `make web-data` | rebuild the numbers and models behind the web app |
| `make test` | run the test suite |
| `make app` | serve the interactive demo |

### The web app

`web/` is a static site with three screens:

- **Home.** 48,249 points, one for each NHANES adult, form a red blood cell, sort into three groups
  (no diabetes, undiagnosed, diagnosed) and become survival curves as the page scrolls through ten
  years. The share that falls each year follows the weighted Kaplan-Meier estimate. The curves are
  **not adjusted for age**, and people with diabetes are older, so most of the gap is age. See the
  adjusted hazard ratios above.
- **Tool.** A 10-year survival estimate from the Cox model, the risk of undiagnosed diabetes, and a
  Kaplan-Meier plot generator with 95% intervals and a log-rank test. The generator takes simulated
  groups, a visitor's own `time,event,group` rows, or the NHANES curves by age.
  Income, education and ethnicity are optional. Low income is under 1.3 times the federal poverty line, and high
  is 3.5 times or more: about $43,000 and $115,000 for a family of four in 2026.
- **What's this?** One paragraph and a timeline of how the project was built.

Everything runs in the browser, so nothing a visitor enters is sent anywhere.
`tests/test_app_parity.py` checks both models against Python on 200 made-up people, `make web-data`
checks them on the real ones, and `tests/test_app_km.py` checks the Kaplan-Meier tool against
scikit-survival. With reduced motion switched on, the home page shows the picture without the animation.

```bash
make web                                 # local, http://localhost:8000
cd web && npx wrangler deploy            # Cloudflare Workers static assets
```

To deploy on every push, connect the repository in Cloudflare with **root directory**
`web`, no build command, and deploy command `npx wrangler deploy`.

The page uses [GSAP](https://gsap.com/standard-license) and [Lenis](https://github.com/darkroomengineering/lenis)
(MIT) for motion, and the Hedvig Letters Serif and Figtree fonts (SIL Open Font License). All are served from `web/`.

### The original Streamlit demo

```bash
make app            # local, with auto-reload on save
```

`.streamlit/config.toml` sets `runOnSave = true` and `watchdog` is in
`requirements-dev.txt`, so editing anything under `src/` or `app/` re-runs the app
automatically — no browser refresh.

**Deploying to Streamlit Community Cloud:** point it at `app/streamlit_app.py`.
Two things make this work without a build step, since Community Cloud clones the repo
and cannot run `make`:

- `models/screening_model.pkl` is tracked in git (a deliberate exception in `.gitignore`),
  as are `reports/figures/` and `reports/tables/` — the app renders them at runtime.
- If the model artifact is missing anyway, the app trains it on first load (~4s, cached),
  so a fresh clone still works.

**Method notes.** 64/16/20 train/validation/test, stratified. The model family and settings are fixed in advance and the decision threshold is chosen on validation; the test set is used only for reporting. Metrics are averaged over 5 seeds with standard deviations. Cleaning removes 3,854 duplicate rows, 16,688 patients under 18, and 31 implausible BMI values, leaving 79,427 — every exclusion is counted in [`CleaningReport`](src/sugar/data.py).

*This corrects the v1 protocol, which selected its best model by ROC AUC measured on the test set and then reported on that same set.*

---

## Limitations

The audited dataset is synthetic. **No audit or screening result here is a claim about real patients**, and the screening model is not a medical device. The ADA comparator is a reduced 4-of-7-item version, since the dataset lacks family history, gestational diabetes and physical activity — it is a relative benchmark, not a validated absolute risk. Full accounting in **[MODEL_CARD.md](MODEL_CARD.md)**; deferred work in **[TODO.md](TODO.md)**; the v1 → v2 change record is in **[REFACTOR.md](REFACTOR.md)**.

The NHANES models use real people, but their outcome rests on one blood draw and they have not been tested in a clinic.

---

## Background

Built by [Piyus Mohanty](https://www.linkedin.com/in/piyus-mohanty/). v1 was a conventional model-building project — 11 classifiers, SMOTE, hyperparameter search, 0.98 AUC, a deployed app. The audit came from asking why the number was so high.

Label leakage and target-definition failures are the most common reason clinical prediction models die in external validation. This repository is a worked example of catching one — and of what is left standing afterwards, which turned out to be a model that still beats the instrument a clinician would otherwise reach for.
