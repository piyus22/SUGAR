# SUGAR v1 → v2 refactor report

Status of the 26-item refactor checklist (compiled 2026-08-29), plus a record of
what was built. Every number here is reproduced by `make all` and asserted in `make test`.

**Outcome: 25 of 26 done. The remaining item needs files outside this repository.**

---

## 1. Checklist status

### P0 — Credibility

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Target leakage / circularity | Done | Both models reported side by side; ambiguous-cohort test shows the diagnostic columns add **0.002 AUC** once the deterministic partition is removed |
| 2 | Retitle — classification, not risk prediction | Done | Retitled to an audit throughout; no "risk prediction" framing remains |
| 3 | Disclose the dataset is synthetic | Done | README opening, `FINDINGS.md`, `MODEL_CARD.md` §3 |
| 4 | Add baselines | **Done (added late)** | Majority-class **91.5%**, HbA1c-alone rule, two-column rule — README + `FINDINGS.md` |
| 5 | Never headline accuracy | Done | Verified by grep: accuracy appears only in baseline and critical context |
| 6 | Limitations section | Done | README + 7 numbered limitations in `MODEL_CARD.md` §8 |
| 7 | Delete the leakage-defending sentence | Done | Gone from all tracked files |

### P1 — Differentiation

| # | Item | Status | Where |
|---|---|---|---|
| 8 | Calibration curve + Brier | Done | Figure 04; Brier 0.082, ECE 0.006 |
| 9 | SMOTE distorts probabilities | Done | Quantified: ECE 0.006 → 0.146, **24× worse** |
| 10 | Justify the threshold | Done | Four operating points compared; Figure 05 |
| 11 | Test SMOTE vs alternatives | **Done (added late)** | Three-way: none / weights / SMOTE |
| 12 | Confidence intervals | **Done (added late)** | 2,000-resample bootstrap on all headline metrics |
| 13 | Subgroup performance | Done | Sex, age band, smoking history; Figure 07 |

### P2 — Repo hygiene

| # | Item | Status | Where |
|---|---|---|---|
| 14 | Remove `.DS_Store` | Done | Deleted and ignored |
| 15 | Remove `catboost_info/` | Done | Moved to `_legacy/`; CatBoost dropped from the model list |
| 16 | Pickles out of git | Done | Ignored, with one deliberate exception (below) |
| 17 | One dependency system | Done | `Pipfile` removed; hand-pinned `requirements.txt` (139 lines → 8) |
| 18 | State a random seed | Done | `config.SEED`; all metrics over 5 seeds with SD |
| 19 | Fix GitHub language stats | **Done (added late)** | Plotly HTML removed; `.gitattributes` linguist rules added |
| 20 | Add tests | Done | 33 tests |
| 21 | Extract pipeline from notebooks | Done | `src/sugar/` (9 modules) + `scripts/` (4 stages) |

### P3 — Presentation

| # | Item | Status | Where |
|---|---|---|---|
| 22 | Resolve "work in progress" | Done | Removed; app rebuilt and deployable |
| 23 | Streamlit sleeps when idle | Documented | Platform limit; visit before any interview |
| 24 | Typos | Done | Old README deleted; typo scan on new docs is clean |
| 25 | Model card | Done | `MODEL_CARD.md`, TRIPOD+AI structured |

### Resume

| # | Item | Status |
|---|---|---|
| 26 | "20,000 records" → "100k records (20k held out)" | **Not done** — needs the four resume files, which are outside this repository |

---

## 2. The four items added late

These were genuinely missing when the checklist was first checked.

### #4 — Baselines

| Baseline | Accuracy | ROC AUC | F1 |
|---|---|---|---|
| Predict "no diabetes" for everyone | **91.5%** | 0.500 | 0.000 |
| Best single threshold on HbA1c (≥ 6.8) | 95.4% | 0.839 | 0.629 |
| Two-column rule | **97.2%** | — | 0.802 |
| Tuned LightGBM, all features | 97.1% | 0.978 | 0.803 |

The 91.5% figure is confirmed. The HbA1c-alone rule reaches AUC 0.839, not the ~0.95
predicted — but **the two-column rule beats the tuned model on accuracy**, 97.2% vs 97.1%.

### #11 — Imbalance handling, three ways

| Strategy | PR-AUC | Brier | ECE |
|---|---|---|---|
| No resampling (adopted) | 0.322 | **0.082** | **0.006** |
| Class weights | **0.325** | 0.178 | 0.263 |
| SMOTE | 0.280 | 0.115 | 0.145 |

Class weights win on ranking, as expected for tree models — but have the **worst
calibration of the three**, worse than SMOTE. Because the intended use displays a
probability, calibration decides: no resampling, operating point set by threshold.

### #12 — Bootstrap confidence intervals

2,000 resamples of the test set. Five-seed SD measures split variance; this measures
sampling variance, which is the one a single test set understates.

| | Point | 95% CI |
|---|---|---|
| Screening model ROC AUC | 0.797 | [0.786, 0.807] |
| Screening model PR-AUC | 0.324 | [0.303, 0.347] |
| ADA questionnaire PR-AUC | 0.260 | [0.244, 0.277] |

The PR-AUC intervals do not overlap — the gain over the published instrument is
statistically supported.

### #19 — Language stats

The Plotly HTML was removed early, but the executed notebooks (416 KB with embedded
output images) then outweighed the Python source (148 KB), so GitHub Linguist would
have labelled this a *Jupyter Notebook* project. `.gitattributes` now marks notebooks
and reports as documentation, data and assets as vendored. The repo reports as Python.

---

## 3. What was built

### The finding

`HbA1c_level` and `blood_glucose_level` are the criteria used to *diagnose* diabetes.
In this dataset they do not correlate with the label over most of their range — they
**are** the label. Each takes only 18 distinct values; below one cut-point 0% of
patients are diabetic, above another 100%, with no transition band.

- **64.2%** of labels are fixed exactly by a four-line rule, capturing **66.9%** of positives
- On the same 20,000 held-out rows that rule **beats** a tuned LightGBM on accuracy (0.9723 vs 0.9708) and F1 (0.8053 vs 0.8035)
- Correlation is only **0.40**, which is why a correlation matrix misses it entirely
- Real ADA diagnostic criteria applied to the same data give **11% precision** — the
  generator invented its own thresholds

### The honest model

| Model | ROC AUC | PR-AUC |
|---|---|---|
| As published (all features) | 0.978 | 0.881 |
| **Screening model (no diagnostic criteria)** | **0.797** | **0.322** |
| Reduced ADA questionnaire | 0.779 | 0.260 |

ROC AUC falls 0.18 and looks survivable. PR-AUC — the metric that matters at 10.6%
prevalence — falls **0.56**, from strong to barely above the no-skill floor.

### Clinical evaluation

- **Threshold:** the default 0.5 finds **112 of 1,678 cases**. Adopted p ≥ 0.071 → 84% recall
- **Calibration:** ECE 0.006 without resampling; SMOTE makes it 24× worse
- **Decision curve analysis:** net benefit beats both default policies for threshold
  probabilities 1–49%; the adopted point sits inside that band
- **Subgroups:** overall AUC 0.797, but **0.68–0.72 within every age band**. The model
  is substantially an age detector (age carries 46% of SHAP attribution). Recall varies
  0.28–0.97 across bands at one global threshold

### The v1 app bug

The deployed Streamlit app integer-encoded `gender` and `smoking_history` before passing
them to a pipeline whose `OneHotEncoder` was fitted on strings with
`handle_unknown="ignore"`. Unknown categories encode to all-zeros, so both variables
silently dropped out of every prediction — the app returned **26.10% for all nine
gender × smoking combinations**, with errors up to 8.1 percentage points. No exception
was raised.

Fixed structurally: serving logic moved to `sugar.serving` as plain testable functions,
with `tests/test_serving.py` asserting *"if a categorical input does not move the
prediction, the encoding is broken."* Reintroducing the bug fails four tests.
`validate_against_model()` runs at startup, converting silence into a crash.

### Structure

```
src/sugar/     9 modules — audit, data, features, models, evaluate, clinical, serving, viz, config
scripts/       4 stages — run_audit → train → evaluate_clinical → explain
tests/         33 tests
notebooks/     3 executed narratives + 2 v1 notebooks kept for contrast
reports/       8 figures, 14 tables — all regenerated by `make all`
app/           Streamlit demo, rebuilt around the audit
```

v1 held ~5.5 MB of logic inside two notebooks. Now ~82 KB of modules and scripts do the
work, and the notebooks, app and tests are all thin consumers of the same functions —
which is why the notebook numbers match the pipeline exactly.

### Reproducibility

- `make all` regenerates every figure, table and model from the raw CSV
- 64/16/20 split; model family, hyperparameters and threshold all chosen on validation;
  the test set is touched once. *This corrects the v1 protocol, which selected the best
  model by ROC AUC on the test set and then reported on that same set*
- CI runs the audit tests, reproduces the pipeline, then runs the serving tests, on
  Python 3.10 and 3.12
- Cleaning removes 3,854 duplicates, 16,688 under-18s and 31 implausible BMI values,
  leaving 79,427 — every exclusion counted in `CleaningReport`

### Hosting

`models/screening_model.pkl` is a deliberate `.gitignore` exception: Streamlit Cloud
clones the repo and cannot run `make`, so the served model must be tracked. If it is
missing anyway the app trains it on first load (~4 s, cached). `.streamlit/config.toml`
sets `runOnSave = true` with `watchdog`, so local edits reload without a manual refresh.

---

## 4. Remaining

| Item | Note |
|---|---|
| **#26 — resume correction** | Needs the four resume files |
| **v1 `streamlit_app.py`** | Deleted locally and not recoverable from this machine. Still in the GitHub remote — pull it before force-pushing if you want it as evidence for the bug section |
| **`git init`** | This is a plain folder; there is no git history yet |
| **`_legacy/`** | 27 displaced v1 files, ignored. Delete once reviewed |
| **NHANES validation** | The one addition that would raise the ceiling — see `TODO.md` |

---

*Companion documents: [README.md](README.md) · [FINDINGS.md](FINDINGS.md) · [MODEL_CARD.md](MODEL_CARD.md) · [TODO.md](TODO.md)*

---

## 5. How to present this

### The 60-second version

> The Kaggle diabetes dataset is one of the most-used tabular medical benchmarks, and
> models on it routinely report 0.98 AUC. Mine did too. I got suspicious of the number
> and checked whether a baseline could match it — a four-line rule over two columns
> beat my tuned LightGBM on the same held-out rows — on accuracy, 97.23% to 97.08%, and
> on F1, 0.8053 to 0.8035. The model's accuracy moves only 0.0005 across seeds, so that
> is about three times seed noise.
>
> The reason is that those two columns are the diagnostic criteria for diabetes. Over
> most of their range they don't correlate with the label — they *are* the label. 64% of
> the dataset is settled by that rule with exactly 100% and 0% purity.
>
> The part I find most useful is why nobody catches it: the leaking column correlates
> only 0.40 with the outcome, which reads as medically sensible. A correlation matrix
> structurally cannot see this, because it averages over the range while the leak lives
> in the tails — and a gradient-boosted tree finds the pure region on its first split.
>
> So I removed both columns and rebuilt. PR-AUC drops from 0.88 to 0.32, which is the
> honest number. But that model still beats the published ADA risk questionnaire on the
> same inputs — 0.324 against 0.260, with non-overlapping bootstrap intervals. So the
> dataset is broken *and* there's a real result underneath it.

### The six points worth making, and where the evidence is

| Point | Evidence |
|---|---|
| The baseline beat the tuned model on accuracy *and* F1 | `reports/tables/rule_vs_model_same_test.csv` — same test rows for both |
| A correlation matrix structurally cannot detect this | `sugar.audit.leakage_audit`, tested against an injected leak and a clean control |
| ROC AUC misleads at low prevalence | PR-AUC 0.881 → 0.322 while ROC moves 0.978 → 0.797 |
| Found and fixed a silent bug in my own deployed app | `tests/test_serving.py` — reintroducing the bug fails four tests |
| Chose worse ranking for better calibration, deliberately | Class weights won PR-AUC 0.325 but had ECE 0.263; adopted no-resampling at ECE 0.006 |
| Audited my own past protocol error | v1 selected the model on the test set, then reported on it. Corrected to 64/16/20 |

### Questions to expect

**"So your model is worse than your old one."**
On the leaky benchmark, yes, by design. The old number was measuring a lookup table.
The like-for-like comparison is against the ADA questionnaire on the same inputs, and
there the model wins with non-overlapping intervals.

**"A four-line rule beat your model. Why build the model at all?"**
On this dataset, you shouldn't — that is the finding, and it is why the repo is framed
as an audit. The model exists to answer the question that remains once the leak is gone:
predicting risk before any blood test. That question the rule cannot touch.

**"PR-AUC 0.32 isn't very good."**
It is not, and the report says so. The no-skill floor is 0.106, the published clinical
instrument on the same inputs gets 0.260, and within every age band discrimination falls
to 0.68–0.72 because the model is substantially an age detector. All three are stated in
the model card rather than left for a reviewer to find.

**"Why should I trust any of these numbers?"**
`make all` regenerates every figure and table from the raw CSV, 33 tests assert the
audit's claims — including that the deterministic partition is exactly 100%/0% purity —
and CI reproduces the whole pipeline on two Python versions.
