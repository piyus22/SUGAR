# Next work

SUGAR is being extended from a leakage audit into a study on real health data.

| Phase | Work | Status |
|---|---|---|
| 0 | Correct claims that did not match the code | Done |
| 1 | Study protocol and cohort from NHANES 1999-2018 | Cohort done, written protocol to do |
| 2 | Weighted description of the population; missing data | Done |
| 3 | Kaplan-Meier, log-rank, Cox and its diagnostics, competing risks, framing mistakes | Done |
| 4 | Detect undiagnosed diabetes; validate on later survey years | Not started |
| 5 | Survival machine learning: penalised Cox, random survival forest, boosted and neural models; Harrell and Uno C, time-dependent AUC, integrated Brier score, calibration | Not started |
| 6 | 30-day readmission on Diabetes 130-US hospitals | Not started |
| 7 | Causal question: smoking and mortality in adults with diabetes. Needs the smoking questionnaire from CDC; the Kaggle copy lacks it after 1994 | Not started |
| 8 | Fairness, model card, app and site | Not started |

Carried over from the audit: age-stratified thresholds, so that recall is not
0.28 in patients aged 18-34 and 0.97 in those aged 65 and over.
