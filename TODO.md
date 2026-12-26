# Next work

SUGAR is being extended from a leakage audit into a study on real health data.

| Phase | Work | Status |
|---|---|---|
| 0 | Correct claims that did not match the code | Done |
| 1 | Study protocol and cohort from NHANES 1999-2018 | Done |
| 2 | Weighted description of the population; missing data | Done |
| 3 | Kaplan-Meier, log-rank, Cox and its diagnostics, competing risks, framing mistakes | Done |
| 4 | Detect undiagnosed diabetes; validate on later survey years | Done |
| 5 | Survival machine learning: penalised Cox, random survival forest, boosted and neural models; Harrell and Uno C, time-dependent AUC, integrated Brier score, calibration | Done |
| 6 | 30-day readmission on Diabetes 130-US hospitals | Done |
| 7 | Causal question: smoking and mortality in adults with diabetes | Done |
| 8 | Fairness, model card and release. The web app in `web/` is built | Fairness and model card done; release waits for merging |

Carried over from the audit: age-stratified thresholds, so that recall is not
0.28 in patients aged 18-34 and 0.97 in those aged 65 and over.

Found by the fairness checks: the app's short form gives low-income adults too little
risk ([model card](docs/model_card_app.md)). Ask for ethnicity, income and education in
the app, or refit on the questions it asks.

Still to add: the readmission cohort built in SQL, with a test that it matches `load_stays`.
