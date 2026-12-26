# Model card: the two models in the web app

Follows the headings of TRIPOD+AI (Collins et al., *BMJ* 2024;385:e078378). The model trained on the
synthetic Kaggle data has [its own card](../MODEL_CARD.md).

> **Not for medical decisions.** Neither model has been tested in a clinic.

## The models

| | 10-year survival | Undiagnosed diabetes |
|---|---|---|
| Predicts | Chance of being alive 1 to 10 years after a health exam | Chance that an adult never told they have diabetes has it now |
| Type | Penalised Cox regression | Logistic regression with curves for age, BMI and waist |
| Compared with and not chosen | Random survival forest, gradient boosting, neural network | LightGBM |
| Trained on | NHANES 1999-2004 | NHANES 2007-2014: 8,385 people, 530 cases |
| Tested on | NHANES 2005-2008: 9,482 people, 1,391 deaths | NHANES 2015-2018: 3,771 people, 270 cases |
| Outcome | Death from any cause, from linked records | HbA1c of 6.5% or more, or fasting glucose of 126 mg/dL or more |
| Tuned by | Leaving out one survey cycle at a time | The same |
| Missing answers | The training median | The training median |
| Runs | In the visitor's browser. Nothing is sent or stored | The same |

**Meant for** learning, and for showing what survival and screening models can and cannot do.
**Not meant for** diagnosis, treatment, insurance, employment, anyone under 20, anyone pregnant, or
people outside the United States.

## How well they work on later years

| | 10-year survival | Undiagnosed diabetes |
|---|---|---|
| ROC AUC | 0.907 (0.894-0.919) at 10 years | 0.775 (0.740-0.819) |
| C-index | 0.889 (0.875-0.901) | |
| Predicted / actual events | 1.11 (1.05-1.16) | 1.07 (0.93-1.30) |
| Simple rival | Age and sex only: C-index 0.859 | ADA risk test: AUC 0.748 |

At its cut-off of 4.5%, the diabetes model sends 40% of adults for a blood test, finds 81% of cases,
and about 10 tests find one case.

The two models did not use later data, but the later data come from the same survey. No other
country, clinic or health record has been tried.

### With the answers the app collects

The app leaves out cholesterol and HbA1c (survival) and waist and smoking (diabetes), and fills in typical
values. Income, education and ethnicity are optional, under "More". Income has three levels: low is under 1.3
times the federal poverty line and high is 3.5 times or more, which for a family of four in 2026 means under about
$43,000 and from about $115,000 ([HHS guideline](https://www.federalregister.gov/documents/2026/01/15/2026-00755/annual-update-of-the-hhs-poverty-guidelines)).
The same people, scored by the app's own code:

| | All inputs | App, all answered | App, optional questions blank |
|---|---|---|---|
| Survival, ROC AUC at 10 years | 0.907 | 0.906 | 0.900 |
| Survival, predicted / actual deaths | 1.11 | 1.10 | 1.15 |
| Diabetes, ROC AUC | 0.775 | 0.764 | 0.760 |
| Diabetes, predicted / actual cases | 1.07 | 1.03 | 0.99 |
| Diabetes, cases found | 81% | 76% | 77% |

Overall the three columns are close. For some groups they are not, as the next section shows.

## Does it work for everyone?

Full results, with intervals: [`fairness_groups.csv`](../reports/tables/fairness_groups.csv).

**Undiagnosed diabetes**, one cut-off for all, people from 2007-2018 each scored by a model that never saw
their survey years ([figure](../reports/figures/25_fairness_detection.png)):

| | Cases found | Others not flagged | Flagged who have it | Predicted / actual |
|---|---|---|---|---|
| Everyone | 83% | 66% | 11% | 1.09 |
| Age 20 to 44 | **62%** | 87% | 9% | 1.17 |
| Age 45 to 64 | 85% | 53% | 11% | 1.02 |
| Age 65 and over | 94% | **29%** | 12% | 1.14 |
| Mexican American | 85% | 57% | 12% | 0.99 |
| Non-Hispanic Black | 88% | 57% | 11% | 1.09 |
| Non-Hispanic White | 82% | 70% | 11% | 1.08 |
| Other Hispanic | 86% | 65% | 12% | 1.00 |
| Other, including Asian | 82% | 60% | 9% | **1.38** |

- **Age is the largest gap.** The model misses 38% of cases under 45 and flags most healthy people over 65.
- **Ethnic groups have similar shares of cases found.** Black and Mexican American adults without diabetes
  are flagged more often than White adults (43% against 30%), because diabetes is more common there. When
  a disease is more common in one group, no useful score can be equally calibrated and make equal errors
  in every group.
- **A cut-off per age group** was tried on 2015-2018. It finds 85% of cases under 45 in place of 70%, but
  doubles their blood tests and finds fewer cases overall (74% against 81%). The single cut-off was kept.

**10-year survival** ([figure](../reports/figures/26_fairness_survival.png)). The model ranks people well in
every group (AUC 0.79 to 0.92) and predicts too many deaths in most:

| Predicted / actual deaths | All inputs | App, all answered | App, optional questions blank |
|---|---|---|---|
| Everyone | 1.11 (1.05-1.16) | 1.10 (1.04-1.15) | 1.15 (1.09-1.21) |
| Age 20 to 44 | 1.54 (1.23-2.05) | 1.52 (1.23-2.04) | 1.65 (1.32-2.23) |
| Mexican American | 1.44 (1.22-1.73) | 1.40 (1.20-1.68) | 1.64 (1.40-1.95) |
| High income | 1.46 (1.27-1.72) | 1.42 (1.24-1.68) | 1.80 (1.57-2.13) |
| Low income | 0.95 (0.85-1.04) | 0.94 (0.85-1.03) | **0.84 (0.76-0.93)** |

In young adults the ratio is large but the risk is small: 2.2% predicted, 1.4% actual.

**Leaving the optional questions blank shifts error onto poorer people.** Low-income adults are then given
too little risk of both death (0.84) and undiagnosed diabetes (0.71, 0.55-0.95). For Mexican American adults
the diabetes figure is 0.63 (0.50-0.86). With the questions answered these become 0.94, 1.02 (0.76-1.38) and
0.95 (0.75-1.31). The app first shipped without the questions; this check is why they were added. AUC hardly
differs, so AUC alone would have hidden the problem. The "Other" group's diabetes risk is overstated once
ethnicity is given (1.54), as it is with all inputs.

### Why ethnicity is an input

Both models were refitted without it. The diabetes model then overstates risk for White adults (1.36) and
understates it for the "Other" group (0.83), where cases found fall from 82% to 65%. The survival model
gets worse for Mexican American adults (1.44 to 1.69). Ethnicity stands in here for things the survey does not measure, not for
biology. Someone who does not give it gets the US average.

## Limits

1. One blood draw defines undiagnosed diabetes. Some of those people would test normal a second time.
2. The survival model learned from exams 20 or more years ago. Death rates have since fallen, which is
   part of why it predicts too many deaths. It was not recalibrated on the test years.
3. The change from "diagnosed" to "no diabetes" in the app compares two groups of people. It does not say what
   curing diabetes would do.
4. Groups with few events have wide intervals. "Other" mixes many ethnicities that differ from each other.
5. Many groups were compared, so a few small gaps will be chance.

## Before any real use

Recalibrate on recent data, test in a different health system, and run a study of whether showing the number helps anyone.

*Reproduce with `make nhanes survival detection survival-ml readmission fairness`. Last updated 2026-12-26.*
