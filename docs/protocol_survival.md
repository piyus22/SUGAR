# Protocol: diabetes status and survival in US adults

**Written on 2026-12-26, after the analysis.** It records the rules the code already followed. It is
not a pre-registration, and the results were known when it was written. The smoking study is the one
whose [plan](protocol_smoking.md) was committed before its outcomes were compared.

## Question

How does survival after a health exam differ between adults with diagnosed diabetes, undiagnosed
diabetes and no diabetes, and how much of the difference remains among people of the same age, sex
and ethnicity?

This describes an association. It does not estimate what would happen if diabetes were prevented.

## Data

NHANES 1999-2018, ten two-year cycles of a US health survey, linked to death records up to
31 December 2019. Public files, used for statistics only, with no attempt to identify anyone.

## Who is included

| Step | People | Deaths |
|---|---|---|
| Adults aged 20 or over | 55,081 | 9,193 |
| Eligible for linkage to death records | 54,945 | 9,193 |
| Examined, with a weight and follow-up time | 52,287 | 8,311 |
| Not pregnant at the exam | 50,819 | 8,279 |
| Answered the diabetes question | 50,785 | 8,269 |
| HbA1c measured | **48,249** | **7,702** |

## Definitions

| | |
|---|---|
| Time zero | The exam, because HbA1c was measured there. Starting at the earlier interview would credit people with time before their group was known |
| Diagnosed | Said yes when asked if a doctor had told them they have diabetes |
| Undiagnosed | Not diagnosed, with HbA1c of 6.5% or more. One test, where a clinic would usually confirm with a second |
| No diabetes | Everyone else, including people with prediabetes |
| Outcome | Death from any cause. Secondary: death from heart disease, with other causes as a competing risk |
| End of follow-up | Death or 31 December 2019, whichever is first |
| Death in the month of the exam | Counted as half a month |

## Analysis

1. **Description.** Kaplan-Meier curves by group, overall and in three age bands, with a log-rank test
   that accounts for the survey design. Ten-year survival is the headline number.
2. **Main comparison.** Cox model adjusted for age (as a curve), sex and ethnicity. Reported as hazard
   ratios with 95% intervals.
3. **Further models.** Add smoking, education and income, then body mass index, blood pressure,
   cholesterol and heart disease. The last set may be caused by diabetes, so that model does not
   replace the main one.
4. **Weights and clusters.** Exam weights for the pooled years, following CDC guidance: the four-year
   weight for 1999-2002 and two-year weights after. Kaplan-Meier intervals come from resampling survey
   clusters (Rao-Wu bootstrap). Hazard ratio intervals use clustered standard errors.
5. **Missing data.** Ten imputed copies pooled with Rubin's rules. Dropping incomplete rows is shown
   next to it, and one check assumes the missing incomes are lower than they look.

## Checks

- Proportional hazards by Schoenfeld residuals and log-minus-log plots. What fails is stratified.
- Shape of age by martingale residuals. Outliers by deviance residuals.
- An accelerated failure time model, which does not need proportional hazards.
- Cause-specific and Fine-Gray models for heart disease death.
- Years 0 to 5 and after year 5 separately.
- The same models in R's `survey` package, and diabetes prevalence against the figure CDC published.

## Known limits

- Everything is measured once. People who develop diabetes later stay in their first group.
- Institutions such as nursing homes are not in the survey.
- Age is recorded as 80 for everyone aged 80 or over, so adjustment is weaker in the oldest.
- In the added-factor models, smoking is a nicotine marker, so former smokers look like non-smokers.
- Deaths that the linkage missed count as alive.
- Everyone who is censored is censored by the end of the study, so loss to follow-up cannot be studied here.

## Where it is

`src/sugar/nhanes.py` builds the cohort. `scripts/survival_analysis.py`, `scripts/adjusted_survival.py`
and `scripts/cox_diagnostics.R` run the analysis. The numbers are in the
[detailed results](results.md#survival-with-diabetes-real-people-real-deaths).
