# Protocol: quitting smoking and 10-year survival in adults with diabetes

Written on 2026-12-26 and committed before deaths were compared by smoking group. Known beforehand:
the cohort, its total deaths, and that a nicotine marker predicts death in all adults (notebook 05).

## Question

If US adults with diagnosed diabetes who still smoke had quit, how many fewer would die within 10 years?

## The trial this imitates

| | Ideal trial | What NHANES allows |
|---|---|---|
| Who | Adults 20+ with diagnosed diabetes who smoke | Same, who had smoked at least 100 cigarettes and smoked regularly |
| Treatment | Quit at time zero, or carry on | Already quit by the exam, or still smoking at the exam |
| Assignment | Random | Not random; adjusted for the causes listed below |
| Time zero | Randomisation | The health exam |
| Outcome | Death from any cause within 10 years | Same, from linked death records to the end of 2019 |
| Effect | Quitting for those who smoke | Risk if they had quit, minus risk as smokers, averaged over current smokers |

The weakest line is the treatment. Former smokers quit months to decades before the exam and lived
to be examined, so this is the effect of *having quit*, not of quitting today.

## Adjusted for

Things that can lead to both quitting and dying, and that came before the exam:
age, sex, ethnicity, education, income, survey cycle, age started smoking, years since the diabetes
diagnosis, heart disease or stroke, and cancer. Illness is included because people often quit when
they fall ill.

Not adjusted for in the main analysis: body mass index, blood pressure and HbA1c. Quitting can change
them, so adjusting would remove part of the effect. They are added in a check.

Not measured well enough: how much former smokers used to smoke in total, alcohol, and exercise.

## Analysis

1. **Main estimate:** doubly robust (AIPW). It combines a model for who quit with a model for who died
   and is right if either model is right. Reported next to weighting alone, outcome modelling alone
   and no adjustment.
2. **Censoring:** 10-year death is replaced by its pseudo-value from the Kaplan-Meier curve.
3. **Balance:** every variable within 0.1 standard deviations after weighting. If not, say so.
4. **Uncertainty:** survey bootstrap with every model refitted, 200 resamples in each of 10 imputed copies.
5. **Success** is not a p-value. The result is the risk difference with its 95% interval.

## Checks fixed in advance

- Leave out deaths in the first two years, when illness may have caused the quitting.
- Leave out the illness variables; add BMI, blood pressure and HbA1c.
- Count former smokers with a nicotine marker above 10 ng/mL as current smokers.
- Exams from 1999 to 2008 only, where everyone has 10 years of possible follow-up.
- Complete rows only. Weights cut at the 99th percentile.
- Split former smokers by time since quitting: under 5, 5 to 14, and 15 or more years.
- E-value: how strong an unmeasured cause would have to be to explain the result away.

Any analysis not on this list is labelled as added later.
