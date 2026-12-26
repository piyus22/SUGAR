# Repeat the key survival results with R's survey package, whose variance
# calculation uses the strata as well as the clusters.
# Usage: Rscript scripts/check_survival.R data/nhanes/cohort.csv reports/tables/survival_r_check.csv
suppressPackageStartupMessages({library(survey); library(survival)})
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1])
d$group <- factor(d$group, c("No diabetes", "Undiagnosed", "Diagnosed"))
d$ethnicity <- relevel(factor(d$ethnicity), "Non-Hispanic White")
d$age10 <- (d$age - 50) / 10
des <- svydesign(id = ~psu, strata = ~stratum, weights = ~weight, data = d, nest = TRUE)

row <- function(fit, model) {
  s <- cbind(exp(coef(fit)), exp(confint(fit)))[1:2, ]
  data.frame(quantity = "hazard ratio", model = model, group = levels(d$group)[2:3],
             estimate = s[, 1], lo = s[, 2], hi = s[, 3])
}
crude <- svycoxph(Surv(years, death) ~ group, des)
adj <- svycoxph(Surv(years, death) ~ group + age10 + I(age10^2) + male + ethnicity, des)
km <- survfit(Surv(years, death) ~ group, data = d, weights = weight)
s10 <- summary(km, times = 10)$surv
out <- rbind(row(crude, "Unadjusted"), row(adj, "Adjusted for age, sex, ethnicity"),
             data.frame(quantity = "10-year survival", model = "Kaplan-Meier",
                        group = levels(d$group), estimate = s10, lo = NA, hi = NA))
write.csv(out, a[2], row.names = FALSE)
print(out, digits = 4)
cat("\nSurvey-weighted log-rank test\n"); print(svylogrank(Surv(years, death) ~ group, des)[[2]])
cat("\nProportional hazards test (weighted Cox, model-based)\n")
print(cox.zph(coxph(Surv(years, death) ~ group + age10 + I(age10^2) + male + ethnicity,
                    data = d, weights = weight / mean(weight))))
