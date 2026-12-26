# Check the assumptions of the Cox model, fix what fails, and see whether the
# diabetes result changes. Usage:
#   Rscript scripts/cox_diagnostics.R data/nhanes/cohort.csv reports/tables
# Tests use weights scaled to mean 1 and are approximate; with 7,702 deaths even
# small departures reach p < 0.05, so read them with the plots and the refits.
suppressPackageStartupMessages({library(survival); library(survey); library(splines)})
a <- commandArgs(trailingOnly = TRUE); out <- function(f) file.path(a[2], f)
d <- read.csv(a[1])
d$group <- factor(d$group, c("No diabetes", "Undiagnosed", "Diagnosed"))
d$ethnicity <- relevel(factor(d$ethnicity), "Non-Hispanic White")
d$w <- d$weight / mean(d$weight); d$age10 <- (d$age - 50) / 10
d$cluster <- d$stratum * 10 + d$psu
d$band <- cut(d$age, c(19, 34, 44, 54, 64, 74, 80))
S <- Surv(d$years, d$death)

# 1. Shape of age: martingale residuals from a model without age, then with each form
null <- coxph(S ~ group + male + ethnicity, d, weights = w)
lin  <- update(null, . ~ . + age10)
spl  <- update(null, . ~ . + ns(age10, 4))
binned <- function(m, name) {
  r <- residuals(m, "martingale"); k <- cut(d$age, c(seq(19, 79, 5), 80))
  data.frame(model = name, age = tapply(d$age, k, mean),
             residual = sapply(split(seq_along(r), k), function(i) weighted.mean(r[i], d$w[i])))
}
write.csv(rbind(binned(null, "No age term"), binned(lin, "Age as a straight line"),
                binned(spl, "Age as a spline")), out("cox_martingale.csv"), row.names = FALSE)
cat("AIC  linear:", AIC(lin), " spline:", AIC(spl), "\n")

# 2. Proportional hazards, before and after stratifying by what fails
strat <- coxph(S ~ group + age10 + ethnicity + strata(band, male), d, weights = w)
z <- function(m, name) { t <- cox.zph(m)$table
  data.frame(model = name, term = rownames(t), chisq = t[, 1], df = t[, 2], p = t[, 3]) }
ph <- rbind(z(spl, "Spline for age"), z(strat, "Stratified by age band and sex"))
write.csv(ph, out("cox_ph_tests.csv"), row.names = FALSE); print(ph, digits = 3, row.names = FALSE)

# 3. Outliers: deviance residuals, and the most any one person moves the estimate
dev <- residuals(spl, "deviance")
infl <- residuals(spl, "dfbeta", weighted = TRUE)[, 2]
cat("deviance residuals beyond 3:", sum(abs(dev) > 3), "of", length(dev),
    " largest:", round(max(abs(dev)), 2),
    "\nlargest shift in the diagnosed log hazard ratio from one person:", signif(max(abs(infl)), 3), "\n")
drop <- abs(dev) > 3

# 4. The diabetes estimate under each choice
des <- svydesign(~psu, strata = ~stratum, weights = ~weight, data = d, nest = TRUE)
pick <- function(m, name, measure = "hazard ratio", sign = 1, idx = 1:2) {
  b <- coef(m)[idx]; s <- sqrt(diag(vcov(m)))[idx]
  data.frame(model = name, measure = measure, group = levels(d$group)[2:3], estimate = exp(b),
             lo = exp(b - 1.96 * s), hi = exp(b + 1.96 * s)) }
f <- Surv(years, death) ~ group + male + ethnicity
r <- list(
  pick(svycoxph(update(f, . ~ . + age10), des), "Age as a straight line"),
  pick(svycoxph(update(f, . ~ . + ns(age10, 4)), des), "Age as a spline"),
  pick(svycoxph(Surv(years, death) ~ group + age10 + ethnicity + strata(band, male), des),
       "Stratified by age band and sex"))
if (any(drop)) r <- c(r, list(pick(
  svycoxph(update(f, . ~ . + ns(age10, 4)), subset(des, !drop)), "Spline, without outliers")))
aft <- survreg(Surv(years, death) ~ group + male + ethnicity + ns(age10, 4), d, weights = w,
               cluster = cluster, dist = "weibull")
r <- c(r, list(pick(aft, "Weibull accelerated failure time", "survival time ratio", idx = 2:3)))

# 5. Competing risks: cause-specific and Fine-Gray models for heart disease
r <- c(r, list(pick(svycoxph(Surv(years, cause == 1) ~ group + male + ethnicity + ns(age10, 4), des),
                    "Heart disease, cause-specific")))
d$status <- factor(d$cause, 0:2, c("censor", "heart", "other")); d$id2 <- seq_len(nrow(d))
fg <- finegray(Surv(years, status) ~ group + male + ethnicity + age10 + w + cluster + id2, d, etype = "heart")
m <- coxph(Surv(fgstart, fgstop, fgstatus) ~ group + male + ethnicity + ns(age10, 4), fg,
           weights = fgwt * w, cluster = cluster)
r <- c(r, list(pick(m, "Heart disease, Fine-Gray", "subdistribution hazard ratio")))
r <- do.call(rbind, r)
write.csv(r, out("cox_sensitivity.csv"), row.names = FALSE); print(r, digits = 3, row.names = FALSE)

# 6. Log-minus-log curves by group, survey-weighted
km <- survfit(Surv(years, death) ~ group, d, weights = w)
s <- summary(km, times = exp(seq(log(0.5), log(15), length.out = 60)))
write.csv(data.frame(group = sub("group=", "", s$strata), years = s$time, lml = log(-log(s$surv))),
          out("cox_loglog.csv"), row.names = FALSE)

# 7. Censoring: by survey period, and how much is simply reaching the end of 2019
cens <- do.call(rbind, lapply(split(d, d$cycle), function(x)
  data.frame(cycle = x$cycle[1], n = nrow(x), censored = mean(x$death == 0),
             shortest_censored_years = min(x$years[x$death == 0]),
             longest_censored_years = max(x$years[x$death == 0]))))
write.csv(cens, out("survival_censoring.csv"), row.names = FALSE); print(cens, digits = 3, row.names = FALSE)
