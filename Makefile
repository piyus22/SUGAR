# SUGAR — `make all` reproduces the audit; `make nhanes survival population detection survival-ml smoking survival-r` the NHANES study; `make readmission` the hospital study.
PY ?= python3

.PHONY: help all audit train evaluate explain nhanes survival population detection survival-ml survival-r readmission smoking fairness web-data web test app site serve clean lint

help:
	@echo "make all       reproduce every table and figure from the raw CSV"
	@echo "make audit     stage 1 — dataset forensics"
	@echo "make train     stage 2 — model comparison"
	@echo "make evaluate  stage 3 — clinical evaluation"
	@echo "make explain   stage 4 — SHAP attribution"
	@echo "make nhanes    download the NHANES files (about 1.9 GB)"
	@echo "make survival  survival analysis on NHANES"
	@echo "make population  prevalence, Table 1, missing data, adjusted models"
	@echo "make detection   models for undiagnosed diabetes"
	@echo "make survival-ml  10-year survival models"
	@echo "make readmission  30-day hospital readmission (downloads 5 MB)"
	@echo "make smoking   effect of having quit smoking, in adults with diabetes"
	@echo "make fairness  check the models group by group (needs Node)"
	@echo "make web-data  export results and models for the web app"
	@echo "make web       serve the web app locally"
	@echo "make survival-r  repeat it in R and check the Cox assumptions"
	@echo "make test      run the test suite"
	@echo "make app       serve the Streamlit demo"
	@echo "make site      build the static site into site/"
	@echo "make serve     build the static site and serve it locally"
	@echo "make clean     delete generated audit artifacts (keeps the NHANES and hospital results)"

all: audit train evaluate explain
	@echo ""
	@echo "Done. Tables in reports/tables/, figures in reports/figures/, models in models/."

audit:
	$(PY) scripts/run_audit.py

train:
	$(PY) scripts/train.py

evaluate:
	$(PY) scripts/evaluate_clinical.py

explain:
	$(PY) scripts/explain.py

nhanes:
	$(PY) scripts/download_nhanes.py

NHANES_DIR ?= data/nhanes
survival:
	$(PY) scripts/survival_analysis.py
	$(PY) scripts/survival_framing.py

# Run after `survival`, which builds the cohort. About 8 minutes, mostly refitting Cox models.
population:
	$(PY) scripts/describe_population.py
	$(PY) scripts/adjusted_survival.py

detection:
	$(PY) scripts/detect_undiagnosed.py

# Run after `survival`. About 25 minutes on 4 cores, mostly tuning.
survival-ml:
	$(PY) scripts/survival_ml.py

# Needs nothing from NHANES. Add ARGS=--saved-tuning to skip the search.
readmission:
	$(PY) scripts/download_readmission.py
	$(PY) scripts/readmission.py $(ARGS)

# Run after `survival`. About half a minute.
smoking:
	$(PY) scripts/smoking_causal.py

# Run after `survival`, `detection`, `survival-ml` and `readmission`. About a minute. Needs Node.
fairness:
	$(PY) scripts/fairness.py

# Run after everything above.
web-data:
	$(PY) scripts/export_app_data.py

web:
	@echo "http://localhost:8000"
	$(PY) -m http.server 8000 --directory web/public

# Needs R with the survey and survival packages.
survival-r:
	Rscript scripts/check_survival.R $(NHANES_DIR)/cohort.csv reports/tables/survival_r_check.csv
	Rscript scripts/cox_diagnostics.R $(NHANES_DIR)/cohort.csv reports/tables
	$(PY) scripts/cox_diagnostic_figures.py

test:
	$(PY) -m pytest tests/ -v

app:
	$(PY) -m streamlit run app/streamlit_app.py

site:
	$(PY) scripts/export_web_model.py
	$(PY) scripts/export_distributions.py
	$(PY) scripts/build_site.py

serve: site
	@echo "http://localhost:8000"
	$(PY) -m http.server 8000 --directory site

clean:
	rm -f models/*.pkl models/*.npz reports/figures/0[1-8]*.png
	find reports/tables -type f ! -name 'survival_*' ! -name 'cox_*' ! -name 'population_*' ! -name 'adjusted_*' ! -name 'detection_*' ! -name 'readmission_*' ! -name 'smoking_*' ! -name 'fairness_*' -delete
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
