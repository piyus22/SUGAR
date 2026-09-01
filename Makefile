# SUGAR — every number and figure in the repository is reproducible from `make all`.
PY ?= python3

.PHONY: help all audit train evaluate explain test app site serve clean lint

help:
	@echo "make all       reproduce every table and figure from the raw CSV"
	@echo "make audit     stage 1 — dataset forensics"
	@echo "make train     stage 2 — model comparison"
	@echo "make evaluate  stage 3 — clinical evaluation"
	@echo "make explain   stage 4 — SHAP attribution"
	@echo "make test      run the test suite"
	@echo "make app       serve the Streamlit demo"
	@echo "make site      build the static site into site/"
	@echo "make serve     build the static site and serve it locally"
	@echo "make clean     delete generated artifacts"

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
	rm -f models/*.pkl models/*.npz reports/figures/*.png reports/tables/*
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
