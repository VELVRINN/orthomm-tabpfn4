.PHONY: audit-secrets figures verify dashboard

PYTHON ?= $(if $(wildcard .venv/bin/python3),.venv/bin/python3,python3)

audit-secrets:
	@echo "Checking .gitignore patterns & secret hygiene..."
	@grep -q "^\.env$$" .gitignore
	@grep -q "data/raw/" .gitignore
	@grep -q "data/hf_cache/" .gitignore
	@grep -q "data/multabench_cache/" .gitignore
	@grep -q "data/strable_cache/" .gitignore
	@grep -q "results/cache/" .gitignore
	@echo "Scanning project files for literal API keys or tokens..."
	@if grep -rnE "(AIza[0-9A-Za-z_-]{20,}|AQ\.Ab[0-9A-Za-z_-]{20,}|TABPFN_TOKEN=[A-Za-z0-9]|HF_TOKEN=hf_[A-Za-z0-9])" orthomm src kaggle_kernels app .streamlit docs tests pyproject.toml README.md 2>/dev/null; then \
		echo "ERROR: Potential secret found in tracked source files!"; exit 1; \
	fi
	@echo "OK: zero secrets, raw caches strictly gitignored."

figures:
	@echo "=== Regenerating forensic cards, hero GIF, and 6 300-DPI figures (0 API tokens) ==="
	PYTHONPATH=. OMP_NUM_THREADS=1 $(PYTHON) src/polish_forensic_cards.py
	PYTHONPATH=. OMP_NUM_THREADS=1 $(PYTHON) src/make_forensic_gif.py
	PYTHONPATH=. OMP_NUM_THREADS=1 $(PYTHON) src/make_figures.py

verify: audit-secrets
	@echo "=== Running py_compile & pytest (OMP_NUM_THREADS=1, 0 paid TabPFN API tokens) ==="
	OMP_NUM_THREADS=1 $(PYTHON) -m py_compile orthomm/*.py src/*.py app/*.py tests/*.py
	PYTHONPATH=. OMP_NUM_THREADS=1 $(PYTHON) -m pytest -W error::DeprecationWarning -q tests/

dashboard:
	OMP_NUM_THREADS=1 $(PYTHON) -m streamlit run app/holly_sorting_room.py
