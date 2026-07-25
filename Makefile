.ONESHELL:
ENV_PREFIX := $(shell [ -x .venv/bin/python ] && echo ".venv/bin/")
project_name := tf_parallelism_planner

.PHONY: help
help:             ## Show this help.
	@echo "Usage: make <target>"
	@echo ""
	@echo "Targets:"
	@fgrep "##" Makefile | fgrep -v fgrep

.PHONY: show
show:             ## Show the current environment.
	@echo "Current environment:"
	@echo "Running using $(ENV_PREFIX)"
	@$(ENV_PREFIX)python -V

.PHONY: virtualenv
virtualenv:       ## Create the .venv with uv.
	uv venv .venv --python 3.12

.PHONY: install
install:          ## Install project + test dependencies into .venv (creates it first if missing).
	@[ -x .venv/bin/python ] || $(MAKE) virtualenv
	uv pip install --python .venv -r requirements.txt -r requirements-test.txt

.PHONY: tf-planner
tf-planner:          ## Run the tensor-parallelism Streamlit planner (D4).
	uv run --python .venv streamlit run src/$(project_name)/app.py

.PHONY: test
test:             ## Run the test suite.
	uv run --no-project --python .venv pytest tests/ -v

.PHONY: charts
charts:           ## Regenerate mgpu_bench slide PNGs from results/*.json.
	uv run --no-project --python .venv python src/mgpu_bench/charts.py

.PHONY: clean
clean:            ## Remove caches and build artifacts.
	@find . -name '*.pyc' -exec rm -f {} +
	@find . -name '__pycache__' -exec rm -rf {} +
	@find . -name 'Thumbs.db' -exec rm -f {} +
	@find . -name '*~' -exec rm -f {} +
	@rm -rf .cache .pytest_cache .mypy_cache build *.egg-info htmlcov

# __author__ = 'saradindusengupta'
