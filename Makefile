.DEFAULT_GOAL := help
PYTHON := uv run python
UV     := uv

.PHONY: help install install-dev test test-integration lint format typecheck \
        clean docs serve-docs pre-commit secrets-baseline

help:           ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Environment ──────────────────────────────────────────────────────────────
install:        ## Install production dependencies only
	$(UV) sync

install-dev:    ## Install all dependencies including dev, docs, notebooks
	$(UV) sync --extra dev --extra docs --extra notebooks
	$(UV) run pre-commit install --install-hooks
	@echo "✓ Dev environment ready"

# ── Tests ─────────────────────────────────────────────────────────────────────
test:           ## Run unit tests (no integration, no slow)
	$(UV) run pytest -m "not integration and not slow"

test-all:       ## Run all tests including slow and integration (requires credentials)
	$(UV) run pytest

test-cov:       ## Run unit tests with HTML coverage report
	$(UV) run pytest -m "not integration and not slow" \
		--cov=dee --cov-report=html --cov-report=term-missing
	@echo "Coverage report: htmlcov/index.html"

# ── Code quality ─────────────────────────────────────────────────────────────
lint:           ## Run ruff lint check + mypy
	$(UV) run ruff check src/ tests/
	$(UV) run mypy src/dee

format:         ## Auto-fix lint issues and format code
	$(UV) run ruff check --fix src/ tests/
	$(UV) run ruff format src/ tests/

typecheck:      ## Run mypy type checker only
	$(UV) run mypy src/dee

pre-commit:     ## Run all pre-commit hooks against all files
	$(UV) run pre-commit run --all-files

secrets-baseline: ## Regenerate the detect-secrets baseline
	$(UV) run detect-secrets scan > .secrets.baseline
	@echo "Updated .secrets.baseline — commit this file"

# ── Docs ──────────────────────────────────────────────────────────────────────
docs:           ## Build MkDocs documentation site
	$(UV) run mkdocs build --strict

serve-docs:     ## Serve docs locally with live reload
	$(UV) run mkdocs serve

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:          ## Remove build artefacts, caches, and temporary files
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name .mypy_cache  -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name .ruff_cache  -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null; true
	rm -rf build/ dist/ htmlcov/ coverage.xml site/
	@echo "✓ Cleaned"
