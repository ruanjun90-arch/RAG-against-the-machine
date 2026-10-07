.PHONY: install run debug clean lint lint-strict

ifneq ($(wildcard /goinfre/$(USER)),)
export UV_CACHE_DIR ?= /goinfre/$(USER)/uv-cache
export HF_HOME ?= /goinfre/$(USER)/hf-cache
endif

install:
	uv sync

run:
	uv run python -m src index

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .venv .ruff_cache .pytest_cache build dist *.egg-info .mypy_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports
