.PHONY: install run debug clean lint lint-strict

install:
	uv sync

run:
	uv run python -m student index

debug:
	uv run python -m pdb -m student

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
