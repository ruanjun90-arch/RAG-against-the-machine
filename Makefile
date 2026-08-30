.PHONY: install run debug clean lint lint-strict

install:
	uv sync

run:
	uv run python -m rag_against_the_machine

debug:
	uv run python -m pdb -m rag_against_the_machine

clean:
	rm -rf .venv .ruff_cache .pytest_cache build dist *.egg-info
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports
