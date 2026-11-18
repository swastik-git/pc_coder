.PHONY: install lint typecheck test check eval

install:
	python -m pip install -e ".[dev]"

lint:
	python -m ruff check src tests

typecheck:
	python -m mypy

test:
	python -m pytest -q

check: lint typecheck test

# Real model calls: a few cents. Needs a configured .env.
eval:
	python -m pcoder --eval
