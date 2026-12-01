.PHONY: install dev lint format test eval run clean

install:
	python -m pip install -r requirements.txt

dev:
	python -m pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest --cov=src --cov-report=term-missing --cov-fail-under=85

eval:
	python scripts/evaluate_georef.py

run:
	DEMO_MODE=1 uvicorn disaster_ai.api:app --host 127.0.0.1 --port 8000

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov artifacts
