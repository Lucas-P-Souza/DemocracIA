.PHONY: setup lint test smoke ingest index eval app web build-front

setup:
	uv sync
	pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src/

test:
	uv run pytest tests/

smoke:
	uv run python scripts/smoke_test.py

ingest:
	uv run python -m democracia.cli ingest

index:
	uv run python -m democracia.cli index

eval:
	uv run python eval/run_retrieval_eval.py

app:
	uv run streamlit run src/democracia/app/Home.py

web:
	uv run uvicorn democracia.api.app:app --host 127.0.0.1 --port 8000

build-front:
	cd frontend && npm install && npm run build

