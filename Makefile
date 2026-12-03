# SkinSure — project-level make targets
# CI runs on Linux with plain `python`; local dev uses the Windows venv.

VENV_PYTHON = ./venv/Scripts/python.exe

.PHONY: test lint eval-free eval-paid docker-build docker-run rag-ingest

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------
test:
	$(VENV_PYTHON) -m pytest tests/ -m "not slow"

# ---------------------------------------------------------------------------
# Linting
# ---------------------------------------------------------------------------
lint:
	$(VENV_PYTHON) -m ruff check .
	$(VENV_PYTHON) -m ruff format --check .

# ---------------------------------------------------------------------------
# Evaluation (classifier & gates)
# ---------------------------------------------------------------------------
eval-free:
	$(VENV_PYTHON) scripts/check_gates.py --results data/eval/results.json

eval-paid:
	@echo "Paid eval (summarizer + treatment advisor) not yet automated"

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
rag-ingest:
	$(VENV_PYTHON) scripts/ingest_rag_corpus.py

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------
docker-build:
	docker build -f docker/Dockerfile -t skinsure .

docker-run:
	docker run --env-file .env -p 8000:8000 skinsure
