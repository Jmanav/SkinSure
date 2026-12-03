# Implementation State

> Last updated: 2026-12-03

## Production Plan Status

See `docs/PRODUCTION_PLAN.md` for the full plan.

### P0: Fix Existing Gaps — DONE

- [x] `torchvision` added to `pyproject.toml` core deps
- [x] `matplotlib` moved to dev extras
- [x] `.gitignore` updated (`*.egg-info/`)
- [x] `api/main.py` calls `load_dotenv(override=True)` in lifespan
- [x] `scripts/replay_traces.py` uses project-relative manifest path

### P1: Graceful Degradation — DONE

- [x] `src/agents/template_summary.py` — deterministic fallback (malignant→urgent, else→monitor, never routine)
- [x] `src/agents/circuit_breaker.py` — opens after 3 failures in 60s, cools down in 120s
- [x] `src/agents/orchestrator.py` — wired: LLM fail → template fallback, circuit breaker, degraded flag
- [x] `api/schemas/responses.py` — `degraded: bool` on PredictResponse
- [x] Tests updated to expect 200+degraded instead of 502

### P2: Observability — DONE

- [x] Tracer initialised from `observability.yaml` in API lifespan
- [x] Tracer passed through `app.state.tracer` → `run_screening`
- [x] PII-safe span attributes via allowlist (`src/observability/redaction.py`)
- [x] Spans: quality_gate, ensemble, explainer, summarizer (source+degraded), triage (rules_fired+escalated)

### P3: Evals & Ship Gates — DONE

- [x] `src/eval/metrics_classifier.py` — confusion matrix, per-class sensitivity/specificity, macro-F1, ECE, bootstrap CIs
- [x] `src/eval/checks_summary.py` — JSON validity, faithfulness, safety rules, no-treatment, no-PII
- [x] `src/eval/synthetic_patient.py` — test data builders
- [x] `configs/ship_gates.yaml` — versioned thresholds (melanoma sens ≥0.90, macro-F1 ≥0.80, ECE ≤0.05)
- [x] Tests in `tests/unit/test_eval_metrics.py`, `tests/unit/test_checks_summary.py`

### P4: Guardrails — DONE

- [x] `src/guardrails/input_guards.py` — NFKC normalization, control/zero-width strip, instruction injection detection, length cap, XML wrapping
- [x] Input guards on `patient_name` (120 char cap) and `patient_location` (200 char cap) via `sanitize_short_field`
- [x] `src/guardrails/output_guards.py` — faithfulness check, no-treatment check, no-PII check, run_all_guards
- [x] Output guards wired into orchestrator — guard failure → template fallback
- [x] Tests in `tests/guardrails/test_input_guards.py`, `tests/guardrails/test_output_guards.py`

### P5: RAG — DONE

- [x] `src/rag/store.py` — ChromaDB wrapper (local, embedded, zero cost)
- [x] `src/rag/embeddings.py` — sentence-transformers (all-MiniLM-L6-v2), cached after first load
- [x] `src/rag/retriever.py` — hybrid BM25 + semantic search with reciprocal rank fusion
- [x] `src/agents/treatment_advisor.py` — RAG-augmented agent with citation grounding
- [x] `data/rag/corpus/guidelines.yaml` — 12 entries covering all 5 conditions + skin of colour
- [x] `data/rag/corpus/patient_faq.yaml` — 10 patient FAQ entries
- [x] `scripts/ingest_rag_corpus.py` — corpus loader
- [x] `pyproject.toml` — `rag` optional dep group (chromadb, sentence-transformers)
- [x] Tests in `tests/unit/test_bm25.py`
- [x] Retriever wired into orchestrator — runs after triage when `advice_allowed=True`
- [x] `TreatmentInfo` schema on `PredictResponse` — returned inline with screening result
- [x] API lifespan loads retriever from persisted ChromaDB (graceful skip if deps missing)
- [x] Tests in `tests/unit/test_treatment_wiring.py` (5 tests)
- [x] `POST /treatment-info` standalone endpoint — condition + severity → treatment info from RAG
- [x] Rejects urgent severity (422), 503 when retriever unavailable
- [ ] RAG eval (retrieval accuracy, citation grounding)

### P6: Docker & Deploy — DONE

- [x] `docker/Dockerfile` — multi-stage, CPU-only PyTorch, non-root user, healthcheck
- [x] `docker/docker-compose.yaml` — local dev compose (Langfuse placeholder commented)
- [x] `deploy/ec2_setup.sh` — EC2 bootstrap: Docker + nginx reverse proxy + systemd service
- [x] `.dockerignore` — excludes venv, .git, tests, docs, data/raw, etc.
- [x] Health endpoint enhanced with git_sha + prompt_version

### P7: CI/CD — DONE

- [x] `.github/workflows/ci.yaml` — lint + test on PR (CPU-only PyTorch, `-m "not slow"`)
- [x] `.github/workflows/eval.yaml` — manual dispatch eval pipeline (placeholder scripts)
- [x] `Makefile` — local targets: test, lint, eval-free, eval-paid, docker-build, docker-run

### Deployment Plan Alignment (DEPLOYMENT_PLAN.md)

The existing P6/P7 were preliminary; `DEPLOYMENT_PLAN.md` is now the source of truth for production deployment.

| Phase | Status | Notes |
|---|---|---|
| Phase 1: Model weights out of git | **Merged** | `scripts/deploy/sync_checkpoints.sh` added |
| Phase 2: Container | **Merged** | Dockerfile layer order, --workers 1, docker-compose.prod.yaml |
| Phase 3: CI/CD + EC2 | **Merged** | deploy.yaml, ec2_deploy.sh, Caddyfile, IAM policies, EC2 setup |
| Phase 4: Template fallback | **Done** | template_summary.py + circuit breaker + orchestrator fallback |
| Phase 5: Login, limits, history | **Merged** | Auth middleware, rate limits, history endpoints, DynamoDB/S3 |
| Phase 6: Operations + feedback | **Merged** | Structured logging, feedback endpoint, uptime monitoring |
| Phase 7: Docs + load test | **Done** | Locust load test, ops runbook, OpenAPI enhancements |

### Deployment Phase 6: Operations & Feedback — DONE

- [x] `api/logging_config.py` — structured JSON logging (`JSONFormatter`), CloudWatch-ready single-line JSON
- [x] `configure_logging()` wired into API lifespan (JSON in prod, human-readable in dev)
- [x] `api/schemas/feedback.py` — `FeedbackRequest` (up/down + comment), `FeedbackResponse`
- [x] `api/data/feedback.py` — `FeedbackStore` protocol, `InMemoryFeedbackStore`, `DynamoDBFeedbackStore`
- [x] `POST /feedback` endpoint — stores rating + comment linked to request_id and git_sha
- [x] `.github/workflows/uptime.yml` — 15-min health check (staging + prod), auto-opens GitHub Issue on failure (with dedup)
- [x] Tests in `tests/unit/test_feedback.py` (7 tests: 4 feedback, 3 JSON formatter)

### Deployment Phase 7: Docs & Load Test — DONE

- [x] `tests/load/locustfile.py` — Locust load test: health (weight 3), feedback (weight 2), predict (weight 1)
- [x] `pyproject.toml` — `load = ["locust"]` optional dependency group
- [x] `docs/RUNBOOK.md` — operations runbook (deploy, rollback, incidents, secrets, scaling, commands)
- [x] OpenAPI docs: `HealthResponse` model, endpoint summaries/descriptions/tags/error responses
- [x] `api/schemas/responses.py` — `ReleaseID`, `HealthResponse` models with examples

## Test Count

- **541+ tests** — 0 failures
- Slow tests (checkpoint loading) deselected with `-m "not slow"`

## Known Gaps

- `eval.yaml` has placeholder script references (`scripts/run_classifier_eval.py`, `scripts/check_gates.py`)
- Langfuse integration commented out in docker-compose
- `deploy/ec2_setup.sh` uses nginx (HTTP only); replaced by `infra/ec2/setup.sh` using Caddy (auto-TLS) in Phase 3
- `summary_source` ("llm" | "template") not exposed on `PredictResponse`
