# CLAUDE.md

---

# SkinSure — AI-Powered Skin Disease Screening for Indian Skin Tones

> A clinical decision support system built specifically for Fitzpatrick IV–VI skin types, combining a deep learning ensemble, explainability tooling, and an agentic layer to guide patients from image capture to care.

---

## Documentation map (keep these consistent)

| File | Role |
|---|---|
| `CLAUDE.md` (this file) | **Source of truth** for conventions, commands and design invariants |
| `docs/STATE.md` | Current implementation state, known gaps, stubs, future scope |
| `docs/TECHNICAL_REFERENCE.md` | Full architecture reference: schemas, agents, xAI, ML pipeline, FL, API |
| `docs/architecture.md` | Target folder layout and import map |
| `docs/ROADMAP.md` | Phase-by-phase build plan (phases 0–12) |
| `fedler.md` | **Source of truth for federated learning and differential privacy** (overrides any other doc). **Parked 2026-11-02** pending a re-run on a different dataset |
| `paper/PUBLISHABLE_FINDINGS.md` | Results flagged as paper material, each marked PROVISIONAL or CONFIRMED. Nothing marked PROVISIONAL may be written up as an effect |
| `src/models/CLAUDE.md` | Model notebooks, training decisions, checkpoint format |
| `docs/agentops/adr/` | Architecture decision records (F1–F7); index in `README.md` |
| `QnA.md` | Learning log; not normative |

If a doc disagrees with this file or with `fedler.md`, fix the doc. When code changes the state in `docs/STATE.md`, update that file in the same change.

---

## Commands

`pyproject.toml` exists (install with `pip install -e .[dev]`), and `tests/unit/` + `tests/integration/` run today. Commands (some not available yet):

**Use the project venv, not the system Python** — `torch`, `cv2`, `anthropic` and `fastapi` are installed only in `venv/`, so the system interpreter fails at collection with `ModuleNotFoundError`. On Windows the interpreter is `./venv/Scripts/python.exe`.

```bash
# Run all tests
./venv/Scripts/python.exe -m pytest tests/

# Run a single test file
./venv/Scripts/python.exe -m pytest tests/unit/test_clinical_summarizer.py

# Run with fairness audit
./venv/Scripts/python.exe -m pytest tests/fairness/test_skin_tone_bias.py

# Start API dev server (loads the real checkpoints at startup)
./venv/Scripts/python.exe -m uvicorn api.main:app --reload

# Training (src/training/, once created)
python -m src.training.train --config src/training/configs/ensemble.yaml
python -m src.training.evaluate --fairness-audit
```

Works today:

```bash
./venv/Scripts/python.exe scripts/predict_one.py <image>     # ensemble prediction
# Real API; both the env var and the cap are required, and --case picks which
# post-processing rule to exercise (disagreement / artifact / urgent).
# summarize_one.py calls load_dotenv(override=True), so .env wins over any
# SKINSURE_API_KEY already exported in the shell.
SKINSURE_ALLOW_SPEND=1 ./venv/Scripts/python.exe scripts/summarize_one.py --case disagreement --max-usd 0.05
./venv/Scripts/python.exe scripts/evaluate_xai.py <image_dir> [--heatmap-dir DIR]   # deletion/AOPC: Grad-CAM vs external heatmaps vs random

# Paired preprocessing A/B experiments (hours on CPU; both write raw rows to .nb1out/
# and are re-runnable. The *_analyze.py scripts are pure-stdlib+numpy and instant.)
./venv/Scripts/python.exe scripts/hair_ab_experiment.py      && ./venv/Scripts/python.exe scripts/hair_ab_analyze.py
./venv/Scripts/python.exe scripts/artifact_ab_experiment.py  && ./venv/Scripts/python.exe scripts/artifact_ab_analyze.py

# Grad-CAM vs random-baseline AOPC on a stratified sample (--resume picks up a
# partial .nb1out/xai_aopc_raw.csv; --sample-csv reuses the recorded manifest so the
# image set cannot drift between runs).
./venv/Scripts/python.exe scripts/xai_aopc_experiment.py --resume --sample-csv .nb1out/xai_aopc_sample.csv
./venv/Scripts/python.exe scripts/xai_aopc_analyze.py
```

### Model checkpoints

The three `.pth` checkpoint files (~240 MB total) are **gitignored** and stored in a
private S3 bucket. They were never committed to git history.

```bash
# First-time setup or refresh (requires AWS CLI v2 + read access to the bucket):
CHECKPOINTS_S3_URI=s3://skinsure-models-<yourname>/checkpoints/ bash scripts/deploy/sync_checkpoints.sh

# CI downloads them from S3 before `docker build` (see .github/workflows/deploy.yaml).
# Tests that need real checkpoints skip automatically when the files are absent.
```

### Deployment (Phase 3+)

```bash
# CI/CD is automatic: push to main → test → build → ECR → staging → (approve) → prod.
# Rollback via workflow_dispatch: pick a SHA and target (staging/prod).
# Manual deploy on EC2 (via SSM Session Manager):
/opt/skinsure/ec2_deploy.sh <sha> <env>   # env = staging | prod

# EC2 instance setup (run once as root):
bash infra/ec2/setup.sh

# Key files:
#   infra/caddy/Caddyfile          — reverse proxy config (auto-TLS)
#   infra/aws/*.json               — IAM policies (ACCOUNT_ID placeholders)
#   infra/ec2/setup.sh             — instance bootstrap (Docker, Caddy, swap)
#   scripts/deploy/ec2_deploy.sh   — per-deploy: SSM secrets, pull, compose, health check
#   docker/docker-compose.prod.yaml — parameterised staging/prod compose
```

---

## Design Invariants

- **LLM interprets; Python decides.** The LLM proposes severity; deterministic rules in `severity_triage.py` override it. Never let the LLM have the final word on urgent/non-urgent.
- **Context builder is deterministic; summarizer is not.** All clinical reasoning lives inside the LLM with a constrained system prompt. `build_context()` only formats — no interpretation. **Spell out counts the LLM would otherwise guess:** given a bare `agreement_score` of `0.33` it stated "the two models agree" (wrong in both live runs that exposed it), so the line now reads `"1 of 3 models agree with the primary label (score 0.33, low tier)"`. A derived figure in the context needs its denominator, not just its value.
- **Fairness is a first-class CI check.** Per-Fitzpatrick-subtype accuracy must be tested on every model update.
- **Uploaded images are never used for training.** They are kept only for the patient's own history (`GET /history`).
- **Secrets never touch git or images.** `.env` locally (gitignored), a secret manager in the cloud.
- **Three different test sets are in play and must never be compared with each other:** 997 images (the federated-learning split, `fedler.md`), 727 (the paper's contaminated test set) and 565 (the same set after pHash de-duplication removed 162, the primary basis for reported metrics). Always state which one a figure comes from.
- **Checkpoint generations must never be mixed across backbones.** The app loads v2 retrains exclusively.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM Agent | Anthropic Claude (via `anthropic` async SDK) |
| API | FastAPI + Pydantic v2 |
| Config | YAML + `pydantic-settings` |
| ML Frameworks | PyTorch, timm |
| Model Backbones | EfficientNet-B1, ConvNeXt-Tiny, Swin-Tiny |
| xAI | Grad-CAM first; SHAP, LIME later (planned) |
| Federated learning | Flower (`flwr`) FedAvg — Phases 0–2 done; see `fedler.md` |
| Differential privacy | Deferred to Phase 3 — see `fedler.md` |
| Containerisation | Docker + docker-compose |
| CI/CD | GitHub Actions → ECR → SSM → EC2 |
| Reverse proxy | Caddy (auto-TLS via Let's Encrypt) |
| Infrastructure | EC2 t3a.large, ap-south-1; IAM policies in `infra/aws/` |

---

*For implementation state and known gaps see `docs/STATE.md`. For the full architecture reference see `docs/TECHNICAL_REFERENCE.md`. For the target layout see `docs/architecture.md`; for the build plan see `docs/ROADMAP.md`; for federated learning see `fedler.md`. Domain knowledge on Indian skin tones and regional conditions is still to be written in `docs/indian_skin_tones.md`.*
