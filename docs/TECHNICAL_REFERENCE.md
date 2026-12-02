# Technical Reference

Full architecture reference for SkinSure. See `CLAUDE.md` for conventions and commands; see `docs/STATE.md` for implementation state and known gaps.

---

## System Architecture

```
User (Web App)
      │
      ▼
[FastAPI Backend]
      │
      ├── POST /predict ──► [Preprocessing Pipeline]
      │                           │
      │                    [Ensemble Model]
      │                    EfficientNet + ConvNeXt + Swin
      │                           │
      │                    [xAI Layer]
      │                    Grad-CAM / SHAP / LIME
      │                           │
      │                    [Orchestrator Agent]
      │                           │
      │              ┌────────────┼────────────┐
      │              ▼            ▼            ▼
      │     [Clinical        [Severity     [Treatment
      │      Summarizer]      Triage]       Advisor]
      │              │            │            │
      │              └────────────┼────────────┘
      │                           ▼
      │                   [Router]
      │              ┌────────────┴────────────┐
      │              ▼                         ▼
      │     [Pharmacy Locator]        [Doctor Referral]
      │
      └── GET /history ──► [Patient Records]
```

---

## Schema Layer (`api/schemas/`)

`PatientMetadata` enforces the Fitzpatrick IV–VI gate at the boundary — any image from a Fitzpatrick I–III patient is rejected with a clear validator error before reaching the model. Fields: `patient_id`, `patient_name`, `patient_age` (0–120), `patient_sex`, `fitzpatrick_type`, `patient_location` (optional), `current_season` (optional), `body_area`, `symptom_duration_days`, `medical_history` (list), `is_spreading_rapidly` (bool, default False). Enums: `Sex`, `Season`, `BodyArea`, `FitzpatrickType`.

`ClinicalSummary` fields: `severity` (`routine` / `monitor` / `urgent`), `summary`, `recommended_action`, `confidence_level` (`high` / `moderate` / `low`), `confidence_caveats`, `recapture_needed`, `immediate_referral`. Its `@model_validator` enforces `urgent → immediate_referral` at the Pydantic level, so the safety constraint is checked in two places: the LLM system prompt and the schema validator.

`Predictions` labels are the `DiseaseClass` enum (exact checkpoint strings: `Basal_Cell_Carcinoma`, `Eczema`, `Keratosis`, `Melanoma`, `Tinea`); confidences and `agreement_score` are bounded 0–1, and the secondary label must differ from the primary with confidence ≤ primary. `SkinEnsemble` refuses checkpoints whose classes are not exactly that set.

`XAISummary` fields: `focus_description` (`FocusRegion` enum: `lesion_centre`, `lesion_border`, `diffuse`, `background_skin`, `artifact`, `unknown`), `boundary_alignment` (`BoundaryAlignment`: `good`, `partial`, `poor`, `unknown`), `artifact_flag`. A validator requires `artifact_flag=True` when focus is `artifact`.

`Predictions.class_probabilities` is an **optional** `dict[str, float] | None` holding the full 5-class ensemble distribution (populated by `SkinEnsemble.predict()`; validated to be exactly the 5 `DiseaseClass` keys with values in [0,1] when present). It exists because the top-2 fields cannot express p(melanoma) when melanoma ranks third or lower. Read it through `Predictions.probability_of(label)`, which falls back to the top-2 fields and returns `None` when the probability is genuinely unavailable — so callers degrade gracefully rather than guessing.

`Predictions.confidence_tier()` maps `agreement_score` (a fraction of 3 models: 0 / 0.33 / 0.67 / 1.0) to `"high"` (all three agree) / `"moderate"` (two agree) / `"low"` (otherwise) — use this method rather than replicating the threshold logic.

---

## Clinical Summarizer (`src/agents/clinical_summarizer.py`)

Two-phase design — `build_context()` is pure Python (no LLM, and it deliberately omits `patient_name`), `summarize()` is async and calls the Anthropic API (model, `max_tokens` and `effort` come from `configs/agents.yaml`; the client is injectable for tests). **No `temperature`:** sampling params are rejected on Haiku 5.5 and are a 400 on every model from API version `2026-10-21`, so `output_config={"effort": ...}` is the depth/cost control instead. Thinking is on by default on this model, so `max_tokens` has to cover thinking plus the JSON body — too low a value truncates the response and fails parsing. Post-processing in `summarize()` runs after the LLM response:
1. If `xai_summary.artifact_flag`: downgrade `confidence_level` one tier via `_TIER_DOWN` and force `recapture_needed = True`.
2. If `confidence_tier() == "low"` and no caveat already mentions "model disagreement": append the standard caveat string.

The LLM is instructed to return **JSON only** — no markdown, no preamble. Parsing or schema failures raise `ValueError` with the raw response included for debugging.

---

## Config System (`src/utils/config.py`)

`get_settings()` and `get_model_config()` are `lru_cache`-wrapped — call them freely; each reads its YAML only once. `get_checkpoint_paths()` returns a `CheckpointPaths` resolved against the project root (it imports `ensemble` lazily because that pulls in torch). `Settings` is a `BaseSettings` subclass, so environment variables can override YAML values if needed.

---

## ML Pipeline

| Step | Module | Purpose |
|---|---|---|
| Quality check | `quality_check.py` | Reject images under 200px (short side) or nearly featureless; warn on borderline blur |
| Hair removal | `hair_removal.py` | DullRazor-style black-hat + inpainting (off by default — measured harmful, gap 3) |
| Artifact removal | `artifact_removal.py` | Inpaint pen ink, bubbles/glare, ruler lines (off by default — measured inert on the 565 set, gap 4) |
| Color normalization | `color_normalization.py` | Shades-of-Gray (off by default) |
| Augmentation | `augmentation.py` | Tone-aware augmentation for training |

`preprocess(image)` (in `pipeline.py`) orients the image (EXIF), runs the quality gate, then the enabled pixel-changing steps in the order hair → artifacts → colour, and returns a `PreprocessResult` (`image`, `quality`, `steps_applied`, `notes`). A rejected image comes back with `quality.ok == False` and patient-readable `quality.reasons`; borderline blur adds a `quality.warnings` entry instead. **The models were trained with only resize + ImageNet normalisation, so all three pixel-changing steps are off by default** (`configs/preprocessing.yaml`); enable one only after comparing predictions with and without it on a held-out set. Thresholds come from a 1,500-image sample of the raw dataset: short side ≥ 200px; blur (Laplacian variance) rejects below 5 and warns below 15. A higher blur cut-off would reject BCC and Melanoma images far more often than Eczema or Tinea (about 18% / 9% vs 1% / 0.3% at 15), so it is kept low. Shades-of-Gray can flatten genuine skin-tone colour, which matters for Fitzpatrick IV–VI.

The Fitzpatrick IV–VI gate is enforced by `PatientMetadata`; an image-based `skin_tone_classifier.py` is future scope.

Ensemble voting: weighted average across EfficientNet (texture), ConvNeXt (varied lighting), Swin Transformer (global lesion context), with weights from `configs/models.yaml`. `agreement_score` = fraction of the three models whose top-1 matches the ensemble top-1; it is passed to the summarizer, and low agreement triggers explicit uncertainty flagging.

Classes (5), in model index order (alphabetical, as stored in each checkpoint's `classes`): Basal_Cell_Carcinoma, Eczema, Keratosis, Melanoma, Tinea. See `src/models/CLAUDE.md` for training details and sensitivity targets.

---

## Agentic Layer

| Agent | File | Status |
|---|---|---|
| Orchestrator | `src/agents/orchestrator.py` | **Implemented** (`run_screening`; router to later agents still to come) |
| Clinical Summarizer | `src/agents/clinical_summarizer.py` | **Implemented** |
| Severity Triage | `src/agents/severity_triage.py` | **Implemented** |
| Treatment Advisor | `src/agents/treatment_advisor.py` | Stub |
| Doctor Referral | `src/agents/doctor_referral.py` | Stub |
| Pharmacy Locator | `src/agents/pharmacy_locator.py` | Stub |

### Severity Triage

Hard overrides (`triage(predictions, summary, patient) -> TriageResult`; thresholds 0.40 in `severity_triage.py`): melanoma at any moderate+ confidence → `urgent`; model confidence < 40% → block, request re-capture; rapidly spreading infection (`patient.is_spreading_rapidly` and an infection class — currently Tinea) → `urgent`. Rules only escalate or block, never downgrade; escalation and the infection rule are skipped when the result is blocked. Urgent cases must never receive self-treatment advice (the router suppresses the treatment advisor).

**Rule F4 (prototype, OFF by default)** — Rule 2 gates on `primary_label`, the argmax, so a melanoma ranked second can never reach it *at any threshold*; all three melanomas the shipped ensemble misses are exactly that shape (`.nb1out/weighting_melanoma_misses.csv`: p(mel) = 0.343, 0.369, 0.064). Rule F4 escalates when melanoma is **not** top-1 but `p(melanoma) >= ranked_melanoma_min_confidence`, reading the new optional `Predictions.class_probabilities` via `probability_of()`; with that field absent the rule falls back to the top-2 fields and simply does not fire for a melanoma ranked third or lower, i.e. today's behaviour. It only escalates, is skipped when blocked, and logs a distinct `reasons` entry ("melanoma ranked below top-1 at probability ...").

Threshold **0.31**, chosen on the 748-image **validation** split (202 melanoma): the lowest threshold recovering all 3 non-argmax validation melanomas at **zero** false escalations on the 546 non-melanoma validation images (the zero-cost plateau is 0.31–0.35; at 0.36 recall drops to 1). Frozen, then applied to test (565 images, 124 melanoma): recovers **2 of 3** known misses for **1** false escalation (0.23% of non-melanoma). The p=0.064 case is unreachable at any usable threshold. Note 0.30 was fitted to those 3 test cases; validation agrees it is roughly right but puts the clean cut one step higher (0.30 costs 1 false flag on validation). **Effect size is tiny — 3 validation and 3 test melanomas cannot establish this is a net safety gain**, which is why it ships off. Sweep: `.nb1out/f4_threshold_sweep_val.csv`. Enable with `triage.escalate_on_ranked_melanoma: true` in `configs/agents.yaml`.

---

## xAI (`src/explainability/`)

**Why Grad-CAM runs on `/predict` and SHAP does not.** The choice is about latency and output shape, **not** about which method explains these models better — that has never been measured (gap 10), so this is a design decision held under review, not a finding.

1. **Latency.** Grad-CAM is one forward + one backward pass per backbone: ~5.0 s mean for the whole ensemble on the dev CPU over 15 real photos (up to 15.7 s; an earlier 2.3 s figure came from a single synthetic image). SHAP's patch/kernel approaches need hundreds to thousands of forward passes per image, which is minutes on CPU. `/predict` is synchronous and a patient waits on it, so the live path takes the cheap method.
2. **Output shape.** `XAISummary` needs a spatial map ("where did the model look") reducible to focus region, boundary alignment and artifact presence. Grad-CAM yields a dense 7×7 spatial map natively; SHAP yields per-patch attributions that would need their own conversion to a spatial map first.
3. **Already hooked into these backbones.** Per-architecture target layers are solved in `gradcam.py`, including Swin's NHWC transpose — work that any replacement method would have to redo.

So SHAP is deferred to `/explain` (not yet built): the slow, thorough method for a second opinion, the fast one in the live path. **Do not read this as Grad-CAM being the more faithful method.** `scripts/evaluate_xai.py` is the harness that would settle it — it scores Grad-CAM, any external heatmap (e.g. SHAP `.npy`) and a random baseline under one identical procedure, on the principle that a method which does not beat random explains nothing. It has never been run (gap 10). **The Grad-CAM-vs-random half of that question is now answered by a different harness** (`paper/experiments/07_xai_aopc_gradcam_vs_random.py`, run on a T4): Grad-CAM beats the structure-matched random baseline by +0.1266 AOPC, p < 0.0001, 127/150 wins. So Grad-CAM does explain something. **The SHAP comparison is deferred, by decision (2026-11-03), not pending.** It would be the thing that could overturn the `/predict` choice, but nothing is blocked on it: Grad-CAM has a positive faithfulness result, SHAP is not installed, and `/explain` — the endpoint it would serve — does not exist. The work if it is ever picked up: re-score the `xai-shap` notebooks' maps with `evaluate_xai.py` so both methods are measured under one identical procedure, then decide whether SHAP earns its integration cost. Until then this section stands as a **latency and output-shape decision with a measured faithfulness floor**, which is a materially stronger position than it was before gap 10 was measured. SHAP is not installed (absent from `pyproject.toml` and the venv), and the `xai-shap` notebooks used a different blanking baseline in each, so their AOPC figures are not comparable until re-scored with this harness.

- **Grad-CAM** — **implemented**: per-backbone maps averaged with the ensemble weights, converted to `XAISummary` (focus, boundary alignment, artifact flag) before reaching the summarizer. Grad-CAM++ is not implemented.
- **SHAP** — feature-level patch attribution (planned in-repo; prototype notebooks exist on the teammate's `xai-shap` branch; intended for `/explain`, not the `/predict` path)
- **LIME** — superpixel local explanations; validates model attends to lesion, not background

---

## API Endpoints (planned)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Image + metadata → `ClinicalSummary` |
| `POST` | `/explain` | Prediction → xAI heatmap report |
| `GET` | `/history` | Retrieve patient history |
| `POST` | `/history` | Save consultation record |
| `GET` | `/health` | Service health check |

---

## Federated Learning — Phases 0–2 Complete

`src/training/train_utils.py` provides the reusable training loop. `src/federated/client.py` and `server.py` implement the Flower `NumPyClient`/`ClientApp`/`ServerApp`. `scripts/run_fl_simulation.py` runs the full FL simulation using `fl.simulation.start_simulation()` with a `FedAvgWithCheckpoint` strategy (subclass that captures aggregated parameters). Canonical data splits live in `data/splits/` (global test set, trainable pool, IID and non-IID hospital shards for 3 clients).

**Results (EfficientNet-B1 only), both on the held-out 997-image global test set:**

| Metric | Centralized | Federated | Gap |
|---|---|---|---|
| Test accuracy | 83.15% | 79.94% | -3.21% |
| Melanoma sensitivity | 98.32% | 97.06% | -1.26% |
| BCC sensitivity | 91.16% | 90.61% | -0.55% |
| Composite | 0.9162 | 0.8999 | -0.0163 |

The accuracy loss concentrates in Keratosis (70.10% → 56.70%); safety-critical classes hold. Per-client validation metrics run ~2 points optimistic versus this test set — always quote the global test numbers.

**Remaining:** Keratosis regression, differential privacy (Phase 3), ConvNeXt/Swin FL (Phase 4), Fitzpatrick fairness eval (Phase 5). Full details and results in `fedler.md`, the source of truth.

---

## Testing (`tests/`)

```bash
pytest tests/unit/          # Preprocessing, model, agent, explainability
pytest tests/integration/   # End-to-end: image in → ClinicalSummary out
pytest tests/fairness/test_skin_tone_bias.py  # Per-Fitzpatrick accuracy audit
```

Fairness suite runs automatically on every PR — any regression in per-tone accuracy fails the check.
