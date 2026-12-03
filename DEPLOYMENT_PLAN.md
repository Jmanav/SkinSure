# SkinSure Deployment Plan (v2)

Last updated: 2026-12-03. The source of truth for deployment; Claude Code builds from it phase by phase.

---

## 0. The plan in plain words

SkinSure runs on **one rented AWS computer (EC2) in Mumbai**. Your laptop only writes code. When you push code, **GitHub Actions** tests and builds it, then deploys it to a **staging** copy for you to try. Once a week you click **Approve** and the same version goes to **production**, where users log in and screen their skin. Claude Haiku writes the summary; if it fails or the daily budget is used up, a simple **template summary** is shown instead.

```
Laptop ──push──▶ GitHub ──▶ GitHub Actions (test, build) ──▶ ECR (image store)
                                                     │
                                       SSM Run Command (deploy)
                                                     ▼
Users' phones ──HTTPS──▶ Caddy on EC2 (t3a.large, Mumbai)
                           ├── api.<domain>          → prod container    (127.0.0.1:8000)
                           └── staging-api.<domain>  → staging container (127.0.0.1:8001)
                                         │
              Cognito (login) · DynamoDB (history, limits, feedback) · S3 (images, model weights)
              SSM Parameter Store (secrets) · Claude Haiku API (summaries) · CloudWatch (logs)
```

---

## 1. Decisions

| Area | Decision | Status |
|---|---|---|
| Region | `ap-south-1` (Mumbai): low latency, data stays in India (DPDP) | Decided |
| Users (phase 1) | Under 50; **open sign-up; login required** for everything except `/health` | Decided |
| Server | **One EC2 `t3a.large`** (AMD, 2 vCPU, 8 GB, ~$36/month), Ubuntu 24.04, 30 GB gp3, CPU only | Default (change anytime) |
| HTTPS | **Caddy** on the instance (free automatic Let's Encrypt certificates). No ALB for now | Default |
| Environments | Staging + production on the same instance; promote the same image SHA | Decided |
| Builds and deploys | GitHub Actions → ECR → SSM Run Command. AWS access through OIDC (no stored AWS keys) | Decided |
| Model weights | **Out of git, in a private S3 bucket**; CI downloads them before `docker build` | Decided |
| Summarizer | **Claude Haiku 5.5** (`claude-haiku-5-5` in `configs/agents.yaml`). Local model: later, as an offline benchmark only | Decided |
| Fallback | Deterministic **template summary**, labelled "Basic summary", on API error, timeout, invalid output or global cap | Default |
| Limits | **5 screenings per user per day** (429 after that); **200 Claude calls per day** in total, after which the template is used | Default |
| Login | AWS Cognito (email + verification), separate user pools for staging and prod | Decided |
| History | DynamoDB (records, counters, feedback) + private S3 (images); `DELETE /me/data` | Decided |
| Secrets | SSM Parameter Store `/skinsure/{staging,prod}/*`; written to `.env` (mode 600) at deploy time | Decided |
| Releases | Weekly; hotfix any day; one-click rollback | Decided |

---

## 2. Cost estimate (under 50 users)

| Item | Monthly (USD) |
|---|---|
| EC2 t3a.large, 24/7 | ~$36 |
| Elastic IP, EBS 30 GB, S3, DynamoDB, ECR, CloudWatch | ~$5–8 |
| Claude Haiku 5.5 | ~$0.0003 per screening → ~$0.45 at 1,500 screenings |
| **Total** | **~$42–45**, mostly from AWS credits |

Replace the estimates with real numbers from traces and the AWS bill after week 1. t3a is a burstable type: if CPU stays high for long periods it costs extra, so watch CPU credits in CloudWatch.

---

## Part A: One-time manual setup (you, in AWS / GitHub / registrar)

Each step says which code phase needs it. Claude Code will remind you.

| # | Step | Needed before |
|---|---|---|
| A1 | **AWS account basics:** MFA on root; an admin identity for yourself (IAM Identity Center or an IAM user with MFA); AWS Budgets alerts at 50% and 80% of your monthly credit burn; install AWS CLI v2 on your laptop and sign in | Phase 1 |
| A2 | **Model bucket:** S3 bucket `skinsure-models-<yourname>` in ap-south-1, Block Public Access on, versioning on, default encryption on. Upload: `aws s3 sync models/checkpoints/ s3://skinsure-models-<yourname>/checkpoints/` | Phase 1 |
| A3 | **ECR:** repository `skinsure-api`, scan on push, lifecycle policy from `infra/aws/ecr-lifecycle-policy.json` | Phase 3 |
| A4 | **GitHub OIDC:** IAM identity provider `token.actions.githubusercontent.com` (audience `sts.amazonaws.com`); role `skinsure-github-deploy` with the trust and permission policies from `infra/aws/` | Phase 3 |
| A5 | **Anthropic:** two API keys (staging, prod) and a monthly spend limit in the Anthropic Console. Store them as SSM SecureString parameters `/skinsure/staging/ANTHROPIC_API_KEY` and `/skinsure/prod/ANTHROPIC_API_KEY` | Phase 3 |
| A6 | **EC2:** role `skinsure-ec2` (AmazonSSMManagedInstanceCore + AmazonEC2ContainerRegistryReadOnly + inline policy from `infra/aws/`). Launch Ubuntu 24.04 t3a.large, 30 GB gp3, that role, security group with **80 and 443 open, no port 22**. Attach an **Elastic IP**. Open a shell with *Session Manager* (no SSH) and run `infra/ec2/setup.sh`. Check that Fleet Manager shows the instance as *Managed* | Phase 3 |
| A7 | **Domain:** buy one; add DNS A records `api.<domain>` and `staging-api.<domain>` pointing to the Elastic IP. Caddy fetches HTTPS certificates automatically once DNS resolves | Phase 3 |
| A8 | **GitHub settings:** secret `AWS_DEPLOY_ROLE_ARN`; variables `EC2_INSTANCE_ID`, `CHECKPOINTS_S3_URI`, `PROD_URL`, `STAGING_URL`; Environment `production` with yourself as required reviewer; branch protection on `main` requiring the `test` check | Phase 3 |
| A9 | **Data and login resources:** run `infra/aws/create_data_resources.sh` (written in Phase 5) to create the DynamoDB tables and the history bucket. Create Cognito user pools for staging and prod in the console: email sign-in, self sign-up on, email verification, public app client (no secret) with Authorization Code + PKCE, managed login domain. Store the pool and client IDs in SSM | Phase 5 |

---

## Part B: Code phases (Claude Code)

### Progress (as of 2026-12-03)

| Phase | Status | Notes |
|---|---|---|
| 1 | **Done** | No `.pth` in git history; `scripts/deploy/sync_checkpoints.sh` added; tests already skip |
| 2 | ~80% done | `docker/Dockerfile` and `.dockerignore` exist; `GIT_SHA` build arg fix applied; needs compose prod file |
| 3 | ~20% done | `ci.yaml` (PR tests) exists; deploy workflow, Caddy setup, IAM policies, deploy script all needed |
| 4 | **Done** | `template_summary.py` + circuit breaker + orchestrator fallback + tests. Gap: `summary_source` not on API response |
| 5 | Not started | Auth, limits, history, DynamoDB, Cognito |
| 6 | ~30% done | `X-Request-ID` middleware exists; structured logs, CloudWatch, feedback endpoint, uptime workflow needed |
| 7 | Not started | Runbook, load test |

Rules for every phase:
- One branch per phase (`deploy/phase-N`) and one PR.
- Show the plan first, then edit.
- Tests pass, and `actionlint` passes for workflow changes.
- Update `CLAUDE.md` and the docs in the same phase.
- Never build Docker images on the laptop: CI builds them.

### Phase 1: Model weights out of git
- `.gitignore` already covers `models/checkpoints/**/*.pth`, `models/baselines/**/*.pth` and `models/federated/**/*.pth`. **No `.pth` files exist in git history** (verified 2026-12-03; commit `9c45266` added only `.gitkeep` and config), so no `git rm --cached` or history rewriting is needed.
- `scripts/deploy/sync_checkpoints.sh` downloads the weights from `$CHECKPOINTS_S3_URI` for local development.
- The real-checkpoint integration test **skips** when the files are absent.
- `CLAUDE.md` explains where the weights live and how to sync them.
- **Done when:** `scripts/deploy/sync_checkpoints.sh` works; `pytest tests/unit tests/integration` passes without checkpoints.

### Phase 2: Container
Existing: `docker/Dockerfile` (multi-stage, CPU-only PyTorch, non-root user, healthcheck via `urllib`), `docker/docker-compose.yaml` (local dev), `.dockerignore`. Adapt to this spec:
- Rename to `docker/Dockerfile` (keep current name). Layer order: deps → checkpoints → configs → code. 1 uvicorn worker, `api.main:app` (module-level `app` exists; do **not** use `--factory`).
- Add `GIT_SHA` **build argument** → environment variable. Fix the current bug: `api/main.py:_git_sha()` calls `git rev-parse` at runtime but `.git` is excluded from the image, so it always returns `"unknown"` in containers. The build arg replaces it. `/health` returns `{"status","git_sha","prompt_version"}`.
- `.dockerignore` already exists; verify it excludes `.env`, `.git`, notebooks, data, tests, caches.
- **Done when:** the PR's CI `docker build` passes (added in Phase 3; until then, review only).

### Phase 3: CI/CD, staging and production on EC2
Existing files: `.github/workflows/ci.yaml` (PR lint+test), `.github/workflows/eval.yaml` (manual eval), `deploy/ec2_setup.sh` (nginx-based, to be replaced with Caddy). Create new: `.github/workflows/deploy.yaml`, `scripts/deploy/ec2_deploy.sh`, `docker/docker-compose.prod.yaml`, `infra/aws/*.json`, `infra/caddy/Caddyfile`, `infra/ec2/setup.sh`. Spec:
- **Pull request (keep `ci.yaml`):** tests (CPU PyTorch, dummy `ANTHROPIC_API_KEY`); `tests/fairness` if present; `docker build` without push.
- **Push to `main`:** test → `aws s3 sync` of the checkpoints → build and push `skinsure-api:<sha>` to ECR (buildx + GHA cache) → **deploy to staging** → smoke test `STAGING_URL/health` (SHA must match) → **promote** job in Environment `production` (manual approval) deploys the **same SHA** to prod → smoke test `PROD_URL/health`.
- **`workflow_dispatch`** with inputs `sha` and `target` (staging or prod) for rollbacks.
- `ec2_deploy.sh <sha> <env>` writes `.env` from `/skinsure/<env>/`, logs in to ECR, pulls, runs `docker compose -p skinsure-<env> up -d`, waits up to 3 minutes for `/health`, rolls back to `current_tag_<env>` on failure, and prunes images older than 7 days.
- The compose file is parameterised per environment: prod on `127.0.0.1:8000`, staging on `127.0.0.1:8001` (loopback only, so the outside world reaches them only through Caddy), `mem_limit: 3g` each (peak RSS measured at **~737 MB** for ensemble + Grad-CAM on 2026-12-03; 3 GB gives 4× headroom), json-file log rotation.
- `infra/caddy/Caddyfile`: `api.<domain>` → `:8000`, `staging-api.<domain>` → `:8001`, security headers, request body limit of 10 MB. **Until Phase 5 ships, protect every path except `/health` with Caddy `basic_auth`**, so nobody can spend Claude credits before login exists.
- `infra/ec2/setup.sh` (idempotent; **replaces** the old `deploy/ec2_setup.sh` which used nginx): Docker Engine + compose plugin, AWS CLI v2, Caddy from its official apt repository, a 2 GB swap file, `/opt/skinsure`, and installing the Caddyfile.
- IAM: deploy role = ECR push + S3 read on the checkpoints bucket + `ssm:SendCommand` on this instance and `AWS-RunShellScript` + `ssm:GetCommandInvocation`. EC2 role = `ssm:GetParametersByPath` on `/skinsure/staging*` and `/skinsure/prod*`. OIDC trust allows both `ref:refs/heads/main` and `environment:production`.
- **Done when:** a merge deploys to staging automatically; approval promotes to prod; rolling back via `workflow_dispatch` works; both URLs serve HTTPS.

### Phase 4: Template fallback summary — DONE (verified 2026-12-03)
Already implemented in STATE.md P1 (Graceful Degradation). Existing code:
- `src/agents/template_summary.py` builds a `ClinicalSummary` deterministically from `Predictions` and `XAISummary`: malignant → urgent + referral, else → monitor; artifact flag and low-agreement caveats preserved.
- `src/agents/orchestrator.py` falls back to the template on API error, timeout, JSON/schema failure, output-guard failure, or circuit breaker open. Sets `summary_source="template"` and `degraded=True` on the result.
- `api/schemas/responses.py` exposes `degraded: bool` on `PredictResponse`.
- **One gap remaining:** the plan calls for `summary_source: "llm" | "template"` on the API response so the frontend can show "Basic summary". Currently only `degraded: bool` is exposed; `summary_source` exists on the orchestrator `ScreeningResult` but is not passed through to `PredictResponse`. Add `summary_source` to `PredictResponse` in Phase 5 or as a quick follow-up.
- Tests cover fallback triggers (502 → template, circuit open → template, guard fail → template).
- **Done when (original):** with no API key, `/predict` still returns a valid summary labelled template. ✅ Already passes.

### Phase 5: Login, limits and history
- `api/middleware/auth.py`: validate Cognito access tokens against the pool's JWKS (cached; check `iss`, `token_use=access`, `client_id`, `exp`). One dependency, `get_current_user`, returns `user_id`. Every route except `/health` requires it; failures return 401. Never log tokens.
- Limits (in `configs/app.yaml`; counters in DynamoDB with a TTL): 5 screenings per user per day → 429 with a friendly message; 200 Claude calls per day in total → template summary from then on. (Uploads over 10 MB → 413 is **already enforced** in `api/main.py`.)
- History: `POST /history` and `GET /history` scoped to `user_id` (metadata in DynamoDB, images in a private SSE-encrypted S3 bucket); `DELETE /me/data` removes all of the user's records and images.
- `infra/aws/create_data_resources.sh` creates the tables and bucket per environment; add the matching EC2 role permissions.
- Remove the Caddy `basic_auth` added in Phase 3.
- Tests use a locally signed fake JWKS and moto: valid, expired, wrong client, missing token, 429, 413, cap → template, user A cannot read user B, delete-my-data.
- **Done when:** a Cognito test user can screen 5 times, gets 429 on the 6th, sees their history, and can delete it.

### Phase 6: Operations and feedback
- `X-Request-ID` on every response; structured JSON logs; Docker `awslogs` driver to CloudWatch Logs (log groups `/skinsure/<env>`, 30-day retention; add the IAM permissions).
- `POST /feedback` (thumbs up or down plus an optional comment) stored with `request_id`, `version` and `user_id`.
- `.github/workflows/uptime.yml`: a schedule that hits both `/health` endpoints every 15 minutes and opens a GitHub Issue on failure.
- **Done when:** a failing health check opens an issue; feedback rows appear in DynamoDB.

### Phase 7: Docs and load test
- `docs/DEPLOYMENT.md` runbook: release, rollback, rotate the Anthropic key, change limits, read logs, what to do if production is down.
- `scripts/loadtest/locustfile.py`: authenticated `/predict` load test; record the requests per minute one instance can handle in the runbook.
- `CLAUDE.md` current-state section updated.

---

## Part C: Weekly release process

| When | What |
|---|---|
| Any day | Feature branch → PR (tests + Docker build) → merge → automatic **staging** deploy |
| During the week | You and your mentors use `staging-api`; feedback collected |
| Release day | Approve the promote job → **prod**; tag `vX.Y.Z`; add a CHANGELOG entry |
| Bug in prod | Rollback: `workflow_dispatch` with the previous SHA and target `prod`, then fix forward |
| Weekly review | Read feedback and logs → GitHub Issues → plan next week |

---

## Part D: Go-live checklist (before inviting users)

- [ ] Phases 1–6 done; Phase 7 load test run and the limit recorded
- [ ] Anthropic spend limit set; AWS Budgets alerts on
- [ ] **Medical disclaimer** on every result screen ("screening aid, not a diagnosis; see a doctor") and a **privacy notice + consent** at sign-up that says screening data is sent to Anthropic's API for the summary (DPDP)
- [ ] Urgent results always show a referral message and never self-treatment advice (already enforced by triage; verify in prod)
- [ ] `DELETE /me/data` tested in prod
- [ ] Rollback rehearsed once

---

## Risks and open gaps

- **No clinical reviewer:** recruit one dermatologist or dermatology resident to review a weekly sample. This matters for safety and for MS applications.
- **Fairness suite exists but is thin:** `tests/fairness/test_skin_tone_bias.py` exists, but coverage should grow with each model update.
- **Single instance:** staging load can slow prod; brief downtime on restart; no autoscaling. Fine for under 50 users. Scale at about 70% of the load-test limit.
- **No WAF** (it needs an ALB or CloudFront). Mitigated by mandatory login, per-user limits and Caddy body limits.
- **Burstable CPU:** sustained Grad-CAM load uses up t3a CPU credits. Move to `m7a.large` if credits keep running out.

## Future scope
- Local small model for summaries: offline benchmark (Haiku vs 1–3B model vs template on JSON validity, faithfulness, latency and cost per screening) before any production use.
- Frontend PWA on S3 + CloudFront.
- ALB + WAF and autoscaling when traffic grows.
