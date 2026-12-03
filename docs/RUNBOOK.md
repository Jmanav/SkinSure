# SkinSure Operations Runbook

## 1. Service Overview

SkinSure is an AI skin disease screening API for Fitzpatrick IV–VI skin types.

| Component | Detail |
|---|---|
| Runtime | FastAPI + uvicorn, CPU-only PyTorch |
| ML | 3-backbone ensemble (EfficientNet-B1, ConvNeXt-Tiny, Swin-Tiny) + Grad-CAM |
| LLM | Claude Haiku 5.5 for clinical summaries |
| Infra | Single EC2 `t3.large` in `ap-south-1`, ALB + ACM for HTTPS |
| Registry | ECR `skinsure-api`, tagged by commit SHA |
| Secrets | SSM Parameter Store under `/skinsure/<env>/` |
| Deploy | GitHub Actions → SSM Run Command → `ec2_deploy.sh` |
| Envs | `prod` (port 8000), `staging` (port 8001) on the same instance |

---

## 2. Deployment

### Normal flow

1. Merge PR to `main`.
2. CI runs: lint + unit tests.
3. Build job pushes Docker image to ECR tagged with the commit SHA.
4. **Manual approval** required (GitHub Environment `production`).
5. Deploy job sends SSM Run Command → `/opt/skinsure/ec2_deploy.sh <sha> prod`.

### What `ec2_deploy.sh` does

1. Fetches secrets from SSM `/skinsure/<env>/` → writes `/opt/skinsure/.env.<env>` (mode 600).
2. Logs into ECR, pulls the image.
3. Starts the container via `docker compose`.
4. Polls `/health` for up to 180 seconds, verifying the `git_sha` matches.
5. On failure: **auto-rolls back** to the previous tag.
6. On success: saves the tag to `/opt/skinsure/current_tag_<env>`.

---

## 3. Rollback

### Automatic

If the health check fails after deploy, `ec2_deploy.sh` rolls back to the previous image automatically.

### Manual

```bash
# SSH via SSM Session Manager (no SSH port needed)
aws ssm start-session --target <INSTANCE_ID> --region ap-south-1

# Roll back prod to a known-good SHA
sudo /opt/skinsure/ec2_deploy.sh <previous-sha> prod
```

To find the previous tag:

```bash
cat /opt/skinsure/current_tag_prod
```

To list recent ECR images:

```bash
aws ecr describe-images \
  --repository-name skinsure-api \
  --region ap-south-1 \
  --query 'imageDetails | sort_by(@, &imagePushedAt) | [-5:].[imageTags[0], imagePushedAt]' \
  --output table
```

---

## 4. Health Checks

### `/health` endpoint

Returns:

```json
{
  "status": "ok",
  "explainer_ready": true,
  "release_id": {
    "git_sha": "abc1234",
    "prompt_version": "e7f3a1b2"
  }
}
```

- `explainer_ready: false` means Grad-CAM failed to load — `/predict` will return 503.
- `prompt_version` is the first 8 hex chars of the SHA-256 of the clinical summarizer system prompt.

### Uptime workflow

`.github/workflows/uptime.yml` runs every 15 minutes:

- Hits `<STAGING_URL>/health` and `<PROD_URL>/health` (GitHub vars).
- On failure: auto-opens a GitHub Issue labelled `uptime` + `bug` (deduplicates by title).
- Skips if the URL var is not set.

---

## 5. Monitoring & Logging

### Structured JSON logs

All logs go to stdout → CloudWatch (via Docker log driver).

Each line is a single JSON object:

```json
{
  "timestamp": "2026-12-03T10:15:30.123456+00:00",
  "level": "INFO",
  "logger": "api.main",
  "message": "summarizer failed (request_id=abc123)",
  "request_id": "abc123",
  "exception": "Traceback (most recent call last): ..."
}
```

| Field | Present | Notes |
|---|---|---|
| `timestamp` | Always | ISO 8601 UTC |
| `level` | Always | DEBUG, INFO, WARNING, ERROR, CRITICAL |
| `logger` | Always | Python logger name |
| `message` | Always | |
| `request_id` | Per-request | Correlation ID from `X-Request-ID` header or auto-generated |
| `exception` | On error | Full traceback |

### Key log levels

- `uvicorn.access` and `httpx` are suppressed to WARNING.
- Dev mode (`SKINSURE_ENV=development`) uses human-readable format instead of JSON.

### CloudWatch queries

```
# Errors in the last hour
fields @timestamp, message, request_id
| filter level = "ERROR"
| sort @timestamp desc
| limit 50

# Circuit breaker events
fields @timestamp, message
| filter message like /circuit/
| sort @timestamp desc
```

---

## 6. Incident Response

### Uptime alert fires

1. Check the GitHub Issue for the HTTP status code.
2. SSM into the instance:
   ```bash
   aws ssm start-session --target <INSTANCE_ID> --region ap-south-1
   ```
3. Check the container is running:
   ```bash
   docker ps --filter name=skinsure
   ```
4. Check container logs:
   ```bash
   docker logs --tail 100 skinsure-prod-api-1
   ```
5. Check health locally:
   ```bash
   curl -s http://127.0.0.1:8000/health | jq .
   ```
6. If the container is not running, restart:
   ```bash
   cd /opt/skinsure
   SKINSURE_ENV=prod SKINSURE_TAG=$(cat current_tag_prod) SKINSURE_PORT=8000 \
     ECR_REPO=$(cat ecr_repo) docker compose -f docker-compose.prod.yaml -p skinsure-prod up -d
   ```

### `/predict` returns 502

The 502 means the LLM summarizer failed. Check logs for the `request_id`:

```bash
docker logs skinsure-prod-api-1 2>&1 | grep <request_id>
```

Common causes:
- **Anthropic API down** — check [status.anthropic.com](https://status.anthropic.com). The circuit breaker will open automatically; responses degrade to template summaries (marked `degraded: true`).
- **API key expired/rotated** — update in SSM and redeploy.
- **Rate limit hit** — reduce uvicorn workers or add request queuing.

### Circuit breaker is open

The circuit breaker opens after 3 LLM failures within 60 seconds and stays open for 120 seconds.

When open:
- `/predict` still returns 200 but with `degraded: true` and a template summary.
- Severity triage rules still apply (deterministic, not affected).
- The breaker closes automatically after the 120s cooldown.

If it keeps re-opening:
1. Check Anthropic API status.
2. Verify the API key in SSM: `aws ssm get-parameter --name /skinsure/prod/ANTHROPIC_API_KEY --with-decryption --region ap-south-1`
3. Check if the system prompt changed (compare `prompt_version` in `/health` with the expected value).

---

## 7. Secrets Management

### SSM Parameter Store paths

| Parameter | Type | Description |
|---|---|---|
| `/skinsure/prod/ANTHROPIC_API_KEY` | SecureString | Claude API key |
| `/skinsure/prod/SKINSURE_API_KEY` | SecureString | API auth key for clients |
| `/skinsure/staging/ANTHROPIC_API_KEY` | SecureString | Claude API key (staging) |
| `/skinsure/staging/SKINSURE_API_KEY` | SecureString | API auth key (staging) |

### Rotation

1. Create the new key in the provider (Anthropic console).
2. Update SSM:
   ```bash
   aws ssm put-parameter \
     --name /skinsure/prod/ANTHROPIC_API_KEY \
     --type SecureString \
     --value "<new-key>" \
     --overwrite \
     --region ap-south-1
   ```
3. Redeploy (the deploy script re-fetches all parameters):
   ```bash
   sudo /opt/skinsure/ec2_deploy.sh $(cat /opt/skinsure/current_tag_prod) prod
   ```

Secrets are **never** in git, Docker images, or environment variables in CI. They exist only in SSM and in `/opt/skinsure/.env.<env>` (mode 600) on the host.

---

## 8. Scaling Notes

### Current limits

| Resource | Value |
|---|---|
| Instance | 1× `t3.large` (2 vCPU, 8 GB RAM) |
| Workers | 1–2 uvicorn workers (each loads ~250 MB of checkpoints) |
| Autoscaling | None |
| Downtime on deploy | Yes (single instance, container restart) |

### When to scale

- **Sustained CPU credit depletion** → switch to `m7i.large` (non-burstable).
- **RAM pressure with 2 workers** → switch to `m7i.xlarge` (16 GB).
- **Need zero-downtime deploys** → move to ECS or add a second instance behind the ALB.
- **Traffic spikes** → add an ASG with min=1, max=3 behind the ALB.

### Cost awareness

- Each worker loads its own copy of the ensemble (~250 MB).
- Every `/predict` call costs Anthropic tokens (Claude Haiku).
- Budget alerts configured in AWS Budgets.

---

## 9. Useful Commands

```bash
# SSM session (no SSH keys needed)
aws ssm start-session --target <INSTANCE_ID> --region ap-south-1

# Container status
docker ps --filter name=skinsure

# Live logs (prod)
docker logs -f skinsure-prod-api-1

# Health check
curl -s http://127.0.0.1:8000/health | jq .

# Health check (staging)
curl -s http://127.0.0.1:8001/health | jq .

# Current deployed tag
cat /opt/skinsure/current_tag_prod

# List recent ECR images
aws ecr describe-images \
  --repository-name skinsure-api \
  --region ap-south-1 \
  --query 'imageDetails | sort_by(@, &imagePushedAt) | [-5:].[imageTags[0], imagePushedAt]' \
  --output table

# Disk usage
df -h /
docker system df

# Restart container without redeploy
docker restart skinsure-prod-api-1

# Force re-pull and restart current tag
sudo /opt/skinsure/ec2_deploy.sh $(cat /opt/skinsure/current_tag_prod) prod
```
