# SkinSure Deployment Plan: AWS + GitHub Actions

Decided 2026-12-02. Covers Phase 9 of the roadmap, done on AWS instead of Cloud Run.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Region | `ap-south-1` (Mumbai) | Low latency for Indian users; health data stays in India (DPDP Act) |
| Compute | One EC2 `t3.large` (2 vCPU, 8 GB), CPU only | Holds the 3-backbone ensemble (~250 MB of checkpoints) plus Grad-CAM. Move to `m7i.large` if traffic stays steady, because a burstable t3 instance under constant load costs extra CPU credits |
| Builds | GitHub Actions (public repo, so minutes are free) | The dev laptop (A6, 8 GB) never builds the image |
| Registry | ECR `skinsure-api`, tagged with commit SHA, keeps the last 10 images | Every deploy can be traced to an exact commit |
| AWS auth from CI | GitHub OIDC with an IAM role | No long-lived AWS keys stored in GitHub |
| Deploy mechanism | SSM Run Command → `scripts/deploy/ec2_deploy.sh` | No SSH port and no SSH key in CI |
| Secrets | SSM Parameter Store SecureString under `/skinsure/prod/`, written to `.env` (mode 600) on the host at deploy time | Follows the "Secrets never touch git or images" rule |
| HTTPS | ALB plus an ACM certificate for `api.<domain>` | Domain to be bought |
| Environments | **Production only, with a manual approval gate** (GitHub Environment `production`). No staging yet | Staging would double the EC2 cost. Add it once the frontend exists or a teammate pushes to main |
| PyTorch | CPU-only wheel | Image is about 1–1.5 GB instead of about 5 GB with CUDA |

## Pipeline

```
PR → main          : test (unit + integration, fairness once tests/fairness exists)
push → main        : test → build (image pushed to ECR) → [manual approval] → deploy (SSM) → public smoke test
on the EC2 host    : write .env from SSM → pull → compose up → wait for /health (up to 3 min) → roll back to the previous tag if unhealthy
```

## Files (in the repo)

- `.github/workflows/deploy.yml`
- `scripts/deploy/ec2_deploy.sh`
- `docker/docker-compose.prod.yml`
- `infra/aws/github-oidc-trust-policy.json`, `github-deploy-role-policy.json`, `ec2-instance-role-policy.json`, `ecr-lifecycle-policy.json`

## One-time setup

### AWS (region ap-south-1)
1. **ECR:** create the repository `skinsure-api` and attach `ecr-lifecycle-policy.json`.
2. **Checkpoints:** committed to git (confirmed 2026-12-02), so no S3 bucket is needed. Drop the `ReadCheckpoints` statement from the deploy role policy.
3. **Secrets:** run `aws ssm put-parameter --name /skinsure/prod/ANTHROPIC_API_KEY --type SecureString --value ...`
4. **EC2 role:** attach `AmazonSSMManagedInstanceCore`, `AmazonEC2ContainerRegistryReadOnly`, and the inline `ec2-instance-role-policy.json`.
5. **EC2:** launch Ubuntu 24.04 `t3.large` with a 30 GB gp3 disk and the role above. Install Docker, the compose plugin and AWS CLI v2 (extend the existing EC2 setup script). Check that the instance shows as *Managed* in SSM Fleet Manager.
6. **OIDC:** add the IAM identity provider `token.actions.githubusercontent.com` with audience `sts.amazonaws.com`. Create the role `skinsure-github-deploy` with `github-oidc-trust-policy.json` and `github-deploy-role-policy.json`, replacing `ACCOUNT_ID`, `GITHUB_OWNER/GITHUB_REPO`, `INSTANCE_ID` and `CHECKPOINT_BUCKET`.
7. **Networking:** create an ALB with an HTTPS listener (ACM certificate) and a target group on EC2 port 8000 with health check path `/health`. The EC2 security group allows port 8000 from the ALB security group only, with no public SSH.
8. **Budget:** create an AWS Budgets alert, for example at 50% and 80% of your credits per month.

### GitHub
1. Add the secret `AWS_DEPLOY_ROLE_ARN`.
2. Add the variables `EC2_INSTANCE_ID` and, once the domain exists, `API_BASE_URL`.
3. Create the Environment `production` with yourself as required reviewer.
4. Protect the `main` branch: require the `test` check to pass.

### Domain
Buy the domain, create `api.<domain>` (Route 53 alias to the ALB, or a CNAME at the registrar), and validate the ACM certificate through DNS.

## Open items and risks

- **Checkpoints in git:** ConvNeXt-Tiny and Swin-Tiny weights are each about 110 MB, above GitHub's 100 MB per-file limit, so they are probably in Git LFS. If so, the build job needs `actions/checkout` with `lfs: true`. In the test job, LFS pointer files must not make the real-checkpoint integration test crash; it should skip. Every build downloads the weights from LFS and uses up the LFS bandwidth quota, so move them to S3 if that runs out.

- **Dockerfile path:** the workflow expects `docker/Dockerfile.api`. CLAUDE.md (audited 2026-10-13) still lists `docker/` and `.github/` as not created; update CLAUDE.md in the same PR.
- **No fairness gate yet:** the workflow warns until `tests/fairness/` exists. CLAUDE.md calls fairness a first-class CI check, so this is the next CI item to build.
- **No auth or rate limiting on `/predict`** before real users: every call costs Anthropic tokens. Add an API key or JWT plus rate limiting, or AWS WAF rate rules on the ALB.
- **Uvicorn workers:** start with 1–2 workers (each loads its own copy of the ensemble). Measure RAM before adding more.
- **Single instance:** there is downtime during a restart and no autoscaling. Acceptable for launch; move to an ASG or ECS later if needed.
- **Frontend:** PWA on S3 + CloudFront, not built yet.
- **Observability:** wire the OTel traces from the Production Agent Engineering Track (Phase A1) into the deployed service.
