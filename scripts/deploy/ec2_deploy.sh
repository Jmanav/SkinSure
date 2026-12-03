#!/usr/bin/env bash
# ec2_deploy.sh — Deploy a specific image SHA to staging or prod on this EC2 instance.
# Called by GitHub Actions via SSM RunShellScript.
#
# Usage: /opt/skinsure/ec2_deploy.sh <sha> <env>
#   sha: Docker image tag (git commit SHA)
#   env: "staging" or "prod"
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <sha> <env>"
    exit 1
fi

SHA="$1"
ENV="$2"

if [[ "${ENV}" != "staging" && "${ENV}" != "prod" ]]; then
    echo "Error: env must be 'staging' or 'prod', got '${ENV}'"
    exit 1
fi

if [[ "${ENV}" == "prod" ]]; then
    PORT=8000
else
    PORT=8001
fi

PROJECT="skinsure-${ENV}"
ECR_REPO=$(cat /opt/skinsure/ecr_repo)
COMPOSE_FILE="/opt/skinsure/docker-compose.prod.yaml"
TAG_FILE="/opt/skinsure/current_tag_${ENV}"

PREV_TAG="none"
if [[ -f "${TAG_FILE}" ]]; then
    PREV_TAG=$(cat "${TAG_FILE}")
fi
echo ">>> Deploying ${ENV}: ${SHA} (previous: ${PREV_TAG})"

# --- Write .env from SSM Parameter Store ---
echo ">>> Fetching secrets from SSM /skinsure/${ENV}/ ..."
aws ssm get-parameters-by-path \
    --path "/skinsure/${ENV}/" \
    --with-decryption \
    --query "Parameters[*].[Name,Value]" \
    --output text \
    | while IFS=$'\t' read -r name value; do
        echo "$(basename "$name")=${value}"
      done > "/opt/skinsure/.env.${ENV}"

echo "SKINSURE_ENV=${ENV}" >> "/opt/skinsure/.env.${ENV}"
echo "GIT_SHA=${SHA}" >> "/opt/skinsure/.env.${ENV}"
chmod 600 "/opt/skinsure/.env.${ENV}"

# --- ECR login ---
echo ">>> Logging in to ECR ..."
aws ecr get-login-password --region ap-south-1 \
    | docker login --username AWS --password-stdin "${ECR_REPO%%/*}"

# --- Pull image ---
echo ">>> Pulling ${ECR_REPO}:${SHA} ..."
docker pull "${ECR_REPO}:${SHA}"

# --- Deploy via compose ---
echo ">>> Starting ${PROJECT} ..."
SKINSURE_ENV="${ENV}" SKINSURE_TAG="${SHA}" SKINSURE_PORT="${PORT}" ECR_REPO="${ECR_REPO}" \
    docker compose -f "${COMPOSE_FILE}" -p "${PROJECT}" up -d --remove-orphans

# --- Health check (up to 180s) ---
echo ">>> Waiting for health check on 127.0.0.1:${PORT} ..."
DEADLINE=$((SECONDS + 180))
HEALTHY=0

while [[ ${SECONDS} -lt ${DEADLINE} ]]; do
    RESPONSE=$(curl -sf "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)
    if [[ -n "${RESPONSE}" ]]; then
        LIVE_SHA=$(echo "${RESPONSE}" | jq -r '.release_id.git_sha // empty')
        if [[ "${LIVE_SHA}" == "${SHA}" ]]; then
            HEALTHY=1
            break
        elif [[ -n "${LIVE_SHA}" ]]; then
            echo "  SHA mismatch: expected ${SHA}, got ${LIVE_SHA}"
        fi
    fi
    sleep 5
done

if [[ ${HEALTHY} -ne 1 ]]; then
    echo ">>> FAILED: health check did not pass within 180s."
    if [[ "${PREV_TAG}" != "none" ]]; then
        echo ">>> Rolling back to ${PREV_TAG} ..."
        SKINSURE_ENV="${ENV}" SKINSURE_TAG="${PREV_TAG}" SKINSURE_PORT="${PORT}" ECR_REPO="${ECR_REPO}" \
            docker compose -f "${COMPOSE_FILE}" -p "${PROJECT}" up -d --remove-orphans
        echo ">>> Rollback to ${PREV_TAG} issued."
    else
        echo ">>> No previous tag to roll back to."
    fi
    exit 1
fi

# --- Save current tag ---
echo "${SHA}" > "${TAG_FILE}"

# --- Prune old images (older than 7 days) ---
docker image prune -af --filter "until=168h" > /dev/null 2>&1 || true

echo ">>> SUCCESS: ${ENV} deployed at ${SHA} on port ${PORT}"
