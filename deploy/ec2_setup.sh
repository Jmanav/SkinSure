#!/usr/bin/env bash
#
# ec2_setup.sh — Bootstrap an EC2 instance to run SkinSure via Docker.
#
# Usage:
#   1. Set the placeholder variables below (or export them before running).
#   2. scp this script to the instance and run as root:
#        sudo bash ec2_setup.sh
#
# Tested on Amazon Linux 2023 / Ubuntu 22.04.

set -euo pipefail

# ---------------------------------------------------------------------------
# Placeholder variables — override via env or edit in place
# ---------------------------------------------------------------------------
ECR_REPO="${ECR_REPO:-123456789012.dkr.ecr.us-east-1.amazonaws.com/skinsure}"
AWS_REGION="${AWS_REGION:-us-east-1}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
CONTAINER_NAME="${CONTAINER_NAME:-skinsure-api}"
APP_PORT="${APP_PORT:-8000}"

# ---------------------------------------------------------------------------
# 1. System packages
# ---------------------------------------------------------------------------
echo ">>> Updating packages..."
if command -v dnf &>/dev/null; then
    dnf update -y
    dnf install -y docker nginx
elif command -v apt-get &>/dev/null; then
    apt-get update -y
    apt-get install -y docker.io nginx
else
    echo "Unsupported package manager" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Docker
# ---------------------------------------------------------------------------
echo ">>> Enabling Docker..."
systemctl enable --now docker
usermod -aG docker "$(logname 2>/dev/null || echo ec2-user)"

# Install docker-compose plugin if missing
if ! docker compose version &>/dev/null; then
    COMPOSE_VERSION="v2.27.1"
    mkdir -p /usr/local/lib/docker/cli-plugins
    curl -SL "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-$(uname -m)" \
        -o /usr/local/lib/docker/cli-plugins/docker-compose
    chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
fi

# ---------------------------------------------------------------------------
# 3. ECR login helper (requires IAM role or credentials on the instance)
# ---------------------------------------------------------------------------
echo ">>> Authenticating with ECR..."
aws ecr get-login-password --region "${AWS_REGION}" \
    | docker login --username AWS --password-stdin "${ECR_REPO%%/*}"

# ---------------------------------------------------------------------------
# 4. Pull image
# ---------------------------------------------------------------------------
FULL_IMAGE="${ECR_REPO}:${IMAGE_TAG}"
echo ">>> Pulling ${FULL_IMAGE}..."
docker pull "${FULL_IMAGE}"

# ---------------------------------------------------------------------------
# 5. Systemd service
# ---------------------------------------------------------------------------
echo ">>> Creating systemd service..."
cat > /etc/systemd/system/skinsure.service <<EOF
[Unit]
Description=SkinSure API (Docker)
After=docker.service
Requires=docker.service

[Service]
TimeoutStartSec=180
Restart=always
RestartSec=10
ExecStartPre=-/usr/bin/docker stop ${CONTAINER_NAME}
ExecStartPre=-/usr/bin/docker rm ${CONTAINER_NAME}
ExecStart=/usr/bin/docker run --name ${CONTAINER_NAME} \
    --env-file /home/ec2-user/.env \
    -p 127.0.0.1:${APP_PORT}:8000 \
    ${FULL_IMAGE}
ExecStop=/usr/bin/docker stop ${CONTAINER_NAME}

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now skinsure.service

# ---------------------------------------------------------------------------
# 6. Nginx reverse proxy
# ---------------------------------------------------------------------------
echo ">>> Configuring nginx reverse proxy..."
cat > /etc/nginx/conf.d/skinsure.conf <<'NGINX'
server {
    listen 80;
    server_name _;

    client_max_body_size 12m;

    location / {
        proxy_pass         http://127.0.0.1:8000;
        proxy_set_header   Host              $host;
        proxy_set_header   X-Real-IP         $remote_addr;
        proxy_set_header   X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }

    location /health {
        proxy_pass http://127.0.0.1:8000/health;
        access_log off;
    }
}
NGINX

# Remove the default site if present (Ubuntu ships one)
rm -f /etc/nginx/sites-enabled/default 2>/dev/null || true

nginx -t
systemctl enable --now nginx
systemctl reload nginx

echo ""
echo ">>> Setup complete."
echo "    Service:  systemctl status skinsure"
echo "    Logs:     journalctl -u skinsure -f"
echo "    Health:   curl http://localhost/health"
echo ""
echo "    Next steps:"
echo "    - Place your .env at /home/ec2-user/.env"
echo "    - Add TLS via certbot or an ALB"
