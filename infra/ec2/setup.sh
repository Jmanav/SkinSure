#!/usr/bin/env bash
# setup.sh — Idempotent EC2 bootstrap for SkinSure (Ubuntu 24.04).
# Replaces the old deploy/ec2_setup.sh (which used nginx).
# Run as root: sudo bash /opt/skinsure/setup.sh
set -euo pipefail

echo "=== SkinSure EC2 Setup ==="

# -----------------------------------------------------------------------
# 1. Docker Engine (official repo)
# -----------------------------------------------------------------------
if ! command -v docker &>/dev/null; then
    echo ">>> Installing Docker Engine..."
    apt-get update -y
    apt-get install -y ca-certificates curl gnupg
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
        | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    chmod a+r /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
        > /etc/apt/sources.list.d/docker.list
    apt-get update -y
    apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
    systemctl enable --now docker
    echo "    Docker installed: $(docker --version)"
else
    echo ">>> Docker already installed: $(docker --version)"
fi

# -----------------------------------------------------------------------
# 2. AWS CLI v2
# -----------------------------------------------------------------------
if ! command -v aws &>/dev/null; then
    echo ">>> Installing AWS CLI v2..."
    apt-get install -y unzip
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-$(uname -m).zip" -o /tmp/awscliv2.zip
    unzip -qo /tmp/awscliv2.zip -d /tmp/awscli
    /tmp/awscli/aws/install --update
    rm -rf /tmp/awscliv2.zip /tmp/awscli
    echo "    AWS CLI installed: $(aws --version)"
else
    echo ">>> AWS CLI already installed: $(aws --version)"
fi

# -----------------------------------------------------------------------
# 3. Caddy (official apt repo)
# -----------------------------------------------------------------------
if ! command -v caddy &>/dev/null; then
    echo ">>> Installing Caddy..."
    apt-get install -y debian-keyring debian-archive-keyring apt-transport-https
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
        | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
        > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -y
    apt-get install -y caddy
    echo "    Caddy installed: $(caddy version)"
else
    echo ">>> Caddy already installed: $(caddy version)"
fi

# -----------------------------------------------------------------------
# 4. jq
# -----------------------------------------------------------------------
if ! command -v jq &>/dev/null; then
    echo ">>> Installing jq..."
    apt-get install -y jq
else
    echo ">>> jq already installed."
fi

# -----------------------------------------------------------------------
# 5. Swap (2 GB)
# -----------------------------------------------------------------------
if [ ! -f /swapfile ]; then
    echo ">>> Creating 2 GB swap file..."
    fallocate -l 2G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
    echo "    Swap enabled."
else
    echo ">>> Swap file already exists."
fi

# -----------------------------------------------------------------------
# 6. Application directories
# -----------------------------------------------------------------------
echo ">>> Creating application directories..."
mkdir -p /opt/skinsure
mkdir -p /var/log/caddy

# -----------------------------------------------------------------------
# 7. Caddyfile
# -----------------------------------------------------------------------
if [ -f /opt/skinsure/Caddyfile ]; then
    echo ">>> Installing Caddyfile..."
    cp /opt/skinsure/Caddyfile /etc/caddy/Caddyfile
else
    echo ">>> WARNING: /opt/skinsure/Caddyfile not found. Upload it before starting Caddy."
fi

# -----------------------------------------------------------------------
# 8. Caddy environment file
# -----------------------------------------------------------------------
if [ ! -f /etc/caddy/environment ]; then
    echo ">>> Creating Caddy environment file (edit with your values)..."
    cat > /etc/caddy/environment <<'EOF'
DOMAIN=example.com
CADDY_EMAIL=admin@example.com
BASIC_AUTH_USER=admin
BASIC_AUTH_HASH=$2a$14$CHANGE_ME_USE_caddy_hash_password
EOF
    chmod 600 /etc/caddy/environment
else
    echo ">>> Caddy environment file already exists."
fi

# -----------------------------------------------------------------------
# 9. Caddy systemd override (load EnvironmentFile)
# -----------------------------------------------------------------------
echo ">>> Configuring Caddy systemd override..."
mkdir -p /etc/systemd/system/caddy.service.d
cat > /etc/systemd/system/caddy.service.d/override.conf <<'EOF'
[Service]
EnvironmentFile=/etc/caddy/environment
EOF

systemctl daemon-reload
systemctl enable --now caddy

# -----------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------
echo ""
echo "=== Setup complete ==="
echo ""
echo "Installed: Docker $(docker --version | grep -oP '\d+\.\d+\.\d+'), \
AWS CLI $(aws --version 2>&1 | grep -oP 'aws-cli/\S+'), \
Caddy $(caddy version), jq $(jq --version)"
echo "Swap: $(swapon --show=SIZE --noheadings 2>/dev/null || echo 'none')"
echo ""
echo "Next steps:"
echo "  1. Upload Caddyfile:   scp infra/caddy/Caddyfile ec2:/opt/skinsure/Caddyfile"
echo "     Then re-run this script or: cp /opt/skinsure/Caddyfile /etc/caddy/Caddyfile && systemctl reload caddy"
echo "  2. Edit /etc/caddy/environment with your domain, email, and basic_auth credentials"
echo "     Generate a password hash: caddy hash-password"
echo "  3. Upload compose file: scp docker/docker-compose.prod.yaml ec2:/opt/skinsure/docker-compose.prod.yaml"
echo "  4. Write ECR repo to:   echo '123456789012.dkr.ecr.ap-south-1.amazonaws.com/skinsure-api' > /opt/skinsure/ecr_repo"
echo "  5. Upload deploy script: scp scripts/deploy/ec2_deploy.sh ec2:/opt/skinsure/ec2_deploy.sh && chmod +x /opt/skinsure/ec2_deploy.sh"
echo "  6. Reload Caddy:        systemctl reload caddy"
echo "  7. Verify DNS A records point to this instance's Elastic IP"
