#!/usr/bin/env bash
set -euo pipefail

# Idempotent bootstrap for AegisCI on Oracle Cloud Ubuntu 24.04 ARM64 (12 GB RAM).
# Note: Also ensure OCI VCN Security List / NSG allows Ingress TCP ports 80 and 443.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [[ "${EUID}" -eq 0 ]]; then
  SUDO=""
else
  SUDO="sudo"
fi

echo "==> [1/4] Opening TCP ports 80 and 443 in Ubuntu iptables..."
${SUDO} apt-get update -qq
DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq \
  ca-certificates curl gnupg iptables-persistent

ensure_iptables_port() {
  local port="$1"
  if ${SUDO} iptables -C INPUT -p tcp -m state --state NEW -m tcp --dport "${port}" -j ACCEPT 2>/dev/null \
     || ${SUDO} iptables -C INPUT -p tcp --dport "${port}" -j ACCEPT 2>/dev/null; then
    echo "    iptables already allows TCP/${port}"
    return 0
  fi

  local reject_line
  reject_line="$(${SUDO} iptables -L INPUT --line-numbers -n | awk '/REJECT/{print $1; exit}')"
  if [[ -n "${reject_line}" ]]; then
    ${SUDO} iptables -I INPUT "${reject_line}" -p tcp -m state --state NEW -m tcp --dport "${port}" -j ACCEPT
  else
    ${SUDO} iptables -A INPUT -p tcp -m state --state NEW -m tcp --dport "${port}" -j ACCEPT
  fi
  echo "    Opened TCP/${port} in iptables"
}

ensure_iptables_port 80
ensure_iptables_port 443

if command -v ufw >/dev/null 2>&1 && ${SUDO} ufw status | grep -q "Status: active"; then
  ${SUDO} ufw allow 80/tcp >/dev/null
  ${SUDO} ufw allow 443/tcp >/dev/null
fi

${SUDO} netfilter-persistent save >/dev/null

echo "==> [2/4] Ensuring Docker Engine and Compose plugin are installed..."
if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  ${SUDO} install -m 0755 -d /etc/apt/keyrings
  ${SUDO} curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  ${SUDO} chmod a+r /etc/apt/keyrings/docker.asc

  # shellcheck disable=SC1091
  . /etc/os-release
  ARCH="$(dpkg --print-architecture)"
  echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    | ${SUDO} tee /etc/apt/sources.list.d/docker.list >/dev/null

  ${SUDO} apt-get update -qq
  DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq \
    docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi

${SUDO} systemctl enable --now docker >/dev/null
TARGET_USER="${SUDO_USER:-${USER:-ubuntu}}"
if id "${TARGET_USER}" >/dev/null 2>&1; then
  ${SUDO} usermod -aG docker "${TARGET_USER}" || true
fi

if docker info >/dev/null 2>&1; then
  DOCKER="docker"
else
  DOCKER="${SUDO} docker"
fi

echo "==> [3/4] Validating .env configuration..."
ENV_FILE="${REPO_DIR}/.env"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "${ENV_FILE}"
  set +a
fi

PUBLIC_IP="$(curl -fsS --max-time 5 https://checkip.amazonaws.com 2>/dev/null \
  || curl -fsS --max-time 5 https://ifconfig.me 2>/dev/null \
  || hostname -I | awk '{print $1}')"
PUBLIC_IP="${PUBLIC_IP//[$'\t\r\n ']}"
DEFAULT_DOMAIN="${PUBLIC_IP//./-}.sslip.io"

if [[ -z "${GEMINI_API_KEY:-}" || "${GEMINI_API_KEY}" == "your_key_here" ]]; then
  if [[ -t 0 ]]; then
    read -rsp "Enter GEMINI_API_KEY: " GEMINI_API_KEY
    echo
  fi
fi

if [[ -z "${AEGIS_DOMAIN:-}" ]]; then
  if [[ -t 0 ]]; then
    read -rp "Enter AEGIS_DOMAIN [${DEFAULT_DOMAIN}]: " INPUT_DOMAIN
    AEGIS_DOMAIN="${INPUT_DOMAIN:-${DEFAULT_DOMAIN}}"
  else
    AEGIS_DOMAIN="${DEFAULT_DOMAIN}"
  fi
fi

if [[ -z "${GEMINI_API_KEY:-}" || "${GEMINI_API_KEY}" == "your_key_here" || -z "${AEGIS_DOMAIN:-}" ]]; then
  echo "ERROR: Missing GEMINI_API_KEY or AEGIS_DOMAIN in ${ENV_FILE}." >&2
  echo "Create ${ENV_FILE} with GEMINI_API_KEY, EMERGENCY_PAUSE=false, PORT=8000, and AEGIS_DOMAIN=${DEFAULT_DOMAIN}" >&2
  exit 1
fi

EMERGENCY_PAUSE="${EMERGENCY_PAUSE:-false}"
PORT="${PORT:-8000}"
ALLOW_DEP_INSTALL="${ALLOW_DEP_INSTALL:-true}"

cat > "${ENV_FILE}" <<EOF
GEMINI_API_KEY=${GEMINI_API_KEY}
EMERGENCY_PAUSE=${EMERGENCY_PAUSE}
PORT=${PORT}
AEGIS_DOMAIN=${AEGIS_DOMAIN}
ALLOW_DEP_INSTALL=${ALLOW_DEP_INSTALL}
EOF
for opt_key in GOOGLE_CLIENT_ID GITHUB_CLIENT_ID GITHUB_CLIENT_SECRET SESSION_SECRET GITHUB_WEBHOOK_SECRET RATE_LIMIT_MAX_RUNS; do
  opt_val="${!opt_key:-}"
  if [[ -n "${opt_val}" ]]; then
    echo "${opt_key}=${opt_val}" >> "${ENV_FILE}"
  fi
done
chmod 600 "${ENV_FILE}"

echo "==> [4/4] Building and starting AegisCI + Caddy production stack..."
mkdir -p "${REPO_DIR}/data/users"
chown -R 1000:1000 "${REPO_DIR}/data"
${DOCKER} compose -f docker-compose.prod.yml up -d --build

echo "Waiting for https://${AEGIS_DOMAIN}/api/health (allowing Caddy TLS provisioning)..."
HEALTH_OK=0
for _ in $(seq 1 18); do
  if curl -fsS --max-time 10 "https://${AEGIS_DOMAIN}/api/health"; then
    echo
    HEALTH_OK=1
    break
  fi
  sleep 5
done

if [[ "${HEALTH_OK}" -ne 1 ]]; then
  echo "ERROR: https://${AEGIS_DOMAIN}/api/health did not become healthy in time." >&2
  echo "Verify OCI VCN Security List allows Ingress TCP 80 & 443." >&2
  ${DOCKER} compose -f docker-compose.prod.yml ps >&2 || true
  ${DOCKER} compose -f docker-compose.prod.yml logs --tail 40 >&2 || true
  exit 1
fi

echo "Deployment complete: https://${AEGIS_DOMAIN}"
