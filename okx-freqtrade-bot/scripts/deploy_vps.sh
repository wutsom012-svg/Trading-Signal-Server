#!/usr/bin/env bash
# ==============================================================================
# OKX Freqtrade — 1-Command Fresh Ubuntu VPS Production Bootstrap
# ==============================================================================
# What this script does on a fresh Ubuntu 22.04 / 24.04 VPS:
#   1. Installs Docker Engine + Docker Compose plugin + Python 3 + Cron
#   2. Prepares ./user_data & ./exports permissions for Freqtrade container (UID 1000)
#   3. Validates .env secrets (creates from .env.example on first run)
#   4. Pulls freqtradeorg/freqtrade:stable & launches the bot 24/7 (restart: unless-stopped)
#   5. Installs a cron job every 30 min to run scripts/export_trade_ledger.py
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BOT_DIR}"

SUDO=""
if [[ "${EUID}" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    echo "[ERROR] Please run as root or install sudo."
    exit 1
  fi
fi

echo "================================================================"
echo " [1/5] Checking OS prerequisites & Docker + Docker Compose..."
echo "================================================================"
if ! command -v docker >/dev/null 2>&1; then
  echo "[INFO] Installing Docker Engine & Compose plugin for Ubuntu..."
  ${SUDO} apt-get update -y
  ${SUDO} apt-get install -y ca-certificates curl gnupg lsb-release python3 cron openssl

  ${SUDO} install -m 0755 -d /etc/apt/keyrings
  if [[ ! -f /etc/apt/keyrings/docker.asc ]]; then
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | ${SUDO} tee /etc/apt/keyrings/docker.asc >/dev/null
    ${SUDO} chmod a+r /etc/apt/keyrings/docker.asc
  fi

  # shellcheck disable=SC1091
  source /etc/os-release
  ARCH="$(dpkg --print-architecture)"
  echo \
    "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    | ${SUDO} tee /etc/apt/sources.list.d/docker.list >/dev/null

  ${SUDO} apt-get update -y
  ${SUDO} apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  ${SUDO} systemctl enable --now docker
  ${SUDO} systemctl enable --now cron || true

  if [[ "${EUID}" -ne 0 ]]; then
    ${SUDO} usermod -aG docker "${USER}" || true
    echo "[INFO] Added ${USER} to 'docker' group (effective on next shell login)."
  fi
else
  echo "[OK] Docker found: $(docker --version)"
  if ! docker compose version >/dev/null 2>&1; then
    echo "[INFO] Installing docker-compose-plugin..."
    ${SUDO} apt-get update -y
    ${SUDO} apt-get install -y docker-compose-plugin
  fi
  echo "[OK] Docker Compose found: $(docker compose version)"
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
  DOCKER_CMD="${SUDO} docker"
fi

echo ""
echo "================================================================"
echo " [2/5] Preparing directories & container UID 1000 permissions..."
echo "================================================================"
mkdir -p "${BOT_DIR}/user_data/logs" "${BOT_DIR}/user_data/data" "${BOT_DIR}/exports"
# Official freqtradeorg/freqtrade image runs as UID 1000 (ftuser)
${SUDO} chown -R 1000:1000 "${BOT_DIR}/user_data" "${BOT_DIR}/exports" 2>/dev/null || true

echo ""
echo "================================================================"
echo " [3/5] Validating .env configuration..."
echo "================================================================"
gen_hex() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  else
    python3 -c 'import secrets; print(secrets.token_hex(32))'
  fi
}

if [[ ! -f "${BOT_DIR}/.env" ]]; then
  cp "${BOT_DIR}/.env.example" "${BOT_DIR}/.env"
  chmod 600 "${BOT_DIR}/.env"
  JWT_VAL="$(gen_hex)"
  WS_VAL="$(gen_hex)"
  python3 - "${BOT_DIR}/.env" "$JWT_VAL" "$WS_VAL" <<'PY'
import sys
from pathlib import Path
env_file, jwt_val, ws_val = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
txt = env_file.read_text(encoding="utf-8")
txt = txt.replace("REPLACE_WITH_32_PLUS_CHAR_RANDOM_JWT_SECRET_KEY", jwt_val)
txt = txt.replace("REPLACE_WITH_32_PLUS_CHAR_RANDOM_WS_TOKEN", ws_val)
env_file.write_text(txt, encoding="utf-8")
PY
  echo "[ACTION REQUIRED] Created ${BOT_DIR}/.env with auto-generated JWT/WS tokens."
  echo "  1. Edit .env:    nano ${BOT_DIR}/.env"
  echo "  2. Set FREQUI_PASS, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (and OKX keys for LIVE)"
  echo "  3. Re-run:       ./scripts/deploy_vps.sh"
  exit 1
fi

chmod 600 "${BOT_DIR}/.env"
set -a
# shellcheck disable=SC1091
source "${BOT_DIR}/.env"
set +a

if [[ -z "${FREQUI_PASS:-}" || "${FREQUI_PASS}" == *"REPLACE_WITH_"* ]]; then
  echo "[ERROR] Please set a strong FREQUI_PASS in ${BOT_DIR}/.env before deploying to a VPS!"
  exit 1
fi

if [[ -z "${JWT_SECRET_KEY:-}" || "${JWT_SECRET_KEY}" == *"REPLACE_WITH_"* ]]; then
  echo "[ERROR] Please set a random 32+ char JWT_SECRET_KEY in ${BOT_DIR}/.env!"
  exit 1
fi

IS_DRY_RUN="$(python3 -c 'import json; print("true" if json.load(open("user_data/config.json")).get("dry_run", True) else "false")')"
if [[ "${IS_DRY_RUN}" == "false" ]]; then
  if [[ -z "${OKX_API_KEY:-}" || "${OKX_API_KEY}" == "your_okx_api_key_here" || -z "${OKX_API_SECRET:-}" || -z "${OKX_API_PASSPHRASE:-}" ]]; then
    echo "[ERROR] config.json is set to LIVE (dry_run: false), but OKX API credentials in .env are missing!"
    exit 1
  fi
  echo "[LIVE MODE] Verified OKX API credentials are present in .env."
else
  echo "[DRY-RUN MODE] Starting safely in Dry-Run mode (user_data/config.json: dry_run=true)."
fi

if [[ -z "${TELEGRAM_TOKEN:-}" || "${TELEGRAM_TOKEN}" == *"REPLACE_WITH_"* ]]; then
  echo "[WARN] TELEGRAM_TOKEN not set — disabling Telegram for this launch."
  export TELEGRAM_ENABLED="false"
fi

echo ""
echo "================================================================"
echo " [4/5] Pulling freqtradeorg/freqtrade:stable & launching 24/7..."
echo "================================================================"
${DOCKER_CMD} compose pull
${DOCKER_CMD} compose up -d

echo ""
echo "================================================================"
echo " [5/5] Installing 30-min Cron Job for Trade Ledger & Drive Sync..."
echo "================================================================"
PYTHON_BIN="$(command -v python3)"
CRON_TAG="# okx-freqtrade-bot-ledger-export"
CRON_LINE="*/30 * * * * cd ${BOT_DIR} && ${PYTHON_BIN} ${BOT_DIR}/scripts/export_trade_ledger.py >> ${BOT_DIR}/user_data/logs/export_ledger.log 2>&1 ${CRON_TAG}"

EXISTING_CRON="$(crontab -l 2>/dev/null || true)"
CLEAN_CRON="$(printf "%s\n" "${EXISTING_CRON}" | grep -v "${CRON_TAG}" || true)"
{
  [[ -n "${CLEAN_CRON}" ]] && printf "%s\n" "${CLEAN_CRON}"
  printf "%s\n" "${CRON_LINE}"
} | crontab -

echo "[OK] Installed 30-minute cron job:"
echo "     ${CRON_LINE}"

# Run ledger exporter immediately once to confirm clean exports
"${PYTHON_BIN}" "${BOT_DIR}/scripts/export_trade_ledger.py" || echo "[WARN] Initial export returned non-zero (DB may still be initializing)."

PUBLIC_IP="$(curl -fsS --max-time 4 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')"
echo ""
echo "================================================================"
echo " DEPLOYMENT COMPLETE — OKX FREQTRADE BOT IS LIVE 24/7!"
echo "================================================================"
echo " Mode:          $( [[ "${IS_DRY_RUN}" == "true" ]] && echo "DRY-RUN" || echo "LIVE" )"
echo " Strategy:      ${ACTIVE_STRATEGY:-PaxgWeeklySwingStrategy}"
echo " FreqUI URL:    http://${PUBLIC_IP}:8080"
echo " Security Tip:  Restrict port 8080 via UFW/Tailscale or use SSH tunnel:"
echo "                ssh -L 8080:127.0.0.1:8080 user@${PUBLIC_IP}"
echo " Check Logs:    docker compose logs -f freqtrade"
echo " Export Files:  ${BOT_DIR}/exports/trade_ledger.csv"
echo "                ${BOT_DIR}/exports/LIVE_BOT_STATUS.txt"
echo "================================================================"
