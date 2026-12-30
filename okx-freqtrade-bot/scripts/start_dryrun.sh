#!/usr/bin/env bash
# ==============================================================================
# OKX Freqtrade — Start Dry-Run Stack + FreqUI Dashboard (Port 8080)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BOT_DIR}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker is not installed. Please install Docker + Docker Compose first."
  exit 1
fi

mkdir -p user_data/logs user_data/data exports

# Verify safety: config.json must still be in dry_run: true
if ! python3 -c 'import json,sys; c=json.load(open("user_data/config.json")); sys.exit(0 if c.get("dry_run") is True else 1)'; then
  echo "[ERROR] user_data/config.json has dry_run != true!"
  echo "        Refusing to run start_dryrun.sh on a LIVE configuration."
  echo "        Set \"dry_run\": true in user_data/config.json or use 'docker compose up -d' for LIVE."
  exit 1
fi

gen_hex() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  else
    python3 -c 'import secrets; print(secrets.token_hex(32))'
  fi
}

# Bootstrap .env automatically on first Dry-Run launch
if [[ ! -f ".env" ]]; then
  echo "[INFO] .env not found — creating from .env.example with random JWT/WS secrets..."
  cp .env.example .env
  chmod 600 .env
  JWT_VAL="$(gen_hex)"
  WS_VAL="$(gen_hex)"
  python3 - "$JWT_VAL" "$WS_VAL" <<'PY'
import sys
from pathlib import Path
jwt_val, ws_val = sys.argv[1], sys.argv[2]
p = Path(".env")
txt = p.read_text(encoding="utf-8")
txt = txt.replace("REPLACE_WITH_32_PLUS_CHAR_RANDOM_JWT_SECRET_KEY", jwt_val)
txt = txt.replace("REPLACE_WITH_32_PLUS_CHAR_RANDOM_WS_TOKEN", ws_val)
txt = txt.replace("REPLACE_WITH_STRONG_UNIQUE_PASSWORD", "DryRunAdmin123!")
p.write_text(txt, encoding="utf-8")
PY
  echo "[WARN] Created default .env for Dry-Run. Edit .env to set FREQUI_PASS & Telegram credentials!"
fi

# Read key values from .env for startup diagnostics
set -a
# shellcheck disable=SC1091
source .env
set +a

# Avoid startup crash if Telegram token is still placeholder in dry-run
EXTRA_ENV=()
if [[ -z "${TELEGRAM_TOKEN:-}" || "${TELEGRAM_TOKEN}" == *"REPLACE_WITH_"* ]]; then
  echo "[WARN] TELEGRAM_TOKEN is not configured yet — starting Dry-Run with Telegram disabled."
  echo "       Fill TELEGRAM_TOKEN & TELEGRAM_CHAT_ID in .env and restart to enable Telegram."
  export TELEGRAM_ENABLED="false"
fi

export DB_FILENAME="${DB_FILENAME:-tradesv3.dryrun.sqlite}"
export ACTIVE_STRATEGY="${ACTIVE_STRATEGY:-PaxgWeeklySwingStrategy}"

echo "[INFO] Starting OKX Freqtrade Bot (DRY-RUN | Strategy: ${ACTIVE_STRATEGY})..."
docker compose up -d

HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
echo ""
echo "================================================================"
echo " OKX Freqtrade Bot is RUNNING in DRY-RUN mode!"
echo "================================================================"
echo " Strategy:       ${ACTIVE_STRATEGY}"
echo " Database:       user_data/${DB_FILENAME}"
echo " FreqUI (Local): http://localhost:8080"
if [[ -n "${HOST_IP}" ]]; then
  echo " FreqUI (LAN):   http://${HOST_IP}:8080"
fi
echo " Login User:     ${FREQUI_USER:-freqtrader}"
echo "----------------------------------------------------------------"
echo " Logs:           docker compose logs -f freqtrade"
echo " Export Ledger:  python3 scripts/export_trade_ledger.py"
echo " Stop Bot:       docker compose down"
echo "================================================================"
