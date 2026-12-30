#!/usr/bin/env bash
# ==============================================================================
# OKX Freqtrade Backtest Runner (180 Days | Maker 0.04% & Taker 0.10%)
# ==============================================================================
# Downloads 180 days of OKX Spot candles (5m, 15m, 4h, 1d) and backtests both:
#   1. PaxgWeeklySwingStrategy (Engine 1 — 4H Weekly Swing)
#   2. PaxgMaker5mStrategy     (Engine 2 — 5m Maker Cashflow)
# with --enable-protections and realistic OKX fees.
#
# Optional overrides:
#   DAYS=180 PAIRS="PAXG/USDT BTC/USDT" FEE_MODE=both ./scripts/run_backtest.sh
#   FEE_MODE can be: maker | taker | both (default: both)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BOT_DIR}"

DAYS="${DAYS:-180}"
PAIRS="${PAIRS:-PAXG/USDT BTC/USDT}"
FEE_MODE="${FEE_MODE:-both}"
MAKER_FEE="0.0004"  # 0.04% OKX Maker (Post-Only Limit)
TAKER_FEE="0.0010"  # 0.10% OKX Taker (Market / Stress Test)

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker is not installed. Run ./scripts/deploy_vps.sh or install Docker first."
  exit 1
fi

mkdir -p user_data/data user_data/logs user_data/backtest_results exports

echo "================================================================"
echo " [1/3] Downloading ${DAYS} days of OKX Spot OHLCV candles..."
echo "       Pairs:      ${PAIRS}"
echo "       Timeframes: 5m, 15m, 4h, 1d"
echo "================================================================"
# shellcheck disable=SC2086
docker compose run --rm \
  -e FREQTRADE__TELEGRAM__ENABLED=false \
  freqtrade download-data \
  --exchange okx \
  --trading-mode spot \
  --pairs ${PAIRS} \
  --timeframes 5m 15m 4h 1d \
  --days "${DAYS}" \
  --config /freqtrade/user_data/config.json

run_bt() {
  local strategy="$1"
  local fee="$2"
  local label="$3"

  echo ""
  echo "================================================================"
  echo " Backtesting ${strategy} | ${label} (fee=${fee}) + Protections"
  echo "================================================================"
  docker compose run --rm \
    -e FREQTRADE__TELEGRAM__ENABLED=false \
    freqtrade backtesting \
    --config /freqtrade/user_data/config.json \
    --strategy "${strategy}" \
    --fee "${fee}" \
    --enable-protections \
    --breakdown month \
    --cache none \
    --export trades
}

echo ""
echo "================================================================"
echo " [2/3] Running Backtest — Engine 1: PaxgWeeklySwingStrategy (4H)"
echo "================================================================"
if [[ "${FEE_MODE}" == "maker" || "${FEE_MODE}" == "both" ]]; then
  run_bt "PaxgWeeklySwingStrategy" "${MAKER_FEE}" "OKX Maker 0.04%"
fi
if [[ "${FEE_MODE}" == "taker" || "${FEE_MODE}" == "both" ]]; then
  run_bt "PaxgWeeklySwingStrategy" "${TAKER_FEE}" "OKX Taker 0.10% Stress-Test"
fi

echo ""
echo "================================================================"
echo " [3/3] Running Backtest — Engine 2: PaxgMaker5mStrategy (5m)"
echo "================================================================"
if [[ "${FEE_MODE}" == "maker" || "${FEE_MODE}" == "both" ]]; then
  run_bt "PaxgMaker5mStrategy" "${MAKER_FEE}" "OKX Maker 0.04%"
fi
if [[ "${FEE_MODE}" == "taker" || "${FEE_MODE}" == "both" ]]; then
  run_bt "PaxgMaker5mStrategy" "${TAKER_FEE}" "OKX Taker 0.10% Stress-Test"
fi

echo ""
echo "[DONE] Backtests completed! Reports saved under: ${BOT_DIR}/user_data/backtest_results/"
