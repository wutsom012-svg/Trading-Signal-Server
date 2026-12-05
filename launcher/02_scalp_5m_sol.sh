#!/usr/bin/env bash
cd "$(dirname "$0")/.."
python scalp_watcher.py -s SOLUSDT --provider auto --interval 5m --higher-tf 15m 1h --conf 0.55 --cooldown 20 --sleep 45 --quant
