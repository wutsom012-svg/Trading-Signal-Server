#!/usr/bin/env bash
cd "$(dirname "$0")/.."
python hybrid_watcher.py -s XAUUSD BTCUSDT --interval 15m --higher-tf 1h 4h --conf 0.58 --gain 0.40 --mode loop --sleep 60 --quant
