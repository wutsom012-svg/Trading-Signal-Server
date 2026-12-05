#!/usr/bin/env bash
cd "$(dirname "$0")/.."
python news_watcher.py -s BTCUSDT --provider auto --interval 1h --higher-tf 4h 1d --conf 0.62 --gain 1.20 --mode loop --sleep 300 --quant
