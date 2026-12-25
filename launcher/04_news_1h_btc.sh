#!/usr/bin/env bash
cd "$(dirname "$0")/.."
# news_watcher.py ถูกย้ายไป archive/news_radar_v156/ แล้ว — ใช้ boom_hunter.py (Macro Boom + News Intel) แทน
python boom_hunter.py -s XAUUSD --interval 1h --cooldown 360
