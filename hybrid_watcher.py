import os
import sys
import time
import argparse
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from crypto_data.getter import Config as GetterConfig, get_candles


def scan_trigger(symbol="BTCUSDT", interval="15m", wick_ratio_threshold=2.0):
    GetterConfig.SYMBOL = symbol
    GetterConfig.INTERVAL = interval
    df = get_candles(interval=interval, limit=100)

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = (100 - (100 / (1 + gain / loss.replace(0, np.nan)))).fillna(50.0)

    macd = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean().bfill()
    df["vol_ratio"] = (df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)).fillna(1.0)

    last, prev = df.iloc[-1], df.iloc[-2]
    body = max(abs(last["close"] - last["open"]), last["atr"] * 0.05, 1e-6)
    upper_w = round(float((last["high"] - max(last["open"], last["close"])) / body), 2)
    lower_w = round(float((min(last["open"], last["close"]) - last["low"]) / body), 2)
    vol_x = round(float(last["vol_ratio"]), 2)
    rsi = round(float(last["rsi"]), 2)

    triggers = []
    if lower_w >= wick_ratio_threshold:
        triggers.append(f"LOWER_WICK_{lower_w}x")
    if upper_w >= wick_ratio_threshold:
        triggers.append(f"UPPER_WICK_{upper_w}x")
    if vol_x >= 1.8 and df["volume"].tail(20).sum() > 0:
        triggers.append(f"VOL_{vol_x}x")
    if prev["hist"] <= 0 < last["hist"]:
        triggers.append("MACD_BULL_CROSS")
    elif prev["hist"] >= 0 > last["hist"]:
        triggers.append("MACD_BEAR_CROSS")
    if rsi <= 28:
        triggers.append(f"RSI_LOW_{rsi}")
    elif rsi >= 72:
        triggers.append(f"RSI_HIGH_{rsi}")

    return {"price": round(float(last["close"]), 2), "rsi": rsi, "vol_x": vol_x, "upper_w": upper_w, "lower_w": lower_w, "triggers": triggers}


def main():
    parser = argparse.ArgumentParser(description="Hybrid Pure-Tech Watcher (Crypto + XAUUSD Gold)")
    parser.add_argument("-s", "--symbols", nargs="+", default=["BTCUSDT", "XAUUSD"])
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--higher-tf", nargs="+", default=["1h", "4h"])
    parser.add_argument("--wick-ratio", type=float, default=2.0)
    parser.add_argument("--conf", type=float, default=0.58)
    parser.add_argument("--gain", type=float, default=0.40)
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["once", "loop"], default="once")
    parser.add_argument("--sleep", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    while True:
        for sym in args.symbols:
            try:
                info = scan_trigger(sym, args.interval, args.wick_ratio)
                print(f"\n📊 [{sym} {args.interval}] ราคา: {info['price']} | RSI: {info['rsi']} | Vol: {info['vol_x']}x | ไส้ บน/ล่าง: {info['upper_w']}x/{info['lower_w']}x | ทริกเกอร์: {info['triggers'] or 'นิ่ง'}")
                if args.force or info["triggers"]:
                    t_start = time.time()
                    cmd = [
                        sys.executable, "main.py",
                        "-s", sym,
                        "--interval", args.interval,
                        "--higher-timeframes", *args.higher_tf,
                        "--preprocessors", "fibonacci", "price_change", "market_context",
                        "--inference-skill", "sniper_momentum",
                        "--iterations", "1",
                        "--confidence-threshold", str(args.conf),
                        "--gain-ratio-threshold", str(args.gain),
                    ]
                    if args.quant:
                        cmd.append("--quant-enabled")
                    if args.dry_run:
                        cmd.append("--dry-run")
                    proc = subprocess.run(cmd, cwd=str(BASE_DIR), env={**os.environ, "TSS_RUN_ONCE": "1"}, capture_output=True, text=True)
                    out_txt = proc.stdout or ""
                    if out_txt:
                        print(out_txt)
                    if proc.stderr:
                        print(proc.stderr)
                    sent = "Chart sent to Telegram" in out_txt
                    passed_dry = args.dry_run and ("Signal below thresholds" not in out_txt) and ("Chart image saved" in out_txt)
                    if sent or passed_dry:
                        from helper.chart_archiver import archive_chart
                        archive_chart("hybrid", sym, args.interval, min_mtime=t_start)
                else:
                    print("😴 กราฟนิ่ง -> พัก AI")
            except Exception as e:
                print(f"⚠️ Error ({sym}): {e}")
        if args.mode == "once":
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
