import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
STATE_FILE = BASE_DIR / "cache" / "hybrid_state.json"

from crypto_data.getter import Config as GetterConfig, get_candles
from helper.risk_guard import pre_ai_gate, compute_market_regime


def load_env_file() -> dict:
    env_vars = dict(os.environ)
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if v and not env_vars.get(k):
                env_vars[k] = v
    return env_vars


def detect_real_keys(explicit_key: str | None = None):
    env_vars = load_env_file()
    ds_pool = [explicit_key or "", env_vars.get("DEEPSEEK_API_KEYS", ""), env_vars.get("DEEPSEEK_API_KEY", "")]
    raw_pool = [
        explicit_key or "",
        env_vars.get("GOOGLE_API_KEYS", ""),
        env_vars.get("GOOGLE_API_KEY", ""),
        env_vars.get("GEMINI_API_KEY", ""),
        env_vars.get("OPENROUTER_API_KEYS", ""),
        env_vars.get("OPENROUTER_API_KEY", ""),
    ]
    ds_keys, or_keys, gg_keys = [], [], []
    for block in ds_pool:
        for k in block.split(","):
            k = k.strip()
            if k.startswith("sk-") and not k.startswith("sk-or-") and k not in ds_keys:
                ds_keys.append(k)
    for block in raw_pool:
        for k in block.split(","):
            k = k.strip()
            if k.startswith("sk-or-") and k not in or_keys:
                or_keys.append(k)
            elif k.startswith(("AIza", "AQ.")) and k not in gg_keys:
                gg_keys.append(k)
    return ds_keys, or_keys, gg_keys


def resolve_provider_and_model(preferred_provider: str, preferred_model: str | None, explicit_key: str | None):
    ds_keys, or_keys, gg_keys = detect_real_keys(explicit_key)
    env_vars = load_env_file()
    rot_mode = env_vars.get("ROTATION_MODE", "gemini_first").strip().lower()
    is_ds_model = bool(preferred_model and "/" not in preferred_model and "deepseek" in preferred_model.lower())

    if preferred_provider == "deepseek" and ds_keys:
        return "deepseek", ds_keys[0], preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash"), f"DeepSeek ({len(ds_keys)})"
    if preferred_provider == "openrouter" and or_keys:
        return "openrouter", or_keys[0], preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free"), f"OpenRouter ({len(or_keys)})"
    if preferred_provider == "google" and gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-2.5-flash")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-2.5-flash"
        return "google", gg_keys[0], model, f"Google ({len(gg_keys)})"

    if (is_ds_model or rot_mode == "deepseek_first") and ds_keys:
        return "auto", ds_keys[0], preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash"), "Auto (deepseek_first)"
    if gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-2.5-flash")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-2.5-flash"
        return "auto", gg_keys[0], model, f"Auto (Gemini:{len(gg_keys)} / OR:{len(or_keys)})"
    if or_keys:
        return "auto", or_keys[0], preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free"), f"Auto (OR:{len(or_keys)})"
    return "auto", "", preferred_model or "gemini-2.5-flash", "Fallback"


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_analyzed": {}, "last_sent_ts": {}}


def _save_state(state: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def scan_trigger(symbol="XAUUSD", interval="1h", wick_ratio_threshold=1.8, spike_mult=1.15, force=False):
    GetterConfig.SYMBOL = symbol
    GetterConfig.INTERVAL = interval
    df = get_candles(interval=interval, limit=250)

    gate_ok, gate_reason, regime = pre_ai_gate(symbol, interval, df, force=force)

    macd = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()

    live, closed, prev_closed = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    atr = regime["atr"]
    closed_range = float(closed["high"] - closed["low"])
    live_range = float(live["high"] - live["low"])

    triggers = []
    for pat in regime["patterns"]:
        triggers.append(pat)

    if regime["lower_wick_ratio"] >= wick_ratio_threshold:
        triggers.append(f"LOWER_WICK_{regime['lower_wick_ratio']}x")
    if regime["upper_wick_ratio"] >= wick_ratio_threshold:
        triggers.append(f"UPPER_WICK_{regime['upper_wick_ratio']}x")
    if closed_range >= atr * spike_mult:
        triggers.append(f"BAR_RANGE_{round(closed_range, 2)}")
    elif live_range >= atr * (spike_mult * 1.15):
        triggers.append(f"LIVE_SPIKE_{round(live_range, 2)}")

    if float(hist.iloc[-3]) <= 0 < float(hist.iloc[-2]):
        triggers.append("MACD_BULL_CROSS")
    elif float(hist.iloc[-3]) >= 0 > float(hist.iloc[-2]):
        triggers.append("MACD_BEAR_CROSS")

    if df["volume"].tail(20).sum() > 0 and regime["vol_x"] >= 1.6:
        triggers.append(f"VOL_{regime['vol_x']}x")

    return {
        "gate_ok": gate_ok,
        "gate_reason": gate_reason,
        "regime": regime,
        "candle_time": regime["candle_time"],
        "price": regime["price"],
        "rsi": regime["rsi"],
        "adx": regime["adx"],
        "trend": regime["trend_state"],
        "vol_x": regime["vol_x"],
        "triggers": list(dict.fromkeys(triggers)),
    }


def main():
    parser = argparse.ArgumentParser(description="Hybrid Gold/Macro Veto-First Watcher (XAUUSD 1h + DXY/US10Y)")
    parser.add_argument("-s", "--symbols", nargs="+", default=["XAUUSD"])
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--higher-tf", nargs="+", default=["4h", "1d"])
    parser.add_argument("--provider", default="auto", choices=["auto", "deepseek", "google", "openrouter"])
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skill", default="sniper_momentum")
    parser.add_argument("--wick-ratio", type=float, default=1.8)
    parser.add_argument("--spike-mult", type=float, default=1.15)
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--gain", type=float, default=1.40)
    parser.add_argument("--cooldown", type=int, default=60)
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["once", "loop"], default="once")
    parser.add_argument("--sleep", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    active_provider, _, active_model, reason = resolve_provider_and_model(args.provider, args.model, args.api_key)
    state = _load_state()

    print("=" * 72)
    print(f"🥇 [HYBRID GOLD {args.interval}] สินทรัพย์: {args.symbols} | Conf >= {args.conf} | Gain >= {args.gain}% | Cooldown: {args.cooldown}m")
    print(f"🤖 โมเดลหลัก: {active_model} ({reason}) | Macro: DXY & US10Y Enabled")
    print("=" * 72)

    while True:
        for sym in args.symbols:
            try:
                cd_key = f"{sym}_{args.interval}"
                last_sent = float(state.get("last_sent_ts", {}).get(cd_key, 0.0))
                mins_since = (time.time() - last_sent) / 60.0
                if not args.force and last_sent > 0 and mins_since < args.cooldown:
                    print(f"🛡️ [{sym}] ติด Cooldown (เหลือ {round(args.cooldown - mins_since, 1)} นาที)")
                    continue

                info = scan_trigger(sym, args.interval, args.wick_ratio, args.spike_mult, force=args.force)
                print(
                    f"\n🥇 [{sym} {args.interval} | {info['candle_time']}] ราคา: {info['price']} | "
                    f"Trend: {info['trend']} | ADX: {info['adx']} | RSI: {info['rsi']} | "
                    f"ทริกเกอร์: {info['triggers'] or 'นิ่ง'}"
                )

                if not info["gate_ok"]:
                    print(f"🛑 [PRE-AI VETO] ข้าม {sym}: {info['gate_reason']}")
                    continue

                dedup_key = f"candle:{info['candle_time']}"
                already_done = state.get("last_analyzed", {}).get(cd_key) == dedup_key

                if args.force or (info["triggers"] and not already_done):
                    t_start = time.time()
                    env = {**load_env_file(), "TSS_RUN_ONCE": "1", "TSS_FORCE_PROVIDER": active_provider}
                    cmd = [
                        sys.executable, "main.py",
                        "-s", sym,
                        "--interval", args.interval,
                        "--higher-timeframes", *args.higher_tf,
                        "--preprocessors", "fibonacci", "price_change", "market_context",
                        "--inference-skill", args.skill,
                        "--iterations", "1",
                        "--confidence-threshold", str(args.conf),
                        "--gain-ratio-threshold", str(args.gain),
                        "--model-names", active_model,
                    ]
                    if args.quant:
                        cmd.append("--quant-enabled")
                    if args.dry_run:
                        cmd.append("--dry-run")

                    proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env, capture_output=True, text=True)
                    out_txt = proc.stdout or ""
                    if out_txt:
                        print(out_txt)
                    if proc.stderr:
                        print(proc.stderr)

                    sent = ("Chart sent to Telegram" in out_txt) or ("Signal sent to Telegram" in out_txt)
                    passed_dry = args.dry_run and ("Signal below thresholds" not in out_txt) and ("POST-AI HARD VETO" not in out_txt) and ("Chart image saved" in out_txt)

                    state.setdefault("last_analyzed", {})[cd_key] = dedup_key
                    if sent or passed_dry:
                        from helper.chart_archiver import archive_chart
                        archive_chart("hybrid", sym, args.interval, min_mtime=t_start)
                    if sent:
                        state.setdefault("last_sent_ts", {})[cd_key] = time.time()
                        print(f"🔒 ส่งสัญญาณ {sym} สำเร็จ -> เริ่ม Cooldown {args.cooldown} นาที")
                    _save_state(state)
                elif info["triggers"] and already_done:
                    print(f"⏭️ แท่ง {dedup_key} วิเคราะห์ไปแล้ว -> ข้าม")
                else:
                    print("😴 กราฟนิ่ง -> พัก AI")
            except Exception as e:
                print(f"⚠️ Error ({sym}): {e}")

        if args.mode == "once":
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
