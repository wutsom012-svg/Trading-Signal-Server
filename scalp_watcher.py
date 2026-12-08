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
STATE_FILE = BASE_DIR / "cache" / "scalp_state.json"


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
    ds_pool = [
        explicit_key or "",
        env_vars.get("DEEPSEEK_API_KEYS", ""),
        env_vars.get("DEEPSEEK_API_KEY", ""),
    ]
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
        model = preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash")
        return "deepseek", ds_keys[0], model, f"โหมดบังคับ DeepSeek ({len(ds_keys)} คีย์)"

    if preferred_provider == "openrouter" and or_keys:
        model = preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free")
        return "openrouter", or_keys[0], model, f"โหมดบังคับ OpenRouter ({len(or_keys)} คีย์)"

    if preferred_provider == "google" and gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-flash-lite-latest")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-flash-lite-latest"
        return "google", gg_keys[0], model, f"โหมดบังคับ Google AI Studio ({len(gg_keys)} คีย์)"

    summary = f"DS:{len(ds_keys)} / Gemini:{len(gg_keys)} / OR:{len(or_keys)}"

    if (is_ds_model or rot_mode == "deepseek_first") and ds_keys:
        model = preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash")
        return "auto", ds_keys[0], model, f"Auto Rotation (deepseek_first | {summary})"
    if rot_mode == "openrouter_first" and or_keys:
        model = preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free")
        return "auto", or_keys[0], model, f"Auto Rotation ({rot_mode} | {summary})"
    if gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-flash-lite-latest")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-flash-lite-latest"
        return "auto", gg_keys[0], model, f"Auto Rotation ({rot_mode} | {summary})"
    if or_keys:
        model = preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free")
        return "auto", or_keys[0], model, f"Auto Rotation (OpenRouter:{len(or_keys)})"
    if ds_keys:
        model = preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash")
        return "auto", ds_keys[0], model, f"Auto Rotation (DeepSeek:{len(ds_keys)})"

    return "auto", "", "gemini-flash-lite-latest", "ไม่พบคีย์ใน .env"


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


def scan_trigger(symbol="BTCUSDT", interval="5m", wick_ratio_threshold=2.2, spike_mult=1.35):
    from crypto_data.getter import Config as GetterConfig, get_candles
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
    vol_sma = df["volume"].rolling(20).mean().replace(0, np.nan)
    df["vol_ratio"] = (df["volume"] / vol_sma).fillna(1.0)

    live, closed, prev_closed = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    live_price = round(float(live["close"]), 2)
    atr = max(float(closed["atr"]), live_price * 0.001, 1e-6)

    safe_body = max(abs(closed["close"] - closed["open"]), atr * 0.25, 1e-6)
    upper_w = round(float((closed["high"] - max(closed["open"], closed["close"])) / safe_body), 2)
    lower_w = round(float((min(closed["open"], closed["close"]) - closed["low"]) / safe_body), 2)
    vol_x = round(float(closed["vol_ratio"]), 2)
    live_vol_x = round(float(live["vol_ratio"]), 2)
    rsi = round(float(live["rsi"]), 2)

    live_range = float(live["high"] - live["low"])
    closed_range = float(closed["high"] - closed["low"])
    swing_3_bars = float(df["high"].iloc[-3:].max() - df["low"].iloc[-3:].min())

    triggers = []
    trigger_mode = "candle"

    if live_range >= atr * spike_mult:
        triggers.append(f"LIVE_SPIKE_{round(live_range, 2)}")
        trigger_mode = "live"
    if closed_range >= atr * spike_mult:
        triggers.append(f"BAR_RANGE_{round(closed_range, 2)}")
    elif swing_3_bars >= atr * (spike_mult * 1.6):
        triggers.append(f"SWING_3BARS_{round(swing_3_bars, 2)}")

    if vol_x >= 0.6 or df["volume"].tail(20).sum() == 0:
        if lower_w >= wick_ratio_threshold:
            triggers.append(f"LOWER_WICK_{lower_w}x")
        if upper_w >= wick_ratio_threshold:
            triggers.append(f"UPPER_WICK_{upper_w}x")

    if df["volume"].tail(20).sum() > 0:
        if vol_x >= 1.8:
            triggers.append(f"VOL_{vol_x}x")
        elif live_vol_x >= 2.0:
            triggers.append(f"LIVE_VOL_{live_vol_x}x")
            trigger_mode = "live"

    if prev_closed["hist"] <= 0 < closed["hist"]:
        triggers.append("MACD_BULL_CROSS")
    elif prev_closed["hist"] >= 0 > closed["hist"]:
        triggers.append("MACD_BEAR_CROSS")

    if rsi <= 28:
        triggers.append(f"RSI_LOW_{rsi}")
    elif rsi >= 72:
        triggers.append(f"RSI_HIGH_{rsi}")

    return {
        "candle_time": str(closed["time"]),
        "live_time": str(live["time"]),
        "price": live_price,
        "rsi": rsi,
        "vol_x": vol_x,
        "atr": round(atr, 2),
        "live_range": round(live_range, 2),
        "triggers": triggers,
        "trigger_mode": trigger_mode,
    }


def invoke_scalp(args, symbol: str, active_provider: str, active_model: str) -> bool:
    t_start = time.time()
    env = {**load_env_file(), "TSS_RUN_ONCE": "1", "TSS_FORCE_PROVIDER": active_provider}
    if args.api_key:
        if args.api_key.startswith("sk-or-"):
            env["OPENROUTER_API_KEYS"] = args.api_key
        elif args.api_key.startswith("sk-"):
            env["DEEPSEEK_API_KEYS"] = args.api_key
        else:
            env["GOOGLE_API_KEYS"] = args.api_key

    cmd = [
        sys.executable, "main.py",
        "-s", symbol,
        "--interval", args.interval,
        "--higher-timeframes", *args.higher_tf,
        "--preprocessors", "fibonacci", "price_change", "market_context",
        "--inference-skill", args.skill,
        "--prompt-files", "prompts/scalp_5m_safe.txt",
        "--iterations", "1",
        "--confidence-threshold", str(args.conf),
        "--gain-ratio-threshold", str(args.gain),
        "--model-names", active_model,
    ]
    if args.quant:
        cmd.append("--quant-enabled")
    if args.dry_run:
        cmd.append("--dry-run")

    print(f"⚡ [SCALP {args.interval} | {active_provider.upper()} | {active_model}] กำลังวิเคราะห์...")
    proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env, capture_output=True, text=True)
    out_txt = proc.stdout or ""
    if out_txt:
        print(out_txt)
    if proc.stderr:
        print(proc.stderr)

    sent = "Chart sent to Telegram" in out_txt
    passed_dry = args.dry_run and ("Signal below thresholds" not in out_txt) and ("Chart image saved" in out_txt)
    if sent or passed_dry:
        from helper.chart_archiver import archive_chart
        archive_chart("scalp", symbol, args.interval, min_mtime=t_start)
    return sent


def main():
    parser = argparse.ArgumentParser(description="Engine 1: Full-Stack Scalp Watcher")
    parser.add_argument("-s", "--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", default="5m", choices=["5m", "10m", "15m"])
    parser.add_argument("--higher-tf", nargs="+", default=["15m", "1h"])
    parser.add_argument("--provider", default="auto", choices=["auto", "deepseek", "google", "openrouter"])
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skill", default="sniper_momentum", choices=["sniper_momentum", "risk_first", "market_structure", "default"])
    parser.add_argument("--wick-ratio", type=float, default=2.2)
    parser.add_argument("--spike-mult", type=float, default=1.35)
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--gain", type=float, default=0.40)
    parser.add_argument("--cooldown", type=int, default=20)
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["once", "loop"], default="loop")
    parser.add_argument("--sleep", type=int, default=45)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    active_provider, active_key, active_model, reason = resolve_provider_and_model(args.provider, args.model, args.api_key)
    masked_key = f"{active_key[:6]}...{active_key[-4:]}" if len(active_key) > 10 else "ไม่พบคีย์"
    state = _load_state()

    print("=" * 72)
    print(f"⚡ [MODE 1: SCALP {args.interval}] เหรียญ: {args.symbols} | Conf >= {args.conf} | Gain >= {args.gain}%")
    print(f"🔑 API ระบบ : {active_provider.upper()} ({masked_key}) -> {reason}")
    print(f"🤖 โมเดลหลัก : {active_model} | Skill: {args.skill}")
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

                info = scan_trigger(sym, args.interval, args.wick_ratio, args.spike_mult)
                dedup_key = f"live:{info['live_time']}" if info["trigger_mode"] == "live" else f"candle:{info['candle_time']}"
                already_done = state.get("last_analyzed", {}).get(cd_key) == dedup_key

                print(
                    f"\n⚡ [SCALP {sym} {args.interval} | {info['candle_time']}] ราคา: {info['price']} "
                    f"(สวิง: {info['live_range']} / ATR: {info['atr']}) | RSI: {info['rsi']} | Vol: {info['vol_x']}x | "
                    f"ทริกเกอร์: {info['triggers'] or 'นิ่ง'}"
                )

                if args.force or (info["triggers"] and not already_done):
                    signal_fired = invoke_scalp(args, sym, active_provider, active_model)
                    state.setdefault("last_analyzed", {})[cd_key] = dedup_key
                    if signal_fired:
                        state.setdefault("last_sent_ts", {})[cd_key] = time.time()
                        print(f"🔒 ส่งสัญญาณ {sym} สำเร็จ -> เริ่ม Cooldown {args.cooldown} นาที")
                    else:
                        print("ℹ️ ยังไม่ได้ส่งสัญญาณจริง -> ไม่นับ Cooldown")
                    _save_state(state)
                elif info["triggers"] and already_done:
                    print(f"⏭️ รอบ {dedup_key} วิเคราะห์ไปแล้ว -> ข้าม")
                else:
                    print("😴 กราฟนิ่ง -> พัก AI")
            except Exception as e:
                print(f"⚠️ Error ({sym}): {e}")

        if args.mode == "once":
            break
        print(f"\n⏳ [SCALP {args.interval}] รอสแกนรอบถัดไปใน {args.sleep} วินาที...")
        time.sleep(args.sleep)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 หยุดระบบ SCALP ENGINE เรียบร้อย")
