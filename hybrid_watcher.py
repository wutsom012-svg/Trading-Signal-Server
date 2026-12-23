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


def detect_real_keys(explicit_key=None):
    from engine.free_llm_router import get_free_gemini_keys, get_backup_keys
    gg_keys = get_free_gemini_keys(explicit_key)
    or_keys, ds_keys = get_backup_keys()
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
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-4-helium")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-4-helium"
        return "google", gg_keys[0], model, f"Google ({len(gg_keys)})"

    if (is_ds_model or rot_mode == "deepseek_first") and ds_keys:
        return "auto", ds_keys[0], preferred_model or env_vars.get("DEEPSEEK_MODEL", "deepseek-flash"), "Auto (deepseek_first)"
    if gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-4-helium")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-4-helium"
        return "auto", gg_keys[0], model, f"Auto (Gemini:{len(gg_keys)} / OR:{len(or_keys)})"
    if or_keys:
        return "auto", or_keys[0], preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free"), f"Auto (OR:{len(or_keys)})"
    return "auto", "", preferred_model or "gemini-4-helium", "Fallback"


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


def scan_trigger(symbol="XAUUSD", interval="1h", wick_ratio_threshold=1.8, spike_mult=1.0, force=False, strategy="ALL_PRO"):
    from crypto_data.getter import Config as GetterConfig, get_candles
    from engine.gold_pro_signals import analyze_gold_pro

    GetterConfig.SYMBOL = symbol
    GetterConfig.INTERVAL = interval
    df = get_candles(interval=interval, limit=250)
    gate_ok, gate_reason, regime = pre_ai_gate(symbol, interval, df, force=force)
    gold_pro = analyze_gold_pro(df, symbol=symbol, interval=interval, strategy=strategy)

    if not force and gold_pro.get("rollover_blocked"):
        gate_ok = False
        gate_reason = f"VETO_GOLD_ROLLOVER_SPREAD ({gold_pro.get('th_time')})"

    triggers = []
    htf_dir = regime.get("htf_trend", "UNKNOWN")
    if strategy == "MODE_A_DIP_15M":
        if "S6_DIP_UP" in regime["patterns"] and htf_dir == "UP":
            triggers.append("S6_DIP_UP")
        if "S6_DIP_DOWN" in regime["patterns"] and htf_dir == "DOWN":
            triggers.append("S6_DIP_DOWN")
    else:
        if strategy in ("ALL_PRO", "EMA_PULLBACK"):
            triggers.extend(regime["patterns"])
            if regime["trend_state"] == "STRONG_UP" and regime["lower_wick_ratio"] >= wick_ratio_threshold:
                triggers.append(f"LOWER_WICK_{regime['lower_wick_ratio']}x")
            if regime["trend_state"] == "STRONG_DOWN" and regime["upper_wick_ratio"] >= wick_ratio_threshold:
                triggers.append(f"UPPER_WICK_{regime['upper_wick_ratio']}x")
        triggers.extend(gold_pro.get("pro_triggers", []))
    regime["session"] = gold_pro.get("session", "")
    regime["smc_signals"] = gold_pro.get("smc_signals", [])

    return {
        "gate_ok": gate_ok,
        "gate_reason": gate_reason,
        "regime": regime,
        "gold_pro": gold_pro,
        "candle_time": regime["candle_time"],
        "live_time": regime["live_time"],
        "price": regime["price"],
        "rsi": regime["rsi"],
        "adx": regime["adx"],
        "trend": f"{regime['trend_state']}(HTF:{regime.get('htf_trend', '?')}) | {gold_pro.get('session', '')}",
        "vol_x": regime["vol_x"],
        "atr": round(regime["atr"], 2),
        "live_range": round(float(df.iloc[-1]["high"] - df.iloc[-1]["low"]), 2),
        "triggers": list(dict.fromkeys(triggers)),
        "trigger_mode": "candle",
    }


def main():
    parser = argparse.ArgumentParser(description="Hybrid Gold/Macro Veto-First Watcher (XAUUSD 1h + DXY/US10Y)")
    parser.add_argument("-s", "--symbols", nargs="+", default=["XAUUSD"])
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--higher-tf", nargs="+", default=["1h", "4h"])
    parser.add_argument("--provider", default="auto", choices=["auto", "deepseek", "google", "openrouter"])
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skill", default="sniper_momentum")
    parser.add_argument("--wick-ratio", type=float, default=1.8)
    parser.add_argument("--spike-mult", type=float, default=1.15)
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--gain", type=float, default=0.25)
    parser.add_argument("--cooldown", type=int, default=15)
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["once", "loop"], default="once")
    parser.add_argument("--sleep", type=int, default=60)
    parser.add_argument("--strategy", default=os.getenv("GOLD_STRATEGY", "MODE_A_DIP_15M"), choices=["MODE_A_DIP_15M", "ALL_PRO", "EMA_PULLBACK", "SESSION_ORB_NY", "ASIAN_JUDAS_SWEEP"])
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

                info = scan_trigger(sym, args.interval, args.wick_ratio, args.spike_mult, force=args.force, strategy=args.strategy)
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
                    oracle_ctx = ""
                    try:
                        from engine.oracle_debate import build_oracle_context
                        oracle_ctx = build_oracle_context(sym, args.interval, info.get("regime"), gold_pro=info.get("gold_pro"), mode="hybrid")
                        print("🔮 [V14 Gold Pro Oracle] แนบ Macro + Session/Judas/ORB + Debate + Memory สำเร็จ", flush=True)
                    except Exception as _oe:
                        print(f"⚠️ [V14 Oracle] ข้ามชั้น Macro ชั่วคราว: {_oe}", flush=True)
                    env = {**load_env_file(), "TSS_RUN_ONCE": "1", "TSS_FORCE_PROVIDER": active_provider, "TSS_ORACLE_CONTEXT": oracle_ctx}
                    cmd = [
                        sys.executable, "main.py",
                        "-s", sym,
                        "--interval", args.interval,
                        "--higher-timeframes", *args.higher_tf,
                        "--preprocessors", "fibonacci", "price_change", "market_context",
                        "--inference-skill", args.skill,
                        "--prompt-files", "prompts/gold_mode_a.txt",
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
                    if args.dry_run:
                        print("🧪 [DRY RUN] ข้ามการบันทึก State และไม่เขียนไม้ทดสอบลง chart_index.csv")
                    else:
                        state.setdefault("last_analyzed", {})[cd_key] = dedup_key
                        if sent:
                            from helper.chart_archiver import archive_chart
                            archive_chart("hybrid", sym, args.interval, min_mtime=t_start)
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
