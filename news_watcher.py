import os
import re
import sys
import json
import time
import hashlib
import argparse
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
CACHE_FILE = BASE_DIR / "cache" / "seen_news_ids.json"
HIGH_WORDS = [
    "fed", "fomc", "cpi", "nfp", "powell", "rate cut", "rate hike", "etf",
    "sec", "hack", "exploit", "bankrupt", "tariff", "war", "recession", "liquidation",
]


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
    raw_pool = [
        explicit_key or "",
        env_vars.get("GOOGLE_API_KEYS", ""),
        env_vars.get("GOOGLE_API_KEY", ""),
        env_vars.get("GEMINI_API_KEY", ""),
        env_vars.get("OPENROUTER_API_KEYS", ""),
        env_vars.get("OPENROUTER_API_KEY", ""),
    ]
    or_keys, gg_keys = [], []
    for block in raw_pool:
        for k in block.split(","):
            k = k.strip()
            if k.startswith("sk-or-") and k not in or_keys:
                or_keys.append(k)
            elif k.startswith(("AIza", "AQ.")) and k not in gg_keys:
                gg_keys.append(k)
    return or_keys, gg_keys


def resolve_provider_and_model(preferred_provider: str, preferred_model: str | None, explicit_key: str | None):
    or_keys, gg_keys = detect_real_keys(explicit_key)
    env_vars = load_env_file()
    if preferred_provider == "openrouter" and or_keys:
        return "openrouter", or_keys[0], (preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free")), "โหมดบังคับ OpenRouter"
    if preferred_provider == "google" and gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-2.5-flash")
        return "google", gg_keys[0], model, "โหมดบังคับ Google AI Studio"
    if gg_keys:
        model = preferred_model or env_vars.get("GOOGLE_MODEL", "gemini-2.5-flash")
        if "/" in model and not model.startswith("models/"):
            model = "gemini-2.5-flash"
        return "auto", gg_keys[0], model, f"Auto Rotation (Gemini:{len(gg_keys)} / OR:{len(or_keys)})"
    if or_keys:
        return "auto", or_keys[0], (preferred_model or env_vars.get("OPENROUTER_MODEL_FAST", "openrouter/free")), f"Auto Rotation (OR:{len(or_keys)})"
    return "auto", "", "gemini-2.5-flash", "ไม่พบคีย์ใน .env"


def _fetch_news_items(symbol: str, max_results: int = 5) -> list[dict]:
    try:
        from web.search import search_web_context as repo_web_search
        raw = repo_web_search(symbol, max_results=max_results)
        if isinstance(raw, dict) and raw.get("results"):
            return raw["results"]
    except Exception:
        pass

    items = []
    try:
        ff = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=10).json()
        now_utc = datetime.now(timezone.utc)
        for ev in ff:
            if ev.get("country") == "USD" and ev.get("impact") == "High":
                try:
                    ev_dt = datetime.fromisoformat(str(ev.get("date", "")).replace("Z", "+00:00"))
                    if abs((ev_dt - now_utc).total_seconds()) <= 7200:
                        items.append({"title": f"USD High Impact: {ev.get('title')}", "source": "ForexFactory", "score": 22.0})
                except Exception:
                    pass
    except Exception:
        pass

    for src, url in [("CoinTelegraph", "https://cointelegraph.com/rss"), ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/")]:
        try:
            r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                low = title.lower()
                hits = sum(1 for w in HIGH_WORDS if re.search(rf"\b{re.escape(w)}\b", low))
                sym_hit = 1 if symbol.replace("USDT", "").lower() in low else 0
                score = float(hits * 9 + sym_hit * 6)
                if title:
                    items.append({"title": title, "source": src, "score": score})
        except Exception:
            pass

    items.sort(key=lambda x: x.get("score", 0), reverse=True)
    return items[:max_results]


def load_seen() -> set:
    if CACHE_FILE.exists():
        try:
            return set(json.loads(CACHE_FILE.read_text(encoding="utf-8")))
        except Exception:
            return set()
    return set()


def save_seen(seen_set: set):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(list(seen_set)[-500:], ensure_ascii=False, indent=2), encoding="utf-8")


def invoke_news_trade(args, symbol: str, active_provider: str, active_model: str):
    t_start = time.time()
    env = {**load_env_file(), "TSS_RUN_ONCE": "1", "TSS_FORCE_PROVIDER": active_provider}
    cmd = [
        sys.executable, "main.py",
        "-s", symbol,
        "--interval", args.interval,
        "--higher-timeframes", *args.higher_tf,
        "--preprocessors", "fibonacci", "price_change",
        "--inference-skill", args.skill,
        "--prompt-files", "prompts/news_swing_trading.txt",
        "--iterations", "1",
        "--confidence-threshold", str(args.conf),
        "--gain-ratio-threshold", str(args.gain),
        "--web-search-enabled",
        "--web-search-max-results", "5",
        "--model-names", active_model,
    ]
    if args.quant:
        cmd.append("--quant-enabled")
    if args.dry_run:
        cmd.append("--dry-run")

    print(f"📰 [NEWS {args.interval} | {active_provider.upper()} | {active_model}] กำลังวิเคราะห์ข่าว + กราฟ...")
    proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env, capture_output=True, text=True)
    out_txt = proc.stdout or ""
    if out_txt:
        print(out_txt)
    if proc.stderr:
        print(proc.stderr)

    sent = ("Chart sent to Telegram" in out_txt) or ("Signal sent to Telegram" in out_txt)
    passed_dry = args.dry_run and ("Signal below thresholds" not in out_txt) and ("Chart image saved" in out_txt)
    if sent or passed_dry:
        from helper.chart_archiver import archive_chart
        archive_chart("news", symbol, args.interval, min_mtime=t_start)


def main():
    parser = argparse.ArgumentParser(description="Engine 2: Full-Stack News & Macro Watcher")
    parser.add_argument("-s", "--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", default="1h", choices=["15m", "30m", "1h", "2h", "4h", "1d"])
    parser.add_argument("--higher-tf", nargs="+", default=["4h", "1d"])
    parser.add_argument("--provider", default="auto", choices=["auto", "google", "openrouter"])
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skill", default="market_structure", choices=["market_structure", "risk_first", "sniper_momentum", "default"])
    parser.add_argument("--min-news-score", type=float, default=18.0)
    parser.add_argument("--conf", type=float, default=0.62)
    parser.add_argument("--gain", type=float, default=1.20)
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["once", "loop"], default="loop")
    parser.add_argument("--sleep", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    active_provider, active_key, active_model, reason = resolve_provider_and_model(args.provider, args.model, args.api_key)
    masked_key = f"{active_key[:6]}...{active_key[-4:]}" if len(active_key) > 10 else "ไม่พบคีย์"
    seen_ids = load_seen()

    print("=" * 72)
    print(f"📰 [MODE 2: NEWS & MACRO {args.interval}] เหรียญ: {args.symbols}")
    print(f"🔑 API ระบบ : {active_provider.upper()} ({masked_key}) -> {reason}")
    print(f"🤖 โมเดลหลัก : {active_model}")
    print("=" * 72)

    while True:
        for sym in args.symbols:
            try:
                results = _fetch_news_items(sym, max_results=5)
                fresh_hot = []
                for item in results:
                    nid = hashlib.md5(item["title"].encode("utf-8")).hexdigest()
                    is_new = nid not in seen_ids
                    seen_ids.add(nid)
                    if is_new and item.get("score", 0) >= args.min_news_score:
                        fresh_hot.append(item)
                save_seen(seen_ids)

                if fresh_hot:
                    print(f"\n🔥 [NEWS {sym}] พบข่าวแรง {len(fresh_hot)} รายการ:")
                    for n in fresh_hot:
                        print(f"   • (Score {n['score']:.1f}) [{n['source']}] {n['title']}")
                    invoke_news_trade(args, sym, active_provider, active_model)
                elif args.force:
                    print(f"\n⚡ [NEWS {sym}] บังคับรันวิเคราะห์ข่าวล่าสุดทันที (--force)")
                    invoke_news_trade(args, sym, active_provider, active_model)
                else:
                    top_title = results[0]["title"] if results else "ไม่มีข่าวใหม่"
                    top_score = results[0]["score"] if results else 0.0
                    print(f"😴 [NEWS {sym}] ยังไม่มีข่าวแรงใหม่ (สูงสุด Score {top_score:.1f}: {top_title[:60]}...)")
            except Exception as e:
                print(f"⚠️ Error ({sym}): {e}")

        if args.mode == "once":
            break
        print(f"\n⏳ [NEWS {args.interval}] รอเช็กข่าวรอบถัดไปใน {args.sleep} วินาที...")
        time.sleep(args.sleep)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 หยุดระบบ NEWS ENGINE เรียบร้อย")
