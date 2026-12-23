# -*- coding: utf-8 -*-
"""Layer 2: Ultra-Fast 1-Shot Parallel Race Oracle (Debate + Judge combined, max 12s)."""
import concurrent.futures
import json
import random
import re
import threading
import time
from pathlib import Path

import json_repair
import requests

from engine.cause_effect_memory import recall_relevant_lessons
from engine.free_llm_router import API_BASE_DEFAULT, get_free_gemini_keys
from engine.macro_radar import get_world_snapshot

BASE_DIR = Path(__file__).resolve().parent.parent
ORACLE_META_FILE = BASE_DIR / "cache" / "last_oracle_meta.json"


def _parallel_oracle_json(prompt: str, wait_cap: float = 12.0) -> tuple[dict | None, str]:
    keys = list(get_free_gemini_keys())
    if not keys:
        return None, ""
    indexed = [(i + 1, k) for i, k in enumerate(keys)]
    random.shuffle(indexed)
    p1, p2, p3 = indexed[0], indexed[1 % len(indexed)], indexed[2 % len(indexed)]

    plan = [
        ("gemini-4-helium", p1[0], p1[1], 1, 0.0),
        ("gemini-3.8-flash", p2[0], p2[1], 2, 0.0),
        ("gemini-2.5-flash", p3[0], p3[1], 3, 2.0),
    ]
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json",
        },
    }

    results, errors = {}, {}
    lock = threading.Lock()
    ev = threading.Event()
    wake_p3 = threading.Event()
    stop = threading.Event()
    t0 = time.monotonic()

    def _run(mdl, ki, key, prio, delay):
        if delay > 0:
            wake_p3.wait(timeout=delay)
        if stop.is_set():
            return
        try:
            r = requests.post(f"{API_BASE_DEFAULT}/{mdl}:generateContent?key={key}", json=payload, timeout=16)
            if r.status_code == 200:
                parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                raw = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
                parsed = json_repair.loads(cleaned)
                if isinstance(parsed, dict) and "macro_bias" in parsed:
                    with lock:
                        results[prio] = (mdl, parsed, time.monotonic() - t0)
                        if prio == 1:
                            stop.set()
                            wake_p3.set()
                    ev.set()
                    return
        except Exception:
            pass
        with lock:
            errors[prio] = mdl
            if 1 in errors and 2 in errors:
                wake_p3.set()
        ev.set()

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    for item in plan:
        ex.submit(_run, *item)

    chosen = None
    try:
        while True:
            elapsed = time.monotonic() - t0
            with lock:
                if 1 in results:
                    chosen = results[1]
                    break
                if 2 in results and (1 in errors or elapsed >= 6.0):
                    chosen = results[2]
                    break
                if 3 in results and ((1 in errors and 2 in errors) or elapsed >= wait_cap):
                    chosen = results[3]
                    break
                if len(errors) >= 3 or elapsed >= wait_cap + 6.0:
                    if results:
                        chosen = results[min(results.keys())]
                    break
            ev.clear()
            ev.wait(timeout=0.15)
    finally:
        stop.set()
        wake_p3.set()
        ex.shutdown(wait=False, cancel_futures=True)

    if chosen:
        mdl, data, dt = chosen
        print(f"⚡ [Oracle Parallel Race] ชนะด้วย {mdl} ใน {dt:.1f}s (bias={data.get('macro_bias')}, avoid={data.get('avoid_side')})", flush=True)
        return data, mdl
    return None, ""


def _save_oracle_meta(symbol: str, world: dict, gold_pro: dict | None, mode: str = ""):
    try:
        ORACLE_META_FILE.parent.mkdir(parents=True, exist_ok=True)
        cur = {}
        if ORACLE_META_FILE.exists():
            try:
                cur = json.loads(ORACLE_META_FILE.read_text(encoding="utf-8"))
                if not isinstance(cur, dict):
                    cur = {}
            except Exception:
                cur = {}
        gp = gold_pro or {}
        sym_u = str(symbol).upper().strip()
        entry_meta = {
            "timestamp_th": world.get("timestamp_th", ""),
            "shocks": world.get("shocks", []),
            "session": gp.get("session", ""),
            "gold_triggers": list(gp.get("pro_triggers", [])) + list(gp.get("smc_signals", [])),
            "usd_red_news": gp.get("usd_red_news", []),
        }
        if mode:
            cur[f"{str(mode).lower().strip()}:{sym_u}"] = entry_meta
        cur[sym_u] = entry_meta
        ORACLE_META_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def build_oracle_context(
    symbol: str,
    interval: str,
    regime: dict | None = None,
    gold_pro: dict | None = None,
    mode: str = "",
) -> str:
    world = get_world_snapshot(use_cache=True)
    memory_txt = recall_relevant_lessons(symbol, limit=6)
    _save_oracle_meta(symbol, world, gold_pro, mode=mode)

    prompt = (
        "You are a Hedge Fund Research Team (Bull Analyst + Bear Analyst + Chief Risk Judge).\n"
        "Use the 2025 empirical Gold backtest stats, live Cross-Assets (Oil/DXY/US10Y/VIX), Gold Killzones (NY ORB/Judas/SMC), and past mistakes.\n"
        "Return ONLY valid JSON with exact keys:\n"
        "{\n"
        '  "bull_case": "1-2 short Thai points",\n'
        '  "bear_case": "1-2 short Thai points",\n'
        '  "cause_effect_chain": "เหตุ -> ผล สั้นๆ 1 บรรทัด",\n'
        '  "risk_warning": "จุดเสี่ยง/ข่าวแดง/กับดักปี 68",\n'
        '  "macro_bias": "BULLISH|BEARISH|NEUTRAL",\n'
        '  "shock_level": "HIGH|MEDIUM|LOW",\n'
        '  "avoid_side": "UP|DOWN|NONE",\n'
        '  "oracle_summary_th": "สรุปฟันธงสั้นๆ 1-2 บรรทัด"\n'
        "}\n\n"
        f"Asset: {symbol} ({interval})\n"
        f"Macro Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {json.dumps(world.get('shocks', []), ensure_ascii=False)}\n"
        f"Gold Session/SMC/News: {json.dumps(gold_pro or {}, ensure_ascii=False)}\n"
        f"Headlines: {json.dumps(world.get('headlines', [])[:6], ensure_ascii=False)}\n"
        f"Tech Regime: {json.dumps(regime or {}, ensure_ascii=False)}\n"
        f"{memory_txt}"
    )

    verdict, _ = _parallel_oracle_json(prompt, wait_cap=12.0)
    return (
        f"=== V14.3 FAST ORACLE + 2025 EMPIRICAL BRAIN ({world.get('timestamp_th')}) ===\n"
        f"Cross-Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {world.get('shocks') or ['NONE']}\n"
        f"Gold Pro Session/SMC: {json.dumps(gold_pro or {}, ensure_ascii=False)}\n"
        f"Oracle Verdict JSON: {json.dumps(verdict or {}, ensure_ascii=False)}\n"
        f"{memory_txt}"
    )
