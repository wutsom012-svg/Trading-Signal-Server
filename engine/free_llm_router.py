# -*- coding: utf-8 -*-
"""V12 Free-Only Parallel Race Router (Ported from ASF v896_free_router.py)."""
import concurrent.futures
import os
import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import json_repair
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
API_BASE_DEFAULT = "https://generativelanguage.googleapis.com/v1beta/models"
BLOCKED_PAID_SUFFIXES = ("NOXA",)
TH_TZ = timezone(timedelta(hours=7))


def mask_key(key: str) -> str:
    return f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "***"


def _load_env():
    load_dotenv(BASE_DIR / ".env", override=False)


def get_free_gemini_keys(explicit_key: str | None = None) -> list[str]:
    """Load & sanitize all free Google AI Studio keys (supports comma/semicolon/newline, blocks paid NOXA)."""
    _load_env()
    raw_blocks = [
        explicit_key or "",
        os.getenv("GEMINI_API_KEYS", ""),
        os.getenv("GOOGLE_API_KEYS", ""),
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("GOOGLE_API_KEY", ""),
    ]
    keys = []
    for block in raw_blocks:
        for k in re.split(r"[\s,;]+", block):
            k = k.strip().strip('"').strip("'")
            if not k or not k.startswith(("AIza", "AQ.")):
                continue
            if any(k.endswith(sfx) for sfx in BLOCKED_PAID_SUFFIXES):
                continue
            if k not in keys:
                keys.append(k)
    return keys


def get_backup_keys() -> tuple[list[str], list[str]]:
    """Return (openrouter_keys, deepseek_keys) as secondary fallback only."""
    _load_env()
    or_keys, ds_keys = [], []
    for env_name in ("OPENROUTER_API_KEYS", "OPENROUTER_API_KEY"):
        for k in re.split(r"[\s,;]+", os.getenv(env_name, "")):
            k = k.strip().strip('"').strip("'")
            if k.startswith("sk-or-") and k not in or_keys:
                or_keys.append(k)
    for env_name in ("DEEPSEEK_API_KEYS", "DEEPSEEK_API_KEY"):
        for k in re.split(r"[\s,;]+", os.getenv(env_name, "")):
            k = k.strip().strip('"').strip("'")
            if k.startswith("sk-") and not k.startswith("sk-or-") and k not in ds_keys:
                ds_keys.append(k)
    return or_keys, ds_keys


def _parse_signal_json(raw_txt: str) -> dict | None:
    if not raw_txt:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt.strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json_repair.loads(cleaned)
    except Exception:
        return None
    if isinstance(parsed, dict) and "scenario" in parsed:
        return parsed
    return None


def _call_native_gemini(api_key: str, model: str, prompt_text: str, temperature: float, timeout: float):
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(
        f"{API_BASE_DEFAULT}/{model}:generateContent?key={api_key}",
        json=payload,
        timeout=timeout,
    )
    if resp.status_code != 200:
        return None, None, f"HTTP {resp.status_code}"
    data = resp.json()
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    raw_txt = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
    parsed = _parse_signal_json(raw_txt)
    if not parsed:
        return None, None, "invalid JSON signal"
    usage = data.get("usageMetadata") or {}
    return parsed, usage, ""


def parallel_race_signal(
    prompt_text: str,
    keys: list[str] | None = None,
    temperature: float = 0.2,
    wait_cap: float = 18.0,
    flash_delay_sec: float = 3.0,
    tag: str = "TSS",
) -> tuple[dict | None, str, dict | None]:
    """Helium-24H Parallel Race: gemini-4-helium -> gemini-3.8-flash -> pocket gemini-2.5-flash (+3s)."""
    keys = list(keys) if keys else get_free_gemini_keys()
    if not keys:
        return None, "", None

    indexed_pool = [(i + 1, k) for i, k in enumerate(keys)]
    random.shuffle(indexed_pool)

    def _pick(pos: int):
        return indexed_pool[pos % len(indexed_pool)]

    p1, p2, p3 = _pick(0), _pick(1), _pick(2)
    race_plan = [
        ("gemini-4-helium", p1[0], p1[1], 1, 0.0),
        ("gemini-3.8-flash", p2[0], p2[1], 2, 0.0),
        ("gemini-2.5-flash", p3[0], p3[1], 3, flash_delay_sec),
    ]

    now_th = datetime.now(TH_TZ).strftime("%H:%M")
    plan_parts = []
    for m, ki, _, _, dl in race_plan:
        dl_txt = f" +{dl:.0f}s" if dl > 0 else ""
        plan_parts.append(f"{m}(K#{ki}{dl_txt})")
    plan_lbl = " | ".join(plan_parts)
    print(f"🏎️ [V12 Parallel Race {tag}] {now_th} น. (Helium-24H) -> {plan_lbl} [ลุ้นสูงสุด {wait_cap:.0f}s]", flush=True)

    results = {}
    errors = {}
    lock = threading.Lock()
    state_changed = threading.Event()
    wake_insurance = threading.Event()
    stop_race = threading.Event()
    t0 = time.monotonic()

    heavy_prios = {1, 2}
    last_p = 3

    def _worker(mdl: str, k_idx: int, api_key: str, prio: int, delay: float):
        if delay > 0:
            wake_insurance.wait(timeout=delay)
        if stop_race.is_set():
            return
        with lock:
            if any(p in results for p in heavy_prios):
                return
        req_timeout = 28.0 if prio < last_p else 35.0
        try:
            parsed, usage, err = _call_native_gemini(api_key, mdl, prompt_text, temperature, req_timeout)
            dt_sec = time.monotonic() - t0
            if parsed is not None:
                with lock:
                    results[prio] = (mdl, k_idx, parsed, usage, dt_sec)
                    if prio == 1:
                        stop_race.set()
                        wake_insurance.set()
                    elif prio == last_p and not stop_race.is_set():
                        print(f"🎒 [V12 Pocket {tag}] {mdl}(K#{k_idx}) ตุนในกระเป๋าแล้ว ({dt_sec:.1f}s) — รอลุ้นรุ่น 4 ต่อ...", flush=True)
                state_changed.set()
                return
            err_note = err
        except Exception as ex:
            err_note = re.sub(r"key=[A-Za-z0-9._-]+", "key=***", str(ex))[:60]

        with lock:
            errors[prio] = (mdl, k_idx, err_note)
            if all(p in errors for p in heavy_prios):
                wake_insurance.set()
        state_changed.set()

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(race_plan))
    for mdl, k_idx, api_key, prio, delay in race_plan:
        ex.submit(_worker, mdl, k_idx, api_key, prio, delay)

    chosen = None
    prio2_ready_at = None
    try:
        while True:
            elapsed = time.monotonic() - t0
            with lock:
                if 1 in results:
                    chosen = results[1]
                    break
                if 2 in results:
                    if 1 in errors:
                        chosen = results[2]
                        break
                    if prio2_ready_at is None:
                        prio2_ready_at = elapsed
                    if (elapsed - prio2_ready_at) >= 2.0 or elapsed >= wait_cap:
                        chosen = results[2]
                        break
                if last_p in results:
                    if all(p in errors for p in heavy_prios) or elapsed >= wait_cap:
                        chosen = results[last_p]
                        break
                if len(errors) >= len(race_plan):
                    break
                if elapsed >= wait_cap + 15.0:
                    if results:
                        chosen = results[min(results.keys())]
                    break
            state_changed.clear()
            state_changed.wait(timeout=0.15)
    finally:
        stop_race.set()
        wake_insurance.set()
        ex.shutdown(wait=False, cancel_futures=True)

    if chosen:
        w_mdl, w_kidx, w_parsed, w_usage, w_dt = chosen
        w_parsed["model_name"] = w_mdl
        print(
            f"🏆 [V12 Winner {tag}] {w_mdl} (K#{w_kidx}/{len(keys)}) ใน {w_dt:.1f}s "
            f"| scenario={w_parsed.get('scenario')} conf={w_parsed.get('confidence')}",
            flush=True,
        )
        return w_parsed, w_mdl, w_usage

    err_sum = ", ".join(f"{m}(K#{ki}):{em}" for m, ki, em in errors.values())
    print(f"⚠️ [V12 Parallel Race {tag}] รอบแรกยังไม่ผ่าน ({err_sum}) -> วนคีย์สำรอง...", flush=True)

    used_keys = {p1[1], p2[1], p3[1]}
    fallback_pool = [(ki, k) for ki, k in indexed_pool if k not in used_keys] + [(ki, k) for ki, k in indexed_pool if k in used_keys]
    for ki, api_key in fallback_pool:
        for mdl in ("gemini-2.5-flash", "gemini-3.1-flash-lite"):
            try:
                t1 = time.monotonic()
                parsed, usage, err = _call_native_gemini(api_key, mdl, prompt_text, temperature, 25.0)
                if parsed is not None:
                    parsed["model_name"] = mdl
                    print(
                        f"⚡ [V12 Fallback {tag}] สำเร็จด้วย {mdl} (K#{ki}) ใน {time.monotonic()-t1:.1f}s "
                        f"| scenario={parsed.get('scenario')} conf={parsed.get('confidence')}",
                        flush=True,
                    )
                    return parsed, mdl, usage
                if "401" in err or "403" in err or "429" in err:
                    break
            except Exception:
                continue

    return None, "", None
