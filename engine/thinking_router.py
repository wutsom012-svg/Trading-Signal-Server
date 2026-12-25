# -*- coding: utf-8 -*-
"""V20 Gemini Free Thinking Committee Router (Gemini Free ONLY — zero DeepSeek/OpenRouter)."""
from __future__ import annotations

import random
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import json_repair
import requests

from engine.free_llm_router import API_BASE_DEFAULT, get_free_gemini_keys, mask_key

TH_TZ = timezone(timedelta(hours=7))

# Ordered Gemini Free model cascade: Thinking models first -> proven HTTP 200 fallback
MODEL_CASCADE: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "gemini-4-helium",
        {
            "temperature": 0.2,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 4096},
        },
    ),
    (
        "gemini-3.8-flash",
        {
            "temperature": 0.2,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 4096},
        },
    ),
    (
        "gemini-2.5-flash",
        {
            "temperature": 0.2,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 4096},
        },
    ),
)

REQUIRED_KEYS = ("decision", "conviction", "devils_advocate", "reasons", "macro_alignment")


def _now_th_str() -> str:
    return datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")


def _sanitize_error(err: Any, keys: list[str] | None = None) -> str:
    msg = str(err or "")
    msg = re.sub(r"key=[A-Za-z0-9._-]+", "key=***", msg)
    for k in keys or ():
        if k and k in msg:
            msg = msg.replace(k, mask_key(k))
    return msg[:160]


def _extract_response_text(payload: dict[str, Any]) -> str:
    """Extract final answer text from Gemini generateContent response, skipping thought parts."""
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return ""

    answer_parts: list[str] = []
    fallback_parts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        txt = part.get("text")
        if not isinstance(txt, str) or not txt.strip():
            continue
        fallback_parts.append(txt)
        if not part.get("thought"):
            answer_parts.append(txt)

    chosen = answer_parts if answer_parts else fallback_parts
    return "\n".join(chosen).strip()


def parse_committee_json(raw_txt: str) -> dict[str, Any] | None:
    """Parse & validate Chief Risk Officer committee JSON using json_repair."""
    if not isinstance(raw_txt, str) or not raw_txt.strip():
        return None

    cleaned = raw_txt.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        parsed = json_repair.loads(cleaned)
    except Exception:
        return None

    if not isinstance(parsed, dict):
        return None

    for key in REQUIRED_KEYS:
        if key not in parsed:
            return None

    decision = str(parsed.get("decision") or "").strip().upper()
    if decision not in {"APPROVE", "REJECT"}:
        return None

    raw_conv = parsed.get("conviction")
    if isinstance(raw_conv, bool):
        return None
    try:
        conv_num = float(raw_conv)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= conv_num <= 100.0):
        return None
    conviction = int(round(conv_num))

    devils_advocate = str(parsed.get("devils_advocate") or "").strip()
    if not devils_advocate:
        return None

    raw_reasons = parsed.get("reasons")
    if not isinstance(raw_reasons, list):
        return None
    reasons = [str(item).strip() for item in raw_reasons if str(item or "").strip()]
    if not reasons:
        return None
    reasons = reasons[:3]

    macro_alignment = str(parsed.get("macro_alignment") or "").strip()
    if not macro_alignment:
        return None

    return {
        "decision": decision,
        "conviction": conviction,
        "devils_advocate": devils_advocate,
        "reasons": reasons,
        "macro_alignment": macro_alignment,
    }


def _call_gemini_model(
    api_key: str,
    model: str,
    gen_config: dict[str, Any],
    prompt: str,
    timeout: float,
) -> tuple[dict[str, Any] | None, int | None, str]:
    """Call a single Gemini model endpoint and validate the committee JSON output."""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": dict(gen_config),
    }
    url = f"{API_BASE_DEFAULT}/{model}:generateContent?key={api_key}"
    resp = requests.post(url, json=payload, timeout=timeout)
    status = resp.status_code
    if status != 200:
        if status == 400:
            err_body = str(getattr(resp, "text", "") or "").strip()
            if err_body:
                return None, status, f"HTTP {status}: {err_body[:140]}"
        return None, status, f"HTTP {status}"

    try:
        data = resp.json()
    except Exception as ex:
        return None, status, f"invalid response JSON: {ex}"

    raw_txt = _extract_response_text(data)
    parsed = parse_committee_json(raw_txt)
    if parsed is None:
        return None, status, "invalid committee JSON schema"

    return parsed, status, ""


def run_thinking_committee(
    prompt: str,
    timeout: float = 35.0,
    keys: list[str] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Run Gemini Free Thinking cascade across rotated keys.

    Cascade:
      1. gemini-4-helium (thinkingBudget=4096, HTTP 400 fallback without thinkingConfig)
      2. gemini-3.8-flash (thinkingBudget=4096, HTTP 400 fallback without thinkingConfig)
      3. gemini-2.5-flash (thinkingBudget=4096, HTTP 400 fallback without thinkingConfig)

    Returns (parsed_verdict, model_name) on success, or (None, "") on total failure.
    Never leaks raw API keys in logs.
    """
    key_pool = list(keys) if keys is not None else get_free_gemini_keys()
    if not key_pool:
        print(f"⚠️ [ThinkingRouter] {_now_th_str()} ไม่พบ Free Gemini API key ใน environment", flush=True)
        return None, ""

    indexed_keys = [(idx + 1, k) for idx, k in enumerate(key_pool)]
    random.shuffle(indexed_keys)
    dead_keys: set[str] = set()

    for model, gen_config in MODEL_CASCADE:
        active_keys = [(idx, k) for idx, k in indexed_keys if k not in dead_keys]
        if not active_keys:
            break

        for key_idx, api_key in active_keys:
            t0 = time.monotonic()
            try:
                verdict, status, err = _call_gemini_model(
                    api_key=api_key,
                    model=model,
                    gen_config=gen_config,
                    prompt=prompt,
                    timeout=timeout,
                )
            except Exception as ex:
                safe_err = _sanitize_error(ex, key_pool)
                print(
                    f"⚠️ [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx} {mask_key(api_key)}) "
                    f"error: {safe_err}",
                    flush=True,
                )
                continue

            # If endpoint rejects thinkingConfig with HTTP 400, retry once without thinkingConfig on the same model/key
            if status == 400 and "thinkingConfig" in gen_config and "thinking" in err.lower():
                no_think_cfg = {k: v for k, v in gen_config.items() if k != "thinkingConfig"}
                print(
                    f"ℹ️ [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx}/{len(key_pool)}) "
                    f"HTTP 400 thinkingConfig — retrying once without thinkingConfig",
                    flush=True,
                )
                try:
                    verdict, status, err = _call_gemini_model(
                        api_key=api_key,
                        model=model,
                        gen_config=no_think_cfg,
                        prompt=prompt,
                        timeout=timeout,
                    )
                except Exception as ex:
                    safe_err = _sanitize_error(ex, key_pool)
                    print(
                        f"⚠️ [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx} {mask_key(api_key)}) "
                        f"retry error: {safe_err}",
                        flush=True,
                    )
                    continue

            dt = time.monotonic() - t0
            if verdict is not None:
                print(
                    f"🧠 [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx}/{len(key_pool)}) "
                    f"OK in {dt:.1f}s | decision={verdict['decision']} conviction={verdict['conviction']}",
                    flush=True,
                )
                return verdict, model

            if status == 401:
                dead_keys.add(api_key)
                print(
                    f"⚠️ [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx}/{len(key_pool)}) "
                    f"HTTP 401 — skipping key for rest of run",
                    flush=True,
                )
                continue

            safe_err = _sanitize_error(err, key_pool)
            print(
                f"⚠️ [ThinkingRouter] {_now_th_str()} {model} (K#{key_idx}/{len(key_pool)}) "
                f"failed ({safe_err}) in {dt:.1f}s",
                flush=True,
            )

            if status == 403:
                dead_keys.add(api_key)
                continue

    print(f"❌ [ThinkingRouter] {_now_th_str()} ทุกโมเดล/คีย์ล้มเหลว -> Fail-Safe REJECT", flush=True)
    return None, ""
