# -*- coding: utf-8 -*-
"""Layer 2: Multi-Agent Debate & Risk Critic (Inspired by TradingAgents & ai-hedge-fund)."""
import json
import re
import requests

from engine.cause_effect_memory import recall_relevant_lessons
from engine.free_llm_router import API_BASE_DEFAULT, get_free_gemini_keys
from engine.macro_radar import get_world_snapshot


def _quick_gemini(prompt: str, json_mode: bool = False) -> str:
    keys = get_free_gemini_keys()
    if not keys:
        return ""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    for mdl in ("gemini-2.5-flash", "gemini-3.1-flash-lite"):
        for k in keys[:3]:
            try:
                r = requests.post(
                    f"{API_BASE_DEFAULT}/{mdl}:generateContent?key={k}",
                    json=payload,
                    timeout=22,
                )
                if r.status_code == 200:
                    parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    txt = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                    if txt:
                        return txt
            except Exception:
                continue
    return ""


def build_oracle_context(symbol: str, interval: str, regime: dict | None = None) -> str:
    """รัน Macro Radar + Memory + Bull/Bear Debate + Risk Critic แล้วคืนข้อความสรุปส่งให้ main.py"""
    world = get_world_snapshot()
    memory_txt = recall_relevant_lessons(symbol, limit=6)

    bundle = (
        f"Asset: {symbol} ({interval})\n"
        f"Macro Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {json.dumps(world.get('shocks', []), ensure_ascii=False)}\n"
        f"Headlines: {json.dumps(world.get('headlines', [])[:8], ensure_ascii=False)}\n"
        f"Tech Regime: {json.dumps(regime or {}, ensure_ascii=False)}\n"
        f"{memory_txt}"
    )

    debate_prompt = (
        "You are a 2-person Hedge Fund Research Team (Bull Analyst vs Bear Analyst) inspired by TradingAgents.\n"
        "Analyze the Cause & Effect from Oil, DXY, US10Y, VIX, Headlines, and 2025 Gold Volatility Playbook.\n"
        "Output concise bullet points in Thai:\n"
        "1) BULL_CASE (2 bullets)\n"
        "2) BEAR_CASE (2 bullets)\n"
        "3) CAUSE_AND_EFFECT_CHAIN (1 line: เหตุ -> ผล)\n"
        "4) RISK_CRITIC_WARNING (1 line: จุดเสี่ยงที่อาจทำให้แพ้)\n\n"
        f"{bundle}"
    )
    debate_txt = _quick_gemini(debate_prompt, json_mode=False)

    judge_prompt = (
        "You are the Chief Risk Judge. Based on the Bull/Bear debate and past trade mistakes below, "
        "return ONLY JSON: {\"macro_bias\": \"BULLISH|BEARISH|NEUTRAL\", \"shock_level\": \"HIGH|MEDIUM|LOW\", "
        "\"oracle_summary_th\": \"สรุปเหตุ->ผลสั้นๆ 2 บรรทัด\", \"avoid_side\": \"UP|DOWN|NONE\"}\n\n"
        f"{debate_txt or bundle}"
    )
    verdict_raw = _quick_gemini(judge_prompt, json_mode=True)
    verdict_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", verdict_raw.strip(), flags=re.IGNORECASE)

    return (
        f"=== V13 WORLD-AWARE ORACLE ({world.get('timestamp_th')}) ===\n"
        f"Cross-Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {world.get('shocks') or ['NONE']}\n"
        f"Oracle Judge Verdict: {verdict_clean or 'N/A'}\n"
        f"Bull vs Bear Debate:\n{debate_txt or 'N/A'}\n"
        f"{memory_txt}"
    )
