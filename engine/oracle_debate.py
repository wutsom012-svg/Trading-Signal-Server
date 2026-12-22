# -*- coding: utf-8 -*-
"""Layer 2: Multi-Agent Debate & Risk Critic (TradingAgents + ai-hedge-fund + Gold Pro Context)."""
import json
import re
from pathlib import Path
import requests

from engine.cause_effect_memory import recall_relevant_lessons
from engine.free_llm_router import API_BASE_DEFAULT, get_free_gemini_keys
from engine.macro_radar import get_world_snapshot

BASE_DIR = Path(__file__).resolve().parent.parent
ORACLE_META_FILE = BASE_DIR / "cache" / "last_oracle_meta.json"


def _quick_gemini(prompt: str, json_mode: bool = False, role_tag: str = "Oracle") -> str:
    import random
    keys = list(get_free_gemini_keys())
    if not keys:
        return ""
    random.shuffle(keys)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    # ใช้รุ่น 4 นำหน้า เพื่อเหตุ-ผลที่คมที่สุด แล้วค่อยไล่ลงรุ่น Flash เป็นตัวสำรอง
    model_queue = ("gemini-4-helium", "gemini-3.8-flash", "gemini-2.5-flash", "gemini-3.1-flash-lite")
    for mdl in model_queue:
        for k in keys[:3]:
            try:
                r = requests.post(
                    f"{API_BASE_DEFAULT}/{mdl}:generateContent?key={k}",
                    json=payload,
                    timeout=25,
                )
                if r.status_code == 200:
                    parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    txt = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                    if txt:
                        print(f"🧠 [{role_tag}] วิเคราะห์สำเร็จด้วย {mdl}", flush=True)
                        return txt
            except Exception:
                continue
    return ""


def _save_oracle_meta(symbol: str, world: dict, gold_pro: dict | None):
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
        cur[str(symbol).upper()] = {
            "timestamp_th": world.get("timestamp_th", ""),
            "shocks": world.get("shocks", []),
            "session": gp.get("session", ""),
            "gold_triggers": list(gp.get("pro_triggers", [])) + list(gp.get("smc_signals", [])),
            "usd_red_news": gp.get("usd_red_news", []),
        }
        ORACLE_META_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def build_oracle_context(
    symbol: str,
    interval: str,
    regime: dict | None = None,
    gold_pro: dict | None = None,
) -> str:
    """Run Macro Radar + Gold Pro Session/SMC + Past Mistake Memory + Bull/Bear Debate."""
    world = get_world_snapshot()
    memory_txt = recall_relevant_lessons(symbol, limit=6)
    _save_oracle_meta(symbol, world, gold_pro)

    bundle = (
        f"Asset: {symbol} ({interval})\n"
        f"Macro Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {json.dumps(world.get('shocks', []), ensure_ascii=False)}\n"
        f"Gold Session/SMC/Calendar: {json.dumps(gold_pro or {}, ensure_ascii=False)}\n"
        f"Headlines: {json.dumps(world.get('headlines', [])[:8], ensure_ascii=False)}\n"
        f"Tech Regime: {json.dumps(regime or {}, ensure_ascii=False)}\n"
        f"{memory_txt}"
    )

    debate_prompt = (
        "You are a 2-person Hedge Fund Research Team (Bull Analyst vs Bear Analyst) inspired by TradingAgents.\n"
        "Analyze Cause & Effect from Oil, DXY, US10Y, VIX, Gold Killzones (NY ORB / Asian Judas Sweep / FVG / BOS), Headlines, and 2025 Gold Volatility Playbook.\n"
        "Output concise bullet points in Thai:\n"
        "1) BULL_CASE (2 bullets)\n"
        "2) BEAR_CASE (2 bullets)\n"
        "3) CAUSE_AND_EFFECT_CHAIN (1 line: เหตุ -> ผล)\n"
        "4) RISK_CRITIC_WARNING (1 line: จุดเสี่ยง/ข่าวแดงที่อาจทำให้แพ้)\n\n"
        f"{bundle}"
    )
    debate_txt = _quick_gemini(debate_prompt, json_mode=False, role_tag="Oracle Debate")

    judge_prompt = (
        "You are the Chief Risk Judge. Based on the Bull/Bear debate, USD red-news alerts, and past trade mistakes below, "
        "return ONLY JSON: {\"macro_bias\": \"BULLISH|BEARISH|NEUTRAL\", \"shock_level\": \"HIGH|MEDIUM|LOW\", "
        "\"oracle_summary_th\": \"สรุปเหตุ->ผลสั้นๆ 2 บรรทัด\", \"avoid_side\": \"UP|DOWN|NONE\"}\n\n"
        f"{debate_txt or bundle}"
    )
    verdict_raw = _quick_gemini(judge_prompt, json_mode=True, role_tag="Oracle Judge")
    verdict_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", verdict_raw.strip(), flags=re.IGNORECASE)

    return (
        f"=== V14 WORLD-AWARE GOLD PRO ORACLE ({world.get('timestamp_th')}) ===\n"
        f"Cross-Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Macro Shocks: {world.get('shocks') or ['NONE']}\n"
        f"Gold Pro Session/SMC: {json.dumps(gold_pro or {}, ensure_ascii=False)}\n"
        f"Oracle Judge Verdict: {verdict_clean or 'N/A'}\n"
        f"Bull vs Bear Debate:\n{debate_txt or 'N/A'}\n"
        f"{memory_txt}"
    )
