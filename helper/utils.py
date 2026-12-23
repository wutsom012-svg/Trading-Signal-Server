import os
import re
import html
import requests
from typing import Dict, Any
from textwrap import dedent
from config import TELEGRAM_BOT_TOKEN as BOT_TOKEN, TELEGRAM_CHAT_ID as CHAT_ID


def send_telegram_message(msg: str, image_path: str = "cache/chart.png") -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or BOT_TOKEN
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip() or CHAT_ID
    url = f"https://api.telegram.org/bot{token}/sendPhoto"

    safe_caption = msg[:1000]
    with open(image_path, "rb") as img:
        payload = {"chat_id": chat_id, "caption": safe_caption, "parse_mode": "HTML"}
        response = requests.post(url, data=payload, files={"photo": img}, timeout=15)

    # Fallback to plain text if Telegram rejects malformed/truncated HTML tags
    if response.status_code == 400:
        plain = re.sub(r"<[^>]+>", "", msg)[:1000]
        with open(image_path, "rb") as img:
            response = requests.post(url, data={"chat_id": chat_id, "caption": plain}, files={"photo": img}, timeout=15)

    if response.status_code != 200:
        raise RuntimeError(f"[Telegram] HTTP {response.status_code}: {response.text}")
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"[Telegram] Rejected: {result}")
    print("📸 Chart sent to Telegram.")


def format_minimal_pro(result: dict) -> str:
    raw_sc = str(result.get("scenario", "")).strip().lower()
    badge = "🟢 BUY" if raw_sc == "up" else ("🔴 SELL" if raw_sc == "down" else f"⚪ {html.escape(raw_sc.upper())}")

    conf_pct = int(round(float(result.get("confidence", 0) or 0) * 100))
    sym = html.escape(str(result.get("Symbol", "")))
    entry = html.escape(str(result.get("entry_price", "-")))
    target = html.escape(str(result.get("target_price", "-")))
    stop = html.escape(str(result.get("stop_loss", "-")))
    time_h = html.escape(str(result.get("expected_time", "-")))
    gain_ratio = round(float(result.get("gain_ratio", 0) or 0), 2)
    loss_ratio = round(float(result.get("loss_ratio", 0) or 0), 2)
    rr = round(float(result.get("rr", 0) or 0), 2)

    raw_analysis = str(result.get("analysis", "")).replace("**", "").replace("*", "").strip()
    if len(raw_analysis) > 400:
        raw_analysis = raw_analysis[:397] + "..."
    analysis = html.escape(raw_analysis)

    return dedent(f"""
    {badge} | <b>{sym}</b> — มั่นใจ <b>{conf_pct}%</b>
    • เข้า: <b>{entry}</b> | ระยะ: {time_h} แท่ง
    • ออก (TP): <b>{target}</b> (+{gain_ratio}% | RR 1:{rr})
    • ยอม (SL): <b>{stop}</b> (-{loss_ratio}%)

    {analysis}
    """).strip()[:780]


def calculate_ratios(res: Dict[str, Any]) -> Dict[str, float]:
    if res["scenario"].lower().strip() == "up":
        gain = res["target_price"] - res["entry_price"]
        risk = res["entry_price"] - res["stop_loss"]
    else:
        gain = res["entry_price"] - res["target_price"]
        risk = res["stop_loss"] - res["entry_price"]

    if gain <= 0:
        raise ValueError("[ISSUE] in target price")
    rr = 0.0 if risk <= 0 else gain / risk
    return {
        "gain_ratio": (gain / res["entry_price"]) * 100,
        "loss_ratio": (risk / res["entry_price"]) * 100,
        "rr": rr,
    }
