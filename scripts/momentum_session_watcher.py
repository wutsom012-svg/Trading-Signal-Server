#!/usr/bin/env python3
"""
24/7 Prime-Time Session Reminders & Momentum Wake-Up Alert (GitHub Actions)
- Fires once per day on Mon-Fri at 14:00 (London), 19:30 (Prime-Time), 21:15 (US/BTC Open) TH time
- Fires Momentum Wake-Up when closed 15m bar shows clean real force (Body>=1.5 ATR, Vol>=2.2x, Close>=70%, aligned with 4H)
- Never tells user to chase candle tips; always shows EMA20 waiting zone & enforces 45m cooldown
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TH_TZ = timezone(timedelta(hours=7))
OKX_REST = "https://www.okx.com"
BASE_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = BASE_DIR / "cache" / "momentum_session_state.json"

HOLIDAY_DATES = {(12, 24), (12, 25), (12, 31), (1, 1)}


def load_state(path: Path = STATE_FILE) -> dict:
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"session_sent": {}, "last_surge": {}}


def save_state(state: dict, path: Path = STATE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep only last 14 days of session keys
    sess = state.get("session_sent", {})
    if len(sess) > 40:
        keep_keys = sorted(sess.keys())[-30:]
        state["session_sent"] = {k: sess[k] for k in keep_keys}
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def send_telegram(text: str) -> bool:
    """Send alert to RADAR_ALERT_CHAT_ID first; fallback to BOOM_CHAT_ID (Macro) then TELEGRAM_CHAT_ID."""
    token = (
        os.environ.get("RADAR_ALERT_BOT_TOKEN", "").strip()
        or os.environ.get("BOOM_BOT_TOKEN", "").strip()
        or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    )
    chat_id = (
        os.environ.get("RADAR_ALERT_CHAT_ID", "").strip()
        or os.environ.get("BOOM_CHAT_ID", "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    )
    if not token or not chat_id:
        print("ℹ️ [SILENT MODE] ไม่พบ TG Token/Chat ID (RADAR_ALERT / BOOM / TELEGRAM):", text, sep="\n")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[:4000]},
            timeout=10,
        )
        if r.status_code != 200:
            print(f"⚠️ Telegram API error ({r.status_code}): {r.text[:300]}")
            return False
        return True
    except Exception as e:
        print(f"⚠️ ส่ง Telegram ไม่สำเร็จ: {e}")
        return False


def is_london_ny_weekday(dt_th: datetime) -> bool:
    dow, hr = dt_th.weekday(), dt_th.hour
    if dow == 5 and hr >= 2:
        return False
    if dow == 6:
        return False
    if dow == 0 and hr < 14:
        return False
    return (hr >= 14) or (hr < 2)


def fetch_okx_candles(inst_id: str, bar: str, limit: int = 80) -> pd.DataFrame:
    r = requests.get(
        f"{OKX_REST}/api/v5/market/candles",
        params={"instId": inst_id, "bar": bar, "limit": str(limit)},
        timeout=10,
    )
    r.raise_for_status()
    rows = r.json().get("data") or []
    if not rows:
        return pd.DataFrame()
    rows = list(reversed(rows))
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "volCcy", "volCcyQuote", "confirm"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ts_ms"] = pd.to_numeric(df["ts"], errors="coerce").astype("int64")
    return df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()
    return d


def detect_momentum_surge(df: pd.DataFrame, htf4h: str, body_atr_min: float = 1.5, vol_min: float = 2.2) -> dict | None:
    """Detect real directional momentum on closed bar iloc[-2], filtering out long-wick whipsaws."""
    if df is None or len(df) < 30:
        return None
    d = add_indicators(df)
    c = d.iloc[-2]
    avg_vol = max(float(d.iloc[-22:-2]["volume"].mean()), 1e-9)
    vol_x = float(c["volume"]) / avg_vol
    atr = max(float(c["atr14"]), 1e-9)
    o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
    rng = max(h - l, 1e-9)
    body = abs(cl - o)
    body_atr = body / atr
    body_pct = ((cl - o) / max(o, 1e-9)) * 100.0
    close_pos = (cl - l) / rng

    if body_atr < body_atr_min or vol_x < vol_min:
        return None

    if cl > o and close_pos >= 0.70 and htf4h == "UP":
        return {
            "side": "UP", "bar_ts": int(c["ts_ms"]), "close": round(cl, 2),
            "ema20": round(float(c["ema20"]), 2), "vol_x": round(vol_x, 2),
            "body_atr": round(body_atr, 2), "body_pct": round(body_pct, 2),
        }
    if cl < o and close_pos <= 0.30 and htf4h == "DOWN":
        return {
            "side": "DOWN", "bar_ts": int(c["ts_ms"]), "close": round(cl, 2),
            "ema20": round(float(c["ema20"]), 2), "vol_x": round(vol_x, 2),
            "body_atr": round(body_atr, 2), "body_pct": round(body_pct, 2),
        }
    return None


def check_session_slot(now_th: datetime, state: dict) -> tuple[str, str, str] | None:
    """Return (dedup_key, title, hint) if inside a Mon-Fri Prime-Time window and not yet sent today."""
    if now_th.weekday() >= 5:  # Skip Sat/Sun
        return None
    hm = now_th.hour * 60 + now_th.minute
    day_key = now_th.strftime("%Y-%m-%d")
    sent = state.setdefault("session_sent", {})

    slots = [
        ("london_open", 13 * 60 + 55, 14 * 60 + 30,
         "🔔 [LONDON OPEN 14:00 น.] เปิดสวิตช์ PAXG 5m Maker แล้ว!",
         "ระวังจังหวะกวาดไส้ช่วง 14:00–14:30 น. ก่อนเลือกทางจริง (ตั้ง Limit Post-Only เท่านั้น)"),
        ("prime_overlap", 19 * 60 + 25, 20 * 60 + 0,
         "🔥 [PRIME-TIME 19:30 น.] London ชน NY — ช่วงทองแรงหนุนชัดสุด!",
         "เปิด Colab Live Radar V2.2 เฝ้าจอได้เลย (ระวังข่าวแดงสหรัฐฯ 19:30 / 20:30 น.)"),
        ("us_btc_open", 21 * 60 + 10, 21 * 60 + 45,
         "⚡ [US OPEN 21:30 น.] ตลาดหุ้นสหรัฐฯ + ETF กำลังเปิด — ช่วง BTC ชัดสุด!",
         "จับตา BTC 1H Pullback + PAXG 5m Maker ช่วงเงินสถาบันไหลเข้า (21:30–01:30 น.)"),
    ]
    for slot_id, start_m, end_m, title, hint in slots:
        dkey = f"{day_key}:{slot_id}"
        if start_m <= hm <= end_m and dkey not in sent:
            return dkey, title, hint
    return None


def main():
    now_th = datetime.now(TH_TZ)
    state = load_state()
    changed = False

    market_ctx = {}
    for sym, inst in (("PAXGUSDT", "PAXG-USDT"), ("BTCUSDT", "BTC-USDT-SWAP")):
        try:
            df_15m = fetch_okx_candles(inst, "15m", 80)
            df_4h = fetch_okx_candles(inst, "4H", 80)
            if len(df_15m) >= 35 and len(df_4h) >= 35:
                d4 = add_indicators(df_4h)
                d15 = add_indicators(df_15m)
                htf4h = "UP" if float(d4.iloc[-2]["ema20"]) > float(d4.iloc[-2]["ema50"]) else "DOWN"
                market_ctx[sym] = {
                    "df_15m": df_15m,
                    "htf4h": htf4h,
                    "price": round(float(d15.iloc[-1]["close"]), 2),
                    "ema20": round(float(d15.iloc[-1]["ema20"]), 2),
                }
        except Exception as e:
            print(f"⚠️ ดึงข้อมูล {sym} ไม่สำเร็จ: {e}")

    # 1) Prime-Time Session Reminder (Once per slot per day)
    slot = check_session_slot(now_th, state)
    if slot:
        dkey, title, hint = slot
        lines = [title, f"• {hint}"]
        for sym in ("PAXGUSDT", "BTCUSDT"):
            if sym in market_ctx:
                mc = market_ctx[sym]
                lines.append(f"• {sym}: สด {mc['price']} | 4H {mc['htf4h']} | โซน EMA20(15m): {mc['ema20']}")
        if (now_th.month, now_th.day) in HOLIDAY_DATES:
            lines.append("⚠️ หมายเหตุวันหยุดเทศกาล: ตลาดสหรัฐฯ/ทองสภาพคล่องบาง ระวังสวิงหลอก")
        if send_telegram("\n".join(lines)):
            state["session_sent"][dkey] = now_th.strftime("%Y-%m-%d %H:%M TH")
            changed = True
            print(f"📣 ส่งแจ้งเตือนเวลาเข้าเล่นเรียบร้อย: {dkey}")
        else:
            print(f"⚠️ ข้ามการบันทึก state เนื่องจากส่งแจ้งเตือนเวลาเข้าเล่นไม่สำเร็จ: {dkey}")

    # 2) 24/7 Momentum Surge Wake-Up (15m closed bar, aligned with 4H, 45m cooldown)
    now_ts = time.time()
    last_surge = state.setdefault("last_surge", {})
    for sym, mc in market_ctx.items():
        if sym == "PAXGUSDT" and not is_london_ny_weekday(now_th):
            continue
        surge = detect_momentum_surge(mc["df_15m"], mc["htf4h"])
        if not surge:
            continue
        prev = last_surge.get(sym, {})
        if int(prev.get("bar_ts", 0)) == surge["bar_ts"]:
            continue
        if (now_ts - float(prev.get("sent_ts", 0))) < 2700:  # 45m cooldown
            continue

        dir_th = "🟢 แรงซื้อพุ่ง" if surge["side"] == "UP" else "🔴 แรงขายทุบ"
        wait_th = "รอดักย่อแตะ" if surge["side"] == "UP" else "รอดักเด้งแตะ"
        msg = (
            f"🚀 [MOMENTUM WAKE-UP 24/7] {sym} 15m | {dir_th} ({surge['body_pct']:+.2f}%)\n"
            f"• แท่งปิดแรงจริง: เนื้อแท่ง {surge['body_atr']}x ATR | วอลุ่ม {surge['vol_x']}x | เทรนด์ 4H {mc['htf4h']}\n"
            f"• 🎯 แผนต่อ: ห้ามไล่ปลายแท่ง! เปิด Colab Live Radar {wait_th} EMA20 (~{surge['ema20']})"
        )
        if send_telegram(msg):
            last_surge[sym] = {"bar_ts": surge["bar_ts"], "sent_ts": now_ts, "side": surge["side"], "time_th": now_th.strftime("%Y-%m-%d %H:%M TH")}
            changed = True
            print(f"🚀 ส่ง Momentum Wake-Up: {sym} {surge['side']} (Vol {surge['vol_x']}x)")
        else:
            print(f"⚠️ ข้ามการบันทึก state เนื่องจากส่ง Momentum Wake-Up ไม่สำเร็จ: {sym} {surge['side']}")

    if changed:
        save_state(state)
    else:
        print(f"ℹ️ [{now_th.strftime('%H:%M TH')}] ยังไม่ถึงรอบแจ้งเตือนเวลาและยังไม่พบแท่ง Momentum Surge")


if __name__ == "__main__":
    main()
