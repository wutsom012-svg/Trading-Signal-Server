#!/usr/bin/env python3
"""
Colab Live Session Radar V2.0 (Read-Only + AI Flash Veto)
Backtest Phase 2 Winners on OKX:
  1. PAXG-USDT 5m Pullback (Mon-Fri London/NY 14:00-02:00 TH | 4H+15m Trend | TP 1.8R | BE 1.0R | MAKER Limit Only)
  2. BTC-USDT-SWAP 1H Pullback (24/7 | 4H Trend | TP 2.5R | BE 1.0R | Taker/Maker OK)
- Pre-Alert before candle close + Zero-Delay Closed-Bar Trigger
- Whipsaw / Stop-Hunt Guard
- Optional Gemini Flash Veto (called ONLY on confirmed Python triggers, 1-3x/session)
"""

import argparse
from io import StringIO
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:
    import websocket
except ImportError:
    websocket = None

TH_TZ = timezone(timedelta(hours=7))
OKX_REST = "https://www.okx.com"
OKX_WS_PUBLIC = "wss://ws.okx.com:8443/ws/v5/public"
REPO_OWNER = "wutsom012-svg"
REPO_NAME = "Trading-Signal-Server"

ASSETS = {
    "PAXGUSDT": {"okx_inst": "PAXG-USDT", "mode": "PAXG_5M_MAKER (TP 1.8R | BE 1R)"},
    "BTCUSDT": {"okx_inst": "BTC-USDT-SWAP", "mode": "BTC_1H_PULLBACK (TP 2.5R | BE 1R)"},
}

LIVE_TICKS = {}
WS_STATUS = {"connected": False, "last_msg": 0.0, "errors": 0}
STOP_EVENT = threading.Event()


def clear_screen():
    try:
        from IPython.display import clear_output
        clear_output(wait=True)
    except Exception:
        print(chr(27) + "[2J" + chr(27) + "[H", end="", flush=True)


def _round_px(val: float) -> float:
    a = abs(float(val))
    if a >= 1000:
        return round(float(val), 2)
    if a >= 10:
        return round(float(val), 3)
    return round(float(val), 4)


def _round_outward(price: float, away_up: bool, decimals: int = 2) -> float:
    scale = 10 ** decimals
    return (math.ceil(price * scale) / scale) if away_up else (math.floor(price * scale) / scale)


def _resolve_env(names: tuple[str, ...]) -> str:
    for k in names:
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    try:
        from google.colab import userdata
        for k in names:
            try:
                v = (userdata.get(k) or "").strip()
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    return ""


def is_london_ny_weekday(dt_th: datetime) -> bool:
    """Mon-Fri London/NY session (14:00 - 01:59 TH), excluding weekend."""
    dow, hr = dt_th.weekday(), dt_th.hour
    if dow == 5 and hr >= 2:
        return False
    if dow == 6:
        return False
    if dow == 0 and hr < 14:
        return False
    return (hr >= 14) or (hr < 2)


def send_tg_alert(text: str, enabled: bool, token: str, chat_id: str) -> bool:
    if not enabled or not token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[:4000]},
            timeout=10,
        )
        return r.status_code == 200
    except Exception:
        return False


def format_sizing(entry: float, sl: float, portfolio: float, risk_pct: float, lev_cap: float) -> str:
    sl_ratio = max(abs(entry - sl) / max(entry, 1e-9), 1e-5)
    risk_usd = portfolio * (risk_pct / 100.0)
    notional = min(risk_usd / sl_ratio, portfolio * lev_cap)
    margin = notional / max(lev_cap, 1.0)
    actual_risk = notional * sl_ratio
    return f"Size ${notional:.1f} | Margin ${margin:.1f} | เสี่ยงจริง ~${actual_risk:.2f}"


# ==========================================
# AI FLASH VETO (Called ONLY on Confirmed Python Trigger)
# ==========================================
def ask_ai_flash_veto(sym: str, sig: dict, ev: dict, news_list: list[str], api_key: str) -> dict:
    if not api_key:
        return {"decision": "SKIP", "reason": "ไม่ได้ตั้ง GEMINI_API_KEY (ใช้กฎ Python ล้วน)"}

    prompt = (
        "คุณคือ Quant Risk Officer ตรวจสอบสัญญาณเทรดที่ผ่านกฎ Python Backtest แล้ว\n"
        f"สินทรัพย์: {sym} | โหมด: {sig['order_type']} | ทิศ: {sig['side']} | Entry: {sig['entry']} | SL: {sig['sl']} | TP: {sig['tp']} ({sig['rr']}R)\n"
        f"โครงสร้าง: {ev['htf']} | EMA20={ev['ema20']} EMA50={ev['ema50']} | ADX={ev['adx']} | RSI={ev['rsi']} | กราฟ={ev['whipsaw']}\n"
        f"เหตุผล Python: {sig['reason']}\n"
        f"ข่าวล่าสุด: {' ; '.join(news_list[:4]) if news_list else 'ไม่มีข่าวแรง'}\n"
        "ให้ตัดสินใจแค่ APPROVE (ผ่าน) หรือ VETO (ห้ามเข้าเพราะขัดข่าวแรง/โครงสร้างอันตราย) "
        'ตอบเป็น JSON เท่านั้น: {"decision":"APPROVE","reason":"เหตุผลภาษาไทยสั้นๆ 1 ประโยค"}'
    )

    for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            r = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1, "maxOutputTokens": 120}},
                timeout=8,
            )
            if r.status_code != 200:
                continue
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            m = re.search(r"\{[\s\S]*\}", txt)
            if m:
                obj = json.loads(m.group(0))
                dec = str(obj.get("decision", "APPROVE")).upper().strip()
                if dec not in ("APPROVE", "VETO"):
                    dec = "APPROVE"
                return {"decision": dec, "reason": str(obj.get("reason", ""))[:120], "model": model}
        except Exception:
            continue
    return {"decision": "SKIP", "reason": "AI Flash ไม่ตอบกลับใน 8 วิ (ยึดกฎ Python เป็นหลัก)"}


def fetch_readonly_context(gh_token: str, default_balance: float) -> dict:
    ctx = {
        "pending_count": 0,
        "pending_refs": [],
        "daily_pnl_usd": 0.0,
        "balance": default_balance,
        "red_news": [],
        "source": "local_default",
    }
    headers = {"Accept": "application/vnd.github.raw+json", "User-Agent": "Colab-Live-Radar-V2"}
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    def _get_text(rel_path: str) -> tuple[str, str]:
        try:
            url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/contents/{rel_path}?ref=main"
            r = requests.get(url, headers=headers, timeout=8)
            if r.status_code == 200 and r.text.strip():
                return r.text, "GitHub"
        except Exception:
            pass
        for cand in (
            Path("/content/drive/MyDrive/Trading-Signal-Server/_LIVE_SYNC") / rel_path.replace("/", "__"),
            Path("/content/drive/MyDrive/Trading-Signal-Server") / rel_path,
            Path(rel_path),
        ):
            if cand.exists():
                return cand.read_text(encoding="utf-8", errors="ignore"), "Local/Drive"
        return "", ""

    csv_txt, src = _get_text("charts/chart_index.csv")
    if csv_txt:
        ctx["source"] = src
        try:
            df = pd.read_csv(StringIO(csv_txt))
            if not df.empty and "status" in df.columns:
                st = df["status"].astype(str).str.upper().str.strip()
                pend = df[st == "PENDING"]
                ctx["pending_count"] = int(len(pend))
                ctx["pending_refs"] = [f"{r.symbol}({r.mode})" for _, r in pend.iterrows()]
                today_str = datetime.now(TH_TZ).strftime("%Y-%m-%d")
                done = df[st.isin(["WIN", "LOSS", "BE", "TIMEOUT"])]
                if not done.empty and "closed_at" in done.columns and "pnl_usd" in done.columns:
                    td = done[done["closed_at"].astype(str).str.startswith(today_str)]
                    ctx["daily_pnl_usd"] = round(float(pd.to_numeric(td["pnl_usd"], errors="coerce").fillna(0.0).sum()), 2)
                if not done.empty and "balance_after" in done.columns:
                    bal_s = pd.to_numeric(done["balance_after"], errors="coerce").dropna()
                    if not bal_s.empty:
                        ctx["balance"] = round(float(bal_s.iloc[-1]), 2)
        except Exception:
            pass

    ni_txt, _ = _get_text("cache/news_intel.json")
    if ni_txt:
        try:
            ni = json.loads(ni_txt)
            items = ni.get("items", []) if isinstance(ni, dict) else []
            ctx["red_news"] = [f"[{str(it.get('time_th', ''))[-8:]}] {str(it.get('title', ''))[:75]}" for it in items[-4:]]
        except Exception:
            pass
    return ctx


def fetch_okx_candles(inst_id: str, bar: str, limit: int = 120) -> pd.DataFrame:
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
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi14"] = (100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))).fillna(50.0)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()
    up_m, dn_m = d["high"].diff(), -d["low"].diff()
    p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    p_di = 100.0 * pd.Series(p_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr14"].replace(0, np.nan)
    m_di = 100.0 * pd.Series(m_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr14"].replace(0, np.nan)
    dx = (100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)).fillna(0.0)
    d["adx14"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)
    return d


def detect_whipsaw(row: pd.Series, atr: float) -> tuple[bool, str]:
    rng = float(row["high"]) - float(row["low"])
    body = abs(float(row["close"]) - float(row["open"]))
    if rng <= 0 or atr <= 0:
        return False, "ปกติ"
    rng_x = rng / atr
    wick_pct = ((rng - body) / rng) * 100.0
    if rng_x >= 2.5 and wick_pct >= 65.0:
        return True, f"🚨 WHIPSAW ({rng_x:.1f}x ATR | ไส้ {wick_pct:.0f}%)"
    if rng_x >= 2.2:
        return False, f"⚠️ สวิงแรง ({rng_x:.1f}x ATR | ไส้ {wick_pct:.0f}%)"
    return False, f"ปกติ ({rng_x:.1f}x ATR)"


# ==========================================
# EVALUATOR 1: PAXG-USDT 5m Pullback (Maker Limit Only | Mon-Fri Lon/NY)
# ==========================================
def evaluate_paxg_5m_maker(df_5m: pd.DataFrame, df_15m: pd.DataFrame, df_4h: pd.DataFrame, sec_to_5m: int, live_px: float | None, now_th: datetime):
    d5 = add_indicators(df_5m)
    d15 = add_indicators(df_15m)
    d4 = add_indicators(df_4h)

    htf4h = "UP" if float(d4.iloc[-2]["ema20"]) > float(d4.iloc[-2]["ema50"]) else "DOWN"
    htf15m = "UP" if float(d15.iloc[-2]["ema20"]) > float(d15.iloc[-2]["ema50"]) else "DOWN"
    in_session = is_london_ny_weekday(now_th)

    closed = d5.iloc[-2]
    live = d5.iloc[-1].copy()
    if live_px:
        live["close"] = live_px
        live["high"] = max(float(live["high"]), live_px)
        live["low"] = min(float(live["low"]), live_px)

    whip_flag, whip_txt = detect_whipsaw(live, float(closed["atr14"]))
    cur_px = _round_px(float(live["close"]))

    c_o, c_h, c_l, c_c = float(closed["open"]), float(closed["high"]), float(closed["low"]), float(closed["close"])
    c_e20, c_e50 = float(closed["ema20"]), float(closed["ema50"])
    c_adx, c_atr = float(closed["adx14"]), float(closed["atr14"])
    sl_d = max(c_c * 0.0022, c_atr * 2.0)

    confirmed = None
    if in_session and c_adx >= 15.0 and htf4h == htf15m:
        entry = _round_px(c_c)  # ตั้ง Limit (Post-Only) ที่ราคาปิดแท่ง 5m
        if htf4h == "UP" and c_e20 > c_e50 and c_c < c_o and c_l <= c_e20 and c_c > c_e50:
            sl = _round_outward(entry - sl_d, away_up=False, decimals=2)
            tp = _round_outward(entry + sl_d * 1.8, away_up=True, decimals=2)
            confirmed = {
                "side": "UP", "tf": "5m", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 1.8,
                "order_type": "LIMIT (MAKER 0.04% Post-Only — ห้ามกด Market)",
                "reason": f"PAXG 5m Pullback | 4H+15m UP + ย่อแตะ EMA20 ไม่หลุด EMA50 (ADX {c_adx:.1f} | BE 1.0R)",
            }
        elif htf4h == "DOWN" and c_e20 < c_e50 and c_c > c_o and c_h >= c_e20 and c_c < c_e50:
            sl = _round_outward(entry + sl_d, away_up=True, decimals=2)
            tp = _round_outward(entry - sl_d * 1.8, away_up=False, decimals=2)
            confirmed = {
                "side": "DOWN", "tf": "5m", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 1.8,
                "order_type": "LIMIT (MAKER 0.04% Post-Only — ห้ามกด Market)",
                "reason": f"PAXG 5m Pullback | 4H+15m DOWN + เด้งแตะ EMA20 ไม่ทะลุ EMA50 (ADX {c_adx:.1f} | BE 1.0R)",
            }

    pre_alert = None
    if in_session and sec_to_5m <= 45 and float(live["adx14"]) >= 15.0 and htf4h == htf15m and not whip_flag:
        l_o, l_h, l_l, l_c = float(live["open"]), float(live["high"]), float(live["low"]), float(live["close"])
        l_e20, l_e50 = float(live["ema20"]), float(live["ema50"])
        if htf4h == "UP" and l_e20 > l_e50 and l_c < l_o and l_l <= l_e20 and l_c > l_e50:
            pre_alert = {"side": "UP", "tf": "5m", "bar_ts": int(live["ts_ms"]), "note": f"เตรียมตั้ง Limit Buy ~{cur_px} (ปิดแท่ง 5m ใน {sec_to_5m} วิ)"}
        elif htf4h == "DOWN" and l_e20 < l_e50 and l_c > l_o and l_h >= l_e20 and l_c < l_e50:
            pre_alert = {"side": "DOWN", "tf": "5m", "bar_ts": int(live["ts_ms"]), "note": f"เตรียมตั้ง Limit Sell ~{cur_px} (ปิดแท่ง 5m ใน {sec_to_5m} วิ)"}

    sess_lbl = "🟢 Lon/NY Active" if in_session else "⏸️ นอกเวลา Lon/NY (14:00-02:00)"
    return {
        "price": cur_px,
        "ema20": _round_px(float(live["ema20"])),
        "ema50": _round_px(float(live["ema50"])),
        "htf": f"4H {htf4h} | 15m {htf15m}",
        "adx": round(c_adx, 1),
        "rsi": round(float(live["rsi14"]), 1),
        "meta": f"{sess_lbl} | SL {sl_d/max(cur_px,1e-9)*100:.2f}% | Maker Only",
        "whipsaw": whip_txt,
        "whip_flag": whip_flag,
        "pre_alert": pre_alert,
        "confirmed": confirmed,
    }


# ==========================================
# EVALUATOR 2: BTC-USDT-SWAP 1H Pullback (4H Trend | TP 2.5R | BE 1.0R)
# ==========================================
def evaluate_btc_1h_pullback(df_1h: pd.DataFrame, df_4h: pd.DataFrame, sec_to_1h: int, live_px: float | None):
    d1 = add_indicators(df_1h)
    d4 = add_indicators(df_4h)
    htf4h = "UP" if float(d4.iloc[-2]["ema20"]) > float(d4.iloc[-2]["ema50"]) else "DOWN"

    closed = d1.iloc[-2]
    live = d1.iloc[-1].copy()
    if live_px:
        live["close"] = live_px
        live["high"] = max(float(live["high"]), live_px)
        live["low"] = min(float(live["low"]), live_px)

    whip_flag, whip_txt = detect_whipsaw(live, float(closed["atr14"]))
    cur_px = _round_px(float(live["close"]))

    c_o, c_h, c_l, c_c = float(closed["open"]), float(closed["high"]), float(closed["low"]), float(closed["close"])
    c_e20, c_e50 = float(closed["ema20"]), float(closed["ema50"])
    c_adx, c_atr = float(closed["adx14"]), float(closed["atr14"])
    sl_d = max(c_c * 0.0090, c_atr * 2.0)

    confirmed = None
    if c_adx >= 15.0:
        entry = cur_px
        if htf4h == "UP" and c_e20 > c_e50 and c_c < c_o and c_l <= c_e20 and c_c > c_e50:
            sl = _round_px(entry - sl_d)
            tp = _round_px(entry + sl_d * 2.5)
            confirmed = {
                "side": "UP", "tf": "1H", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 2.5,
                "order_type": "MARKET / LIMIT OK (Fee_R 0.06R)",
                "reason": f"BTC 1H Pullback | 4H UP + ย่อแตะ EMA20 ไม่หลุด EMA50 (ADX {c_adx:.1f} | BE 1.0R)",
            }
        elif htf4h == "DOWN" and c_e20 < c_e50 and c_c > c_o and c_h >= c_e20 and c_c < c_e50:
            sl = _round_px(entry + sl_d)
            tp = _round_px(entry - sl_d * 2.5)
            confirmed = {
                "side": "DOWN", "tf": "1H", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 2.5,
                "order_type": "MARKET / LIMIT OK (Fee_R 0.06R)",
                "reason": f"BTC 1H Pullback | 4H DOWN + เด้งแตะ EMA20 ไม่ทะลุ EMA50 (ADX {c_adx:.1f} | BE 1.0R)",
            }

    pre_alert = None
    if sec_to_1h <= 120 and float(live["adx14"]) >= 15.0 and not whip_flag:
        l_o, l_h, l_l, l_c = float(live["open"]), float(live["high"]), float(live["low"]), float(live["close"])
        l_e20, l_e50 = float(live["ema20"]), float(live["ema50"])
        if htf4h == "UP" and l_e20 > l_e50 and l_c < l_o and l_l <= l_e20 and l_c > l_e50:
            pre_alert = {"side": "UP", "tf": "1H", "bar_ts": int(live["ts_ms"]), "note": f"BTC 1H ใกล้ครบสูตร Long (ปิดแท่งใน {sec_to_1h} วิ)"}
        elif htf4h == "DOWN" and l_e20 < l_e50 and l_c > l_o and l_h >= l_e20 and l_c < l_e50:
            pre_alert = {"side": "DOWN", "tf": "1H", "bar_ts": int(live["ts_ms"]), "note": f"BTC 1H ใกล้ครบสูตร Short (ปิดแท่งใน {sec_to_1h} วิ)"}

    return {
        "price": cur_px,
        "ema20": _round_px(float(live["ema20"])),
        "ema50": _round_px(float(live["ema50"])),
        "htf": f"4H {htf4h}",
        "adx": round(c_adx, 1),
        "rsi": round(float(live["rsi14"]), 1),
        "meta": f"24/7 Active | SL {sl_d/max(cur_px,1e-9)*100:.2f}% | Taker OK",
        "whipsaw": whip_txt,
        "whip_flag": whip_flag,
        "pre_alert": pre_alert,
        "confirmed": confirmed,
    }


def start_ws_thread():
    if websocket is None:
        return None

    def _run():
        while not STOP_EVENT.is_set():
            try:
                def on_open(ws):
                    WS_STATUS["connected"] = True
                    args = [{"channel": "tickers", "instId": cfg["okx_inst"]} for cfg in ASSETS.values()]
                    ws.send(json.dumps({"op": "subscribe", "args": args}))

                def on_message(ws, message):
                    if message == "pong":
                        return
                    try:
                        obj = json.loads(message)
                        for item in obj.get("data") or []:
                            inst = item.get("instId")
                            last_px = float(item.get("last", 0) or 0)
                            if inst and last_px > 0:
                                LIVE_TICKS[inst] = {"price": last_px, "ts": time.time()}
                                WS_STATUS["last_msg"] = time.time()
                    except Exception:
                        pass

                def on_close(ws, *a):
                    WS_STATUS["connected"] = False

                def on_error(ws, err):
                    WS_STATUS["connected"] = False
                    WS_STATUS["errors"] += 1

                ws_app = websocket.WebSocketApp(
                    OKX_WS_PUBLIC,
                    on_open=on_open,
                    on_message=on_message,
                    on_error=on_error,
                    on_close=on_close,
                )
                ws_app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception:
                WS_STATUS["connected"] = False
            if not STOP_EVENT.is_set():
                time.sleep(3)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def parse_args():
    p = argparse.ArgumentParser(description="Colab Live Session Radar V2.0 (PAXG 5m Maker + BTC 1H Pullback + AI Flash Veto)")
    p.add_argument("--minutes", type=int, default=120, help="Session duration in minutes")
    p.add_argument("--refresh", type=int, default=3, help="Dashboard refresh interval in seconds")
    p.add_argument("--portfolio", type=float, default=100.0, help="Reference portfolio USDT")
    p.add_argument("--risk-pct", type=float, default=2.0, help="Risk percent per trade")
    p.add_argument("--leverage", type=float, default=5.0, help="Max leverage cap")
    p.add_argument("--send-telegram", action="store_true", help="Send alerts to Telegram")
    p.add_argument("--target", choices=["MACRO", "SIGNAL"], default="MACRO", help="Telegram room target")
    p.add_argument("--no-ai-veto", action="store_true", help="Disable Gemini Flash Veto check")
    return p.parse_args()


def main():
    args = parse_args()
    gh_token = _resolve_env(("GH_TOKEN", "GITHUB_TOKEN"))
    gemini_key = "" if args.no_ai_veto else _resolve_env(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    tg_token = _resolve_env(("BOOM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"))
    tg_chat = _resolve_env(
        ("BOOM_CHAT_ID", "TELEGRAM_CHAT_ID") if args.target == "MACRO" else ("TELEGRAM_CHAT_ID", "BOOM_CHAT_ID")
    )

    STOP_EVENT.clear()
    start_ws_thread()

    start_t = time.time()
    end_t = start_t + (args.minutes * 60)
    last_ctx_sync = 0.0
    last_5m_sync = 0.0
    last_htf_sync = 0.0
    last_5m_bucket = -1
    last_1h_bucket = -1

    ctx = fetch_readonly_context(gh_token, args.portfolio)
    candles = {}
    sent_pre_keys = set()
    sent_conf_keys = set()
    ai_verdicts = {}
    event_log = []

    try:
        while time.time() < end_t:
            now_dt = datetime.now(TH_TZ)
            now_ts = time.time()
            b5 = int(now_ts // 300)
            sec_into_5m = int(now_ts % 300)
            sec_to_5m = 300 - sec_into_5m

            b1h = int(now_ts // 3600)
            sec_into_1h = int(now_ts % 3600)
            sec_to_1h = 3600 - sec_into_1h

            if (b5 != last_5m_bucket and sec_into_5m >= 2) or (now_ts - last_5m_sync >= 12) or "PAXG_5m" not in candles:
                try:
                    candles["PAXG_5m"] = fetch_okx_candles("PAXG-USDT", "5m", 120)
                    candles["BTC_1h"] = fetch_okx_candles("BTC-USDT-SWAP", "1H", 120)
                    last_5m_sync = now_ts
                    if sec_into_5m >= 2:
                        last_5m_bucket = b5
                except Exception as e:
                    event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] ⚠️ OKX REST: {str(e)[:55]}")

            if (b1h != last_1h_bucket and sec_into_1h >= 3) or (now_ts - last_htf_sync >= 180) or "PAXG_4h" not in candles:
                try:
                    candles["PAXG_15m"] = fetch_okx_candles("PAXG-USDT", "15m", 100)
                    candles["PAXG_4h"] = fetch_okx_candles("PAXG-USDT", "4H", 100)
                    candles["BTC_4h"] = fetch_okx_candles("BTC-USDT-SWAP", "4H", 100)
                    last_htf_sync = now_ts
                    if sec_into_1h >= 3:
                        last_1h_bucket = b1h
                except Exception as e:
                    event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] ⚠️ OKX HTF: {str(e)[:55]}")

            if now_ts - last_ctx_sync >= 300:
                ctx = fetch_readonly_context(gh_token, args.portfolio)
                last_ctx_sync = now_ts

            paxg_live = LIVE_TICKS.get("PAXG-USDT", {}).get("price")
            btc_live = LIVE_TICKS.get("BTC-USDT-SWAP", {}).get("price")

            evals = {}
            if all(k in candles and len(candles[k]) >= 60 for k in ("PAXG_5m", "PAXG_15m", "PAXG_4h")):
                evals["PAXGUSDT"] = evaluate_paxg_5m_maker(candles["PAXG_5m"], candles["PAXG_15m"], candles["PAXG_4h"], sec_to_5m, paxg_live, now_dt)
            if all(k in candles and len(candles[k]) >= 60 for k in ("BTC_1h", "BTC_4h")):
                evals["BTCUSDT"] = evaluate_btc_1h_pullback(candles["BTC_1h"], candles["BTC_4h"], sec_to_1h, btc_live)

            quota_blocked = (ctx["pending_count"] >= 2) or (ctx["daily_pnl_usd"] <= -(args.portfolio * 0.05))

            for sym, ev in evals.items():
                if ev["pre_alert"]:
                    pk = f"{sym}:{ev['pre_alert']['bar_ts']}:{ev['pre_alert']['side']}"
                    if pk not in sent_pre_keys:
                        sent_pre_keys.add(pk)
                        p_msg = (
                            f"⏳ [COLAB PRE-ALERT] {sym} {ev['pre_alert']['tf']} -> {ev['pre_alert']['side']}\n"
                            f"• {ev['pre_alert']['note']}\n"
                            f"• ราคาสด: {ev['price']} | โควตาพอร์ต: {ctx['pending_count']}/2 (Read-Only)"
                        )
                        event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] {p_msg.splitlines()[0]}")
                        if not quota_blocked:
                            send_tg_alert(p_msg, args.send_telegram, tg_token, tg_chat)

                if ev["confirmed"]:
                    c = ev["confirmed"]
                    ck = f"{sym}:{c['bar_ts']}:{c['side']}"
                    if ck not in sent_conf_keys:
                        sent_conf_keys.add(ck)
                        ai_v = ask_ai_flash_veto(sym, c, ev, ctx["red_news"], gemini_key)
                        ai_verdicts[ck] = ai_v
                        sl_pct = abs(c["entry"] - c["sl"]) / max(c["entry"], 1e-9) * 100.0
                        tp_pct = abs(c["tp"] - c["entry"]) / max(c["entry"], 1e-9) * 100.0
                        side_lbl = "🟢 LONG" if c["side"] == "UP" else "🔴 SHORT"
                        sizing = format_sizing(c["entry"], c["sl"], args.portfolio, args.risk_pct, args.leverage)
                        ai_badge = f"🤖 AI Flash: {ai_v['decision']} — {ai_v['reason']}"

                        c_msg = (
                            f"⚡ [COLAB LIVE V2.0] {sym} {c['tf']} | {side_lbl}\n"
                            f"• ประเภทออเดอร์: {c['order_type']}\n"
                            f"• เหตุผล: {c['reason']}\n"
                            f"• Entry: {c['entry']} | SL: {c['sl']} (-{sl_pct:.2f}%) | TP: {c['tp']} (+{tp_pct:.2f}% | {c['rr']:.1f}R)\n"
                            f"• {sizing}\n"
                            f"• {ai_badge}\n"
                            f"• พอร์ตหลัก ({ctx['source']}): {ctx['pending_count']}/2 | วันนี้: {ctx['daily_pnl_usd']:+.2f}$"
                        )
                        if quota_blocked:
                            c_msg += "\n⛔ พอร์ตหลักติดเพดาน Cap/Daily Loss — แจ้งเพื่อดูกราฟเท่านั้น"
                        event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] {sym} {c['side']} @ {c['entry']} | AI:{ai_v['decision']}")
                        if ai_v["decision"] != "VETO":
                            send_tg_alert(c_msg, args.send_telegram, tg_token, tg_chat)

            clear_screen()
            ws_badge = "🟢 OKX WebSocket LIVE" if WS_STATUS["connected"] else "🟡 REST Fallback"
            ai_badge_top = "🤖 AI Flash Veto: ON" if gemini_key else "🤖 AI Flash: OFF (Python Only)"
            rem_min = max(0, int((end_t - now_ts) // 60))
            quota_badge = "⛔ เต็มเพดาน/ติดเบรก" if quota_blocked else "✅ พร้อมยิง"

            print("=" * 90)
            print(f"⚡ COLAB LIVE RADAR V2.0 | {now_dt.strftime('%Y-%m-%d %H:%M:%S TH')} | {ws_badge} | {ai_badge_top}")
            print(f"⏱️ ปิดแท่ง 5m ใน {sec_to_5m // 60:02d}:{sec_to_5m % 60:02d} | ปิดแท่ง 1H ใน {sec_to_1h // 60:02d}:{sec_to_1h % 60:02d} | เหลือ {rem_min} นาที | TG: {'ON' if args.send_telegram else 'OFF'}")
            print(f"💼 พอร์ต ({ctx['source']} Read-Only): ${ctx['balance']:.2f} | ค้าง PENDING: {ctx['pending_count']}/2 {ctx['pending_refs']} | วันนี้: {ctx['daily_pnl_usd']:+.2f}$ | {quota_badge}")
            print("=" * 90)

            for sym, ev in evals.items():
                tag_sig = "😴 ซุ่มรอแท่งปิด"
                if ev["confirmed"]:
                    c = ev["confirmed"]
                    ck = f"{sym}:{c['bar_ts']}:{c['side']}"
                    ai_txt = f" | AI:{ai_verdicts[ck]['decision']}" if ck in ai_verdicts else ""
                    tag_sig = f"🔥 {c['side']} ({c['tf']}) | Entry {c['entry']} | SL {c['sl']} | TP {c['tp']} ({c['rr']}R){ai_txt}"
                elif ev["pre_alert"]:
                    tag_sig = f"⏳ PRE-ALERT {ev['pre_alert']['side']} — {ev['pre_alert']['note']}"
                elif ev["whip_flag"]:
                    tag_sig = "🛑 พักก่อน! เจอสวิงกวาดไส้ (Whipsaw)"

                print(f"\n📌 {sym} [{ASSETS[sym]['mode']}] | ราคาสด: {ev['price']} | {ev['htf']}")
                print(f"   EMA20: {ev['ema20']} | EMA50: {ev['ema50']} | ADX: {ev['adx']} | RSI: {ev['rsi']}")
                print(f"   เงื่อนไข: {ev['meta']} | สภาวะกราฟ: {ev['whipsaw']}")
                print(f"   สถานะไม้: {tag_sig}")

            print("\n" + "-" * 90)
            print("📰 ข่าวล่าสุดจากระบบหลัก (cache/news_intel.json):")
            for rn in (ctx["red_news"] or ["  (ยังไม่มีข่าวใหม่)"]):
                print(f"   • {rn}")
            if event_log:
                print("\n📜 บันทึกสัญญาณรอบนี้:")
                for lg in event_log[-5:]:
                    print(f"   {lg}")
            print("-" * 90)
            print("💡 กดปุ่ม Stop (■) เมื่อเลิกเทรด — โหมดนี้เป็น Read-Only ไม่รบกวนบอทหลักบน GitHub")
            time.sleep(max(1, args.refresh))
    except KeyboardInterrupt:
        print("\n🛑 หยุด Colab Live Session Radar V2.0 เรียบร้อยครับ")
    finally:
        STOP_EVENT.set()


if __name__ == "__main__":
    main()
