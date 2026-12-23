#!/usr/bin/env python3
"""
Colab Live Session Radar V1.0 (Read-Only)
OKX Real-Time WebSocket monitor for BTCUSDT (SQUEEZE_V3.2) & PAXGUSDT (Gold Mode A Spot).
- Pre-Alert before 15m close + Zero-Delay Closed-Bar Trigger
- Whipsaw / Stop-Hunt Guard
- Read-Only portfolio & news context from GitHub/Drive (never writes or pushes to GitHub)
"""

import argparse
from io import StringIO
import json
import math
import os
import sys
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
    "BTCUSDT": {"okx_inst": "BTC-USDT-SWAP", "funding_inst": "BTC-USDT-SWAP", "mode": "SQUEEZE_V3.2"},
    "PAXGUSDT": {"okx_inst": "PAXG-USDT", "funding_inst": "", "mode": "GOLD_MODE_A_SPOT"},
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
            v = (userdata.get(k) or "").strip()
            if v:
                return v
    except Exception:
        pass
    return ""


def send_tg_alert(text: str, enabled: bool, token: str, chat_id: str) -> bool:
    if not enabled:
        return False
    if not token or not chat_id:
        print("⚠️ เปิด --send-telegram ไว้แต่ไม่พบ TG Token/Chat ID ใน env (แสดงเฉพาะบนจอ)")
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


def fetch_readonly_context(gh_token: str, default_balance: float) -> dict:
    ctx = {
        "pending_count": 0,
        "pending_refs": [],
        "daily_pnl_usd": 0.0,
        "balance": default_balance,
        "red_news": [],
        "source": "local_default",
    }
    headers = {"Accept": "application/vnd.github.raw+json", "User-Agent": "Colab-Live-Radar"}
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


def fetch_okx_candles(inst_id: str, bar: str = "15m", limit: int = 150) -> pd.DataFrame:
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
    df["time_th"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_convert(TH_TZ)
    return df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)


def fetch_okx_funding(inst_id: str) -> float:
    if not inst_id:
        return 0.0
    try:
        r = requests.get(f"{OKX_REST}/api/v5/public/funding-rate", params={"instId": inst_id}, timeout=8)
        data = r.json().get("data") or []
        return float(data[0].get("fundingRate", 0.0)) if data else 0.0
    except Exception:
        return 0.0


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()

    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()

    up_m = d["high"].diff()
    dn_m = -d["low"].diff()
    plus_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    minus_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr14"].replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr14"].replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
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


def evaluate_btc_squeeze(df: pd.DataFrame, funding_rate: float, sec_to_close: int, live_px: float | None, vol_thr: float, pre_sec: int):
    d = add_indicators(df)
    closed = d.iloc[-2]
    live = d.iloc[-1].copy()
    if live_px:
        live["close"] = live_px
        live["high"] = max(float(live["high"]), live_px)
        live["low"] = min(float(live["low"]), live_px)

    avg_vol = max(float(d.iloc[-22:-2]["volume"].mean()), 1e-9)
    c_vol_x = round(float(closed["volume"]) / avg_vol, 2)
    l_vol_x = round(float(live["volume"]) / avg_vol, 2)
    whip_flag, whip_txt = detect_whipsaw(live, float(closed["atr14"]))

    c_o, c_h, c_l, c_c = float(closed["open"]), float(closed["high"]), float(closed["low"]), float(closed["close"])
    c_ema20, c_atr = float(closed["ema20"]), float(closed["atr14"])
    bar_rng = max(c_h - c_l, 1e-9)
    body_pct = ((c_c - c_o) / max(c_o, 1e-9)) * 100.0
    close_pos = (c_c - c_l) / bar_rng

    confirmed = None
    entry = _round_px(float(live["close"]))
    sl_dist = min(max(c_atr * 1.25, c_c * 0.0055), c_c * 0.0135)

    if c_vol_x >= vol_thr and body_pct >= 0.45 and close_pos >= 0.65 and c_c > c_ema20 and funding_rate < 0.00030:
        sl = _round_px(entry - sl_dist)
        tp = _round_px(entry + sl_dist * 3.0)
        confirmed = {"side": "UP", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 3.0, "reason": f"Vol {c_vol_x}x >= {vol_thr}x | เขียว +{body_pct:.2f}% ทะลุ EMA20"}
    elif c_vol_x >= vol_thr and body_pct <= -0.45 and close_pos <= 0.35 and c_c < c_ema20 and funding_rate > -0.00025:
        sl = _round_px(entry + sl_dist)
        tp = _round_px(entry - sl_dist * 3.0)
        confirmed = {"side": "DOWN", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 3.0, "reason": f"Vol {c_vol_x}x >= {vol_thr}x | แดง {body_pct:.2f}% หลุด EMA20"}

    pre_alert = None
    if sec_to_close <= pre_sec and not whip_flag:
        l_o, l_h, l_l, l_c = float(live["open"]), float(live["high"]), float(live["low"]), float(live["close"])
        l_body_pct = ((l_c - l_o) / max(l_o, 1e-9)) * 100.0
        l_pos = (l_c - l_l) / max(l_h - l_l, 1e-9)
        if l_vol_x >= (vol_thr * 0.80):
            if l_body_pct >= 0.35 and l_pos >= 0.60 and l_c > float(live["ema20"]) and funding_rate < 0.00030:
                pre_alert = {"side": "UP", "bar_ts": int(live["ts_ms"]), "note": f"Vol สด {l_vol_x}x | เขียว +{l_body_pct:.2f}% (รอปิดใน {sec_to_close} วิ)"}
            elif l_body_pct <= -0.35 and l_pos <= 0.40 and l_c < float(live["ema20"]) and funding_rate > -0.00025:
                pre_alert = {"side": "DOWN", "bar_ts": int(live["ts_ms"]), "note": f"Vol สด {l_vol_x}x | แดง {l_body_pct:.2f}% (รอปิดใน {sec_to_close} วิ)"}

    return {
        "price": entry,
        "ema20": _round_px(float(live["ema20"])),
        "ema50": _round_px(float(live["ema50"])),
        "htf": "N/A (Squeeze)",
        "adx": round(float(closed["adx14"]), 1),
        "rsi": round(float(live["rsi14"]), 1),
        "vol_txt": f"ปิด {c_vol_x}x | สด {l_vol_x}x (เป้า {vol_thr}x)",
        "funding": f"{funding_rate * 100:+.4f}%",
        "whipsaw": whip_txt,
        "whip_flag": whip_flag,
        "pre_alert": pre_alert,
        "confirmed": confirmed,
    }


def evaluate_paxg_mode_a(df_15m: pd.DataFrame, df_4h: pd.DataFrame, sec_to_close: int, live_px: float | None, pre_sec: int):
    d = add_indicators(df_15m)
    h4 = add_indicators(df_4h)
    htf_dir = "UP" if float(h4.iloc[-2]["ema20"]) > float(h4.iloc[-2]["ema50"]) else "DOWN"

    closed = d.iloc[-2]
    live = d.iloc[-1].copy()
    if live_px:
        live["close"] = live_px
        live["high"] = max(float(live["high"]), live_px)
        live["low"] = min(float(live["low"]), live_px)

    whip_flag, whip_txt = detect_whipsaw(live, float(closed["atr14"]))
    entry = _round_px(float(live["close"]))

    c_o, c_h, c_l, c_c = float(closed["open"]), float(closed["high"]), float(closed["low"]), float(closed["close"])
    c_ema20, c_ema50 = float(closed["ema20"]), float(closed["ema50"])
    c_adx, c_atr = float(closed["adx14"]), float(closed["atr14"])
    atr_pct = (c_atr / max(entry, 1e-9)) * 100.0
    sl_pct = max(0.25, round(atr_pct * 2.0, 3))

    now_h = datetime.now(TH_TZ).hour
    rollover_blocked = 4 <= now_h < 6
    confirmed = None
    if not rollover_blocked and c_adx >= 12.0:
        if htf_dir == "UP" and c_ema20 > c_ema50 and c_c < c_o and c_l <= c_ema20 and c_c > c_ema50:
            sl = _round_outward(entry * (1.0 - sl_pct / 100.0), away_up=False, decimals=2)
            tp = _round_outward(entry * (1.0 + sl_pct / 100.0), away_up=True, decimals=2)
            confirmed = {"side": "UP", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 1.0, "reason": f"S6_DIP_UP | 4H UP + ย่อแตะ EMA20 ไม่หลุด EMA50 (ADX {c_adx:.1f} | BE 80%)"}
        elif htf_dir == "DOWN" and c_ema20 < c_ema50 and c_c > c_o and c_h >= c_ema20 and c_c < c_ema50:
            sl = _round_outward(entry * (1.0 + sl_pct / 100.0), away_up=True, decimals=2)
            tp = _round_outward(entry * (1.0 - sl_pct / 100.0), away_up=False, decimals=2)
            confirmed = {"side": "DOWN", "bar_ts": int(closed["ts_ms"]), "entry": entry, "sl": sl, "tp": tp, "rr": 1.0, "reason": f"S6_DIP_DOWN | 4H DOWN + เด้งแตะ EMA20 ไม่ทะลุ EMA50 (ADX {c_adx:.1f} | BE 80%)"}

    pre_alert = None
    if not rollover_blocked and sec_to_close <= pre_sec and float(live["adx14"]) >= 12.0 and not whip_flag:
        l_o, l_h, l_l, l_c = float(live["open"]), float(live["high"]), float(live["low"]), float(live["close"])
        l_e20, l_e50 = float(live["ema20"]), float(live["ema50"])
        if htf_dir == "UP" and l_e20 > l_e50 and l_c < l_o and l_l <= l_e20 and l_c > l_e50:
            pre_alert = {"side": "UP", "bar_ts": int(live["ts_ms"]), "note": f"กำลังย่อแตะ EMA20 ({l_e20:.2f}) ในเทรนด์ 4H UP (รอปิดใน {sec_to_close} วิ)"}
        elif htf_dir == "DOWN" and l_e20 < l_e50 and l_c > l_o and l_h >= l_e20 and l_c < l_e50:
            pre_alert = {"side": "DOWN", "bar_ts": int(live["ts_ms"]), "note": f"กำลังเด้งแตะ EMA20 ({l_e20:.2f}) ในเทรนด์ 4H DOWN (รอปิดใน {sec_to_close} วิ)"}

    return {
        "price": entry,
        "ema20": _round_px(float(live["ema20"])),
        "ema50": _round_px(float(live["ema50"])),
        "htf": f"4H {htf_dir}",
        "adx": round(c_adx, 1),
        "rsi": round(float(live["rsi14"]), 1),
        "vol_txt": f"SL/TP 2ATR = {sl_pct:.2f}%",
        "funding": "Spot 24/7",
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
    p = argparse.ArgumentParser(description="Colab Live Session Radar V1.0 (OKX Real-Time Read-Only)")
    p.add_argument("--minutes", type=int, default=120, help="Session duration in minutes")
    p.add_argument("--refresh", type=int, default=3, help="Dashboard refresh interval in seconds")
    p.add_argument("--pre-alert-sec", type=int, default=90, help="Seconds before 15m close to fire Pre-Alert")
    p.add_argument("--btc-vol", type=float, default=3.2, help="BTC Squeeze volume multiple threshold")
    p.add_argument("--portfolio", type=float, default=100.0, help="Paper/Live reference portfolio USDT")
    p.add_argument("--risk-pct", type=float, default=2.0, help="Risk percent per trade")
    p.add_argument("--leverage", type=float, default=5.0, help="Max leverage cap")
    p.add_argument("--send-telegram", action="store_true", help="Send alerts to Telegram")
    p.add_argument("--target", choices=["MACRO", "SIGNAL"], default="MACRO", help="Telegram room target")
    return p.parse_args()


def main():
    args = parse_args()
    gh_token = _resolve_env(("GH_TOKEN", "GITHUB_TOKEN"))
    tg_token = _resolve_env(("BOOM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"))
    tg_chat = _resolve_env(
        ("BOOM_CHAT_ID", "TELEGRAM_CHAT_ID") if args.target == "MACRO" else ("TELEGRAM_CHAT_ID", "BOOM_CHAT_ID")
    )

    STOP_EVENT.clear()
    start_ws_thread()

    start_t = time.time()
    end_t = start_t + (args.minutes * 60)
    last_ctx_sync = 0.0
    last_candle_sync = 0.0
    last_funding_sync = 0.0
    last_bar_bucket = -1

    ctx = fetch_readonly_context(gh_token, args.portfolio)
    btc_funding = fetch_okx_funding(ASSETS["BTCUSDT"]["funding_inst"])
    candles = {}
    sent_pre_keys = set()
    sent_conf_keys = set()
    event_log = []

    try:
        while time.time() < end_t:
            now_dt = datetime.now(TH_TZ)
            now_ts = time.time()
            bucket = int(now_ts // 900)
            sec_into_bar = int(now_ts % 900)
            sec_to_close = 900 - sec_into_bar

            need_candles = (bucket != last_bar_bucket and sec_into_bar >= 2) or (now_ts - last_candle_sync >= 12) or not candles
            if need_candles:
                try:
                    candles["BTC_15m"] = fetch_okx_candles(ASSETS["BTCUSDT"]["okx_inst"], "15m", 150)
                    candles["PAXG_15m"] = fetch_okx_candles(ASSETS["PAXGUSDT"]["okx_inst"], "15m", 150)
                    if "PAXG_4h" not in candles or bucket != last_bar_bucket:
                        candles["PAXG_4h"] = fetch_okx_candles(ASSETS["PAXGUSDT"]["okx_inst"], "4H", 100)
                    last_candle_sync = now_ts
                    if sec_into_bar >= 2:
                        last_bar_bucket = bucket
                except Exception as e:
                    event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] ⚠️ OKX REST warning: {str(e)[:60]}")

            if now_ts - last_ctx_sync >= 300:
                ctx = fetch_readonly_context(gh_token, args.portfolio)
                last_ctx_sync = now_ts
            if now_ts - last_funding_sync >= 120:
                btc_funding = fetch_okx_funding(ASSETS["BTCUSDT"]["funding_inst"])
                last_funding_sync = now_ts

            btc_live = LIVE_TICKS.get(ASSETS["BTCUSDT"]["okx_inst"], {}).get("price")
            paxg_live = LIVE_TICKS.get(ASSETS["PAXGUSDT"]["okx_inst"], {}).get("price")
            evals = {}
            if "BTC_15m" in candles and len(candles["BTC_15m"]) >= 60:
                evals["BTCUSDT"] = evaluate_btc_squeeze(candles["BTC_15m"], btc_funding, sec_to_close, btc_live, args.btc_vol, args.pre_alert_sec)
            if "PAXG_15m" in candles and "PAXG_4h" in candles and len(candles["PAXG_15m"]) >= 60:
                evals["PAXGUSDT"] = evaluate_paxg_mode_a(candles["PAXG_15m"], candles["PAXG_4h"], sec_to_close, paxg_live, args.pre_alert_sec)

            quota_blocked = (ctx["pending_count"] >= 2) or (ctx["daily_pnl_usd"] <= -(args.portfolio * 0.05))

            for sym, ev in evals.items():
                if ev["pre_alert"]:
                    pk = f"{sym}:{ev['pre_alert']['bar_ts']}:{ev['pre_alert']['side']}"
                    if pk not in sent_pre_keys:
                        sent_pre_keys.add(pk)
                        p_msg = (
                            f"⏳ [COLAB PRE-ALERT] {sym} 15m -> {ev['pre_alert']['side']}\n"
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
                        sl_pct = abs(c["entry"] - c["sl"]) / max(c["entry"], 1e-9) * 100.0
                        tp_pct = abs(c["tp"] - c["entry"]) / max(c["entry"], 1e-9) * 100.0
                        side_lbl = "🟢 LONG" if c["side"] == "UP" else "🔴 SHORT"
                        sizing = format_sizing(c["entry"], c["sl"], args.portfolio, args.risk_pct, args.leverage)
                        c_msg = (
                            f"⚡ [COLAB LIVE CONFIRMED] {sym} 15m | {side_lbl}\n"
                            f"• เหตุผล: {c['reason']}\n"
                            f"• Entry: {c['entry']} | SL: {c['sl']} (-{sl_pct:.2f}%) | TP: {c['tp']} (+{tp_pct:.2f}% | {c['rr']:.1f}R)\n"
                            f"• {sizing}\n"
                            f"• โควตาพอร์ตจริง ({ctx['source']}): {ctx['pending_count']}/2 | Daily PnL: {ctx['daily_pnl_usd']:+.2f}$"
                        )
                        if quota_blocked:
                            c_msg += "\n⛔ หมายเหตุ: พอร์ตหลักติดเพดาน Cap/Daily Loss — แจ้งเพื่อเทียบกราฟเท่านั้น ห้ามกดเกินแผน"
                        event_log.append(f"[{now_dt.strftime('%H:%M:%S')}] {c_msg.splitlines()[0]} @ {c['entry']}")
                        send_tg_alert(c_msg, args.send_telegram, tg_token, tg_chat)

            clear_screen()
            ws_badge = "🟢 OKX WebSocket LIVE" if WS_STATUS["connected"] else "🟡 REST Fallback"
            rem_min = max(0, int((end_t - now_ts) // 60))
            quota_badge = "⛔ เต็มเพดาน/ติดเบรก" if quota_blocked else "✅ พร้อมยิง"

            print("=" * 86)
            print(f"⚡ COLAB LIVE SESSION RADAR V1.0 | {now_dt.strftime('%Y-%m-%d %H:%M:%S TH')} | {ws_badge}")
            print(f"⏱️ ปิดแท่ง 15m ใน: {sec_to_close // 60:02d}:{sec_to_close % 60:02d} | เหลือเวลาเซสชัน: {rem_min} นาที | TG Alert: {'ON' if args.send_telegram else 'OFF (ดูบนจอ)'}")
            print(f"💼 พอร์ต ({ctx['source']} Read-Only): ${ctx['balance']:.2f} | ค้าง PENDING: {ctx['pending_count']}/2 {ctx['pending_refs']} | วันนี้: {ctx['daily_pnl_usd']:+.2f}$ | {quota_badge}")
            print("=" * 86)

            for sym, ev in evals.items():
                tag_sig = "😴 ซุ่มรอแท่งปิด"
                if ev["confirmed"]:
                    c = ev["confirmed"]
                    tag_sig = f"🔥 CONFIRMED {c['side']} | Entry {c['entry']} | SL {c['sl']} | TP {c['tp']} ({c['rr']:.1f}R)"
                elif ev["pre_alert"]:
                    tag_sig = f"⏳ PRE-ALERT {ev['pre_alert']['side']} — {ev['pre_alert']['note']}"
                elif ev["whip_flag"]:
                    tag_sig = "🛑 พักก่อน! เจอสวิงกวาดไส้ (Whipsaw)"

                print(f"\n📌 {sym} ({ASSETS[sym]['mode']}) | ราคาสด: {ev['price']} | {ev['htf']}")
                print(f"   EMA20: {ev['ema20']} | EMA50: {ev['ema50']} | ADX: {ev['adx']} | RSI: {ev['rsi']} | {ev['funding']}")
                print(f"   เกณฑ์สูตร: {ev['vol_txt']} | สภาวะกราฟ: {ev['whipsaw']}")
                print(f"   สถานะไม้: {tag_sig}")

            print("\n" + "-" * 86)
            print("📰 ข่าวล่าสุดจากระบบหลัก (cache/news_intel.json):")
            for rn in (ctx["red_news"] or ["  (ยังไม่มีข่าวใหม่)"]):
                print(f"   • {rn}")

            if event_log:
                print("\n📜 บันทึกสัญญาณรอบนี้ (ล่าสุด 6 รายการ):")
                for lg in event_log[-6:]:
                    print(f"   {lg}")

            print("-" * 86)
            print("💡 กดปุ่ม Stop (■) เมื่อเลิกเทรด — โหมดนี้เป็น Read-Only ไม่รบกวนบอทหลักบน GitHub")
            time.sleep(max(1, args.refresh))
    except KeyboardInterrupt:
        print("\n🛑 หยุด Colab Live Session Radar เรียบร้อยครับ")
    finally:
        STOP_EVENT.set()


if __name__ == "__main__":
    main()
