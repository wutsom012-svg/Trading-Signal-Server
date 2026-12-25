# -*- coding: utf-8 -*-
"""V20.1 HTF Sniper Engine (Data-Proven Asset-Specific 1H/4H/1D + Gemini Free Thinking Committee).

Asset-Specific Stage 1 & Risk Profiles (grounded in 180d walk-forward sweep 6ca43c4):
- BTCUSDT: IMPULSE_FADE_4H + R_WIDE_BE (SL = max(2.0*ATR_1H, 0.85%), TP = 2.5*SL_dist, causal BE at +1.0R 1H close, Conv >= 80).
- XAUUSD:  V20_BASE (EMA_PULLBACK/BOS) + 1D_LOCK + London/NY Session (13:00-23:00 TH / 06:00-16:00 UTC) + R_BASE (SL = max(1.5*ATR_1H, 0.50%), TP = 2.5*SL_dist, Conv >= 85).

Stage 1: Deterministic Python Quant Gate (zero LLM tokens, closed bar iloc[-2] only).
Stage 2: Gemini Deep Thinking Chief Risk Officer + Devil's Advocate Committee.
Hard Gate: Execute & alert ONLY IF decision == "APPROVE", conviction >= asset_min_conv (80 BTC / 85 XAU), and rr >= 2.0.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
STATE_FILE = CACHE_DIR / "htf_sniper_state.json"
SKIPPED_LOG_FILE = CACHE_DIR / "htf_sniper_skipped.jsonl"
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
TH_TZ = timezone(timedelta(hours=7))

COOLDOWN_HOURS = 4.0
MAX_OPEN_PER_SYMBOL = 1
MAX_PORTFOLIO_OPEN = 2
MIN_ADX_1H = 20.0
RSI_MIN_1H = 32.0
RSI_MAX_1H = 68.0
SL_ATR_MULT = 1.5
SL_ATR_MULT_BTC = 2.0
TARGET_RR = 2.5
MIN_RR_GATE = 2.0
MIN_CONVICTION_GATE = 80
MIN_CONVICTION_GATE_GOLD = 85
MIN_SL_PCT_GOLD = 0.50
MIN_SL_PCT_CRYPTO = 0.85
GOLD_SESSION_START_TH = 13  # 13:00 Asia/Bangkok == 06:00 UTC
GOLD_SESSION_END_TH = 23    # 23:00 Asia/Bangkok == 16:00 UTC
IMPULSE_BODY_ATR_MULT = 1.5
IMPULSE_MAX_OPPOSING_WICK_RATIO = 0.35
IMPULSE_RSI_MAX_UP = 74.0
IMPULSE_RSI_MIN_DOWN = 26.0
EXTREME_BTC_FUNDING_LONG = 0.00030   # +0.03% -> crowded longs, veto LONG
EXTREME_BTC_FUNDING_SHORT = -0.00030  # -0.03% -> crowded shorts, veto SHORT

CSV_HEADERS = [
    "ref_id", "record_id", "timestamp", "mode", "interval", "symbol",
    "scenario", "entry_price", "target_price", "stop_loss", "confidence",
    "rr", "model_name", "status", "pnl_pct", "closed_at", "chart_path",
    "pnl_usd", "fee_usd", "balance_after",
]


def now_th() -> datetime:
    return datetime.now(TH_TZ)


def now_th_str() -> str:
    return now_th().strftime("%Y-%m-%d %H:%M:%S TH")


def is_gold_symbol(symbol: str) -> bool:
    s = str(symbol or "").upper().strip()
    return s in {"XAUUSD", "GOLD", "GC=F", "PAXGUSDT"} or s.startswith("XAU")


def is_btc_symbol(symbol: str) -> bool:
    s = str(symbol or "").upper().strip()
    return s.startswith("BTC")


def get_sl_atr_mult(symbol: str) -> float:
    """Return asset-specific SL ATR multiplier (BTC: 2.0 R_WIDE_BE, Gold/others: 1.5 R_BASE)."""
    return SL_ATR_MULT_BTC if is_btc_symbol(symbol) else SL_ATR_MULT


def get_min_conviction_gate(symbol: str = "") -> int:
    """Return asset-specific Stage 2 conviction threshold (Gold: 85 cautious, BTC/default: 80)."""
    return MIN_CONVICTION_GATE_GOLD if is_gold_symbol(symbol) else MIN_CONVICTION_GATE


def is_gold_rollover(now_dt_th: datetime | None = None) -> bool:
    """Block Gold entries during 04:00-06:00 Asia/Bangkok (UTC+7) daily rollover spread widening."""
    dt = now_dt_th or now_th()
    if dt.tzinfo is not None:
        dt = dt.astimezone(TH_TZ)
    return 4 <= dt.hour < 6


def is_gold_active_session(now_dt_th: datetime | None = None) -> bool:
    """Allow Gold entries only during London/NY active window: 13:00-23:00 Asia/Bangkok (06:00-16:00 UTC)."""
    dt = now_dt_th or now_th()
    if dt.tzinfo is not None:
        dt = dt.astimezone(TH_TZ)
    return GOLD_SESSION_START_TH <= dt.hour < GOLD_SESSION_END_TH


def _round_outward(price: float, away_up: bool, decimals: int = 2) -> float:
    scale = 10 ** decimals
    return (math.ceil(price * scale) / scale) if away_up else (math.floor(price * scale) / scale)


def load_state(state_file: Path = STATE_FILE) -> dict[str, Any]:
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("last_sent_ts", {})
                data.setdefault("last_analyzed_bar", {})
                return data
        except Exception:
            pass
    return {"last_sent_ts": {}, "last_analyzed_bar": {}}


def save_state(state: dict[str, Any], state_file: Path = STATE_FILE) -> None:
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} บันทึก state ไม่สำเร็จ: {ex}", flush=True)


def log_skipped(record: dict[str, Any], skipped_file: Path = SKIPPED_LOG_FILE) -> None:
    try:
        skipped_file.parent.mkdir(parents=True, exist_ok=True)
        entry = dict(record)
        entry.setdefault("timestamp_th", now_th_str())
        with skipped_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} บันทึก skipped log ไม่สำเร็จ: {ex}", flush=True)


def check_open_positions(
    symbol: str,
    index_csv: Path = INDEX_CSV,
    max_per_symbol: int = MAX_OPEN_PER_SYMBOL,
    max_portfolio: int = MAX_PORTFOLIO_OPEN,
) -> tuple[bool, str]:
    """Enforce max 1 PENDING per symbol and max 2 portfolio-wide in charts/chart_index.csv."""
    if not index_csv.exists():
        return True, "OK"
    try:
        df = pd.read_csv(index_csv)
        if df.empty or "status" not in df.columns:
            return True, "OK"
        pending_all = df[df["status"].astype(str).str.upper().str.strip() == "PENDING"]
        if len(pending_all) >= max_portfolio:
            refs = ", ".join(pending_all["ref_id"].astype(str).tail(3).tolist())
            return False, f"VETO_PORTFOLIO_CAP ({len(pending_all)}/{max_portfolio} PENDING | {refs})"
        if "symbol" in df.columns:
            sym_u = symbol.upper().strip()
            pending_sym = pending_all[pending_all["symbol"].astype(str).str.upper().str.strip() == sym_u]
            if len(pending_sym) >= max_per_symbol:
                ref = str(pending_sym.iloc[-1].get("ref_id", "-"))
                return False, f"VETO_OPEN_SYMBOL ({sym_u} มีไม้ PENDING อยู่แล้ว {len(pending_sym)}/{max_per_symbol} | {ref})"
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} อ่าน chart_index.csv ไม่สำเร็จ (fail-open): {ex}", flush=True)
    return True, "OK"


def check_cooldown(
    symbol: str,
    state: dict[str, Any],
    now_ts: float | None = None,
    cooldown_hours: float = COOLDOWN_HOURS,
) -> tuple[bool, str]:
    """Enforce 4-hour cooldown per symbol."""
    sym_u = symbol.upper().strip()
    last_ts = float((state.get("last_sent_ts") or {}).get(sym_u, 0.0) or 0.0)
    if last_ts <= 0:
        return True, "OK"
    cur_ts = now_ts if now_ts is not None else time.time()
    elapsed_h = (cur_ts - last_ts) / 3600.0
    if elapsed_h < cooldown_hours:
        remain_m = int(round((cooldown_hours - elapsed_h) * 60.0))
        return False, f"VETO_COOLDOWN ({sym_u} เหลือ {remain_m} นาที จาก {cooldown_hours:g} ชม.)"
    return True, "OK"


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower().strip() for c in d.columns]
    for col in ("open", "high", "low", "close"):
        if col not in d.columns:
            return pd.DataFrame()
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if "volume" in d.columns:
        d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
    else:
        d["volume"] = 0.0
    d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return d


def compute_tf_metrics(df: pd.DataFrame | None, tf_label: str) -> dict[str, Any] | None:
    """Compute indicators strictly on the last CLOSED bar (iloc[-2]) — zero lookahead/repainting."""
    if df is None or len(df) < 55:
        return None
    d = _normalize_ohlcv(df)
    if len(d) < 55:
        return None

    d["ema20"] = EMAIndicator(d["close"], window=20).ema_indicator()
    d["ema50"] = EMAIndicator(d["close"], window=50).ema_indicator()
    d["rsi14"] = RSIIndicator(d["close"], window=14).rsi()
    with np.errstate(divide="ignore", invalid="ignore"):
        adx_obj = ADXIndicator(d["high"], d["low"], d["close"], window=14)
        d["adx14"] = adx_obj.adx()
    d["atr14"] = AverageTrueRange(d["high"], d["low"], d["close"], window=14).average_true_range()

    # Strictly use closed bar iloc[-2] (never iloc[-1] forming candle)
    closed = d.iloc[-2]
    c_open = float(closed["open"])
    c_high = float(closed["high"])
    c_low = float(closed["low"])
    c_close = float(closed["close"])
    ema20 = float(closed["ema20"]) if pd.notna(closed["ema20"]) else c_close
    ema50 = float(closed["ema50"]) if pd.notna(closed["ema50"]) else c_close
    rsi14 = float(closed["rsi14"]) if pd.notna(closed["rsi14"]) else 50.0
    adx14 = float(closed["adx14"]) if pd.notna(closed["adx14"]) else 0.0
    atr14 = float(closed["atr14"]) if pd.notna(closed["atr14"]) and float(closed["atr14"]) > 0 else c_close * 0.005

    if ema20 > ema50:
        trend_dir = "UP"
    elif ema20 < ema50:
        trend_dir = "DOWN"
    else:
        trend_dir = "FLAT"

    # Prior closed bars swing S/R (strictly excluding iloc[-2] and iloc[-1] for BOS)
    prior_20 = d.iloc[max(0, len(d) - 22):-2]
    prior_50 = d.iloc[max(0, len(d) - 52):-2]
    prev_20_high = float(prior_20["high"].max()) if not prior_20.empty else c_high
    prev_20_low = float(prior_20["low"].min()) if not prior_20.empty else c_low
    swing_50_high = float(prior_50["high"].max()) if not prior_50.empty else prev_20_high
    swing_50_low = float(prior_50["low"].min()) if not prior_50.empty else prev_20_low

    body = abs(c_close - c_open)
    upper_wick = max(0.0, c_high - max(c_open, c_close))
    lower_wick = max(0.0, min(c_open, c_close) - c_low)

    candle_time = str(closed["time"]) if "time" in d.columns else ""
    return {
        "tf": tf_label,
        "candle_time": candle_time,
        "open": round(c_open, 4),
        "high": round(c_high, 4),
        "low": round(c_low, 4),
        "close": round(c_close, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "trend_dir": trend_dir,
        "adx14": round(adx14, 2),
        "rsi14": round(rsi14, 2),
        "atr14": round(atr14, 4),
        "atr_pct": round((atr14 / max(c_close, 1e-9)) * 100.0, 3),
        "prev_20_high": round(prev_20_high, 4),
        "prev_20_low": round(prev_20_low, 4),
        "swing_50_high": round(swing_50_high, 4),
        "swing_50_low": round(swing_50_low, 4),
        "body": round(body, 4),
        "upper_wick": round(upper_wick, 4),
        "lower_wick": round(lower_wick, 4),
    }


def calculate_levels(
    symbol: str,
    side: str,
    entry: float,
    atr_1h: float,
    sl_atr_mult: float | None = None,
) -> dict[str, float]:
    """Python-locked SL/TP levels (AI cannot override): SL = max(atr_mult*ATR_1H, min_pct), TP = 2.5*SL_dist."""
    atr_mult = float(sl_atr_mult) if sl_atr_mult is not None else get_sl_atr_mult(symbol)
    min_sl_pct = MIN_SL_PCT_GOLD if is_gold_symbol(symbol) else MIN_SL_PCT_CRYPTO
    min_sl_dist = entry * (min_sl_pct / 100.0)
    raw_sl_dist = max(atr_mult * atr_1h, min_sl_dist)

    entry_r = round(float(entry), 2)
    if side == "UP":
        sl_r = _round_outward(entry_r - raw_sl_dist, away_up=False, decimals=2)
        actual_sl_dist = max(entry_r - sl_r, 0.01)
        tp_r = _round_outward(entry_r + TARGET_RR * actual_sl_dist, away_up=True, decimals=2)
    else:
        sl_r = _round_outward(entry_r + raw_sl_dist, away_up=True, decimals=2)
        actual_sl_dist = max(sl_r - entry_r, 0.01)
        tp_r = _round_outward(entry_r - TARGET_RR * actual_sl_dist, away_up=False, decimals=2)

    sl_dist_final = abs(entry_r - sl_r)
    tp_dist_final = abs(tp_r - entry_r)
    rr_final = round(tp_dist_final / max(sl_dist_final, 1e-9), 2)

    return {
        "entry": entry_r,
        "sl": sl_r,
        "tp": tp_r,
        "sl_dist": round(sl_dist_final, 4),
        "sl_pct": round((sl_dist_final / max(entry_r, 1e-9)) * 100.0, 2),
        "tp_pct": round((tp_dist_final / max(entry_r, 1e-9)) * 100.0, 2),
        "sl_atr_mult": atr_mult,
        "rr": rr_final,
    }


def _detect_1h_setup(m1h: dict[str, Any], side: str) -> str | None:
    """Detect pullback/retest near EMA20/EMA50 OR clean structure break on closed 1H bar."""
    c_open = m1h["open"]
    c_high = m1h["high"]
    c_low = m1h["low"]
    c_close = m1h["close"]
    ema20 = m1h["ema20"]
    ema50 = m1h["ema50"]
    atr = max(m1h["atr14"], c_close * 0.0005, 1e-6)
    body = m1h["body"]
    lower_wick = m1h["lower_wick"]
    upper_wick = m1h["upper_wick"]

    if side == "UP":
        # Clean BOS UP above prior 20 closed bars
        if c_close > m1h["prev_20_high"] and c_close > c_open and c_close > ema20:
            return "BOS_UP"
        # Pullback / retest near EMA20 or EMA50 holding above EMA50
        near_ema20 = (c_low <= ema20 + 0.35 * atr) and (abs(c_close - ema20) <= 1.2 * atr)
        near_ema50 = (c_low <= ema50 + 0.35 * atr) and (c_low >= ema50 - 0.6 * atr)
        bullish_hold = (c_close >= ema50) and (c_close >= c_open or lower_wick >= max(body, 0.25 * atr))
        if (near_ema20 or near_ema50) and bullish_hold and ema20 >= ema50 * 0.999:
            return "EMA_PULLBACK_UP"
    elif side == "DOWN":
        # Clean BOS DOWN below prior 20 closed bars
        if c_close < m1h["prev_20_low"] and c_close < c_open and c_close < ema20:
            return "BOS_DOWN"
        # Pullback / retest near EMA20 or EMA50 holding below EMA50
        near_ema20 = (c_high >= ema20 - 0.35 * atr) and (abs(c_close - ema20) <= 1.2 * atr)
        near_ema50 = (c_high >= ema50 - 0.35 * atr) and (c_high <= ema50 + 0.6 * atr)
        bearish_hold = (c_close <= ema50) and (c_close <= c_open or upper_wick >= max(body, 0.25 * atr))
        if (near_ema20 or near_ema50) and bearish_hold and ema20 <= ema50 * 1.001:
            return "EMA_PULLBACK_DOWN"

    return None


def _detect_btc_impulse_fade_4h(m1h: dict[str, Any], trend_4h: str) -> tuple[str, str] | None:
    """Detect closed 1H IMPULSE_FADE_4H setup matching scripts/backtest_htf_sniper.py exactly.

    Rules (sweep winner: PF 1.63, +13.09R, BOTH_POS):
    - 4H trend is UP or DOWN
    - Closed 1H bar has body >= 1.5 * ATR_1H and opposing wick <= 35% of bar range
    - Impulse spikes WITH the 4H trend (bullish + RSI <= 74 on 4H UP; bearish + RSI >= 26 on 4H DOWN)
    - Trade fades the exhaustion spike (DOWN when 4H UP impulse, UP when 4H DOWN impulse)
    """
    if trend_4h not in ("UP", "DOWN"):
        return None
    bar_range = m1h["high"] - m1h["low"]
    if bar_range <= 0.0 or m1h["atr14"] <= 0.0:
        return None
    if m1h["body"] < IMPULSE_BODY_ATR_MULT * m1h["atr14"]:
        return None

    if trend_4h == "UP":
        if m1h["close"] <= m1h["open"]:
            return None
        if m1h["upper_wick"] > IMPULSE_MAX_OPPOSING_WICK_RATIO * bar_range:
            return None
        if m1h["rsi14"] > IMPULSE_RSI_MAX_UP:
            return None
        return "DOWN", "IMPULSE_FADE_DOWN"

    if trend_4h == "DOWN":
        if m1h["close"] >= m1h["open"]:
            return None
        if m1h["lower_wick"] > IMPULSE_MAX_OPPOSING_WICK_RATIO * bar_range:
            return None
        if m1h["rsi14"] < IMPULSE_RSI_MIN_DOWN:
            return None
        return "UP", "IMPULSE_FADE_UP"

    return None


def evaluate_stage1(
    symbol: str,
    df_1h: pd.DataFrame | None,
    df_4h: pd.DataFrame | None,
    df_1d: pd.DataFrame | None = None,
    now_dt_th: datetime | None = None,
    usd_red_news: list[str] | None = None,
    futures_metrics: dict[str, Any] | None = None,
    open_ok: tuple[bool, str] = (True, "OK"),
    cooldown_ok: tuple[bool, str] = (True, "OK"),
    force: bool = False,
) -> dict[str, Any]:
    """Deterministic Python Quant Gate (Stage 1) — zero LLM tokens."""
    sym_u = symbol.upper().strip()
    is_gold = is_gold_symbol(sym_u)
    is_btc = is_btc_symbol(sym_u)
    m1h = compute_tf_metrics(df_1h, "1H")
    m4h = compute_tf_metrics(df_4h, "4H")
    m1d = compute_tf_metrics(df_1d, "1D") if df_1d is not None else None

    if not m1h or not m4h:
        return {
            "passed": False,
            "reason": "INSUFFICIENT_CANDLE_DATA (ต้องการ >= 55 แท่งทั้ง 1H และ 4H)",
            "side": "NONE",
            "setup_type": "NONE",
            "metrics_1h": m1h,
            "metrics_4h": m4h,
            "metrics_1d": m1d,
            "levels": None,
            "vetoes": ["INSUFFICIENT_CANDLE_DATA"],
        }

    trend_4h = m4h["trend_dir"]
    trend_1d = m1d["trend_dir"] if m1d else "UNKNOWN"
    vetoes: list[str] = []

    # Safety Veto 1: Gold Rollover 04:00-06:00 TH (UTC+7) & Active Session Filter (13:00-23:00 TH / 06:00-16:00 UTC)
    if is_gold and is_gold_rollover(now_dt_th):
        vetoes.append("VETO_GOLD_ROLLOVER (04:00-06:00 TH สเปรดถ่าง)")
    if is_gold and not is_gold_active_session(now_dt_th):
        vetoes.append(
            f"VETO_GOLD_OUTSIDE_SESSION (นอกช่วงเทรดทอง {GOLD_SESSION_START_TH:02d}:00-{GOLD_SESSION_END_TH:02d}:00 TH / 06:00-16:00 UTC)"
        )

    # Safety Veto 2: ForexFactory USD High-Impact News +/-45m
    if usd_red_news:
        vetoes.append(f"VETO_USD_RED_NEWS ({', '.join(usd_red_news[:2])})")

    # Safety Veto 3: Open positions & portfolio cap
    if not open_ok[0]:
        vetoes.append(open_ok[1])

    # Safety Veto 4: 4-hour cooldown per symbol
    if not cooldown_ok[0]:
        vetoes.append(cooldown_ok[1])

    # 4H Trend Filter
    if trend_4h not in ("UP", "DOWN"):
        vetoes.append("VETO_4H_TREND_FLAT (4H EMA20 == EMA50)")

    # Asset-Specific Stage 1 Strategy Gate
    setup_type: str | None = None
    if is_btc:
        # BTCUSDT V20.1: IMPULSE_FADE_4H (no ADX>=20 or RSI 32..68 cap; uses RSI<=74/>=26 inside detector)
        fade_res = _detect_btc_impulse_fade_4h(m1h, trend_4h)
        if fade_res is not None:
            side, setup_type = fade_res
        else:
            side = ("DOWN" if trend_4h == "UP" else "UP") if trend_4h in ("UP", "DOWN") else "NONE"
            if force and side == "NONE":
                side = "UP" if m1h["close"] >= m1h["ema20"] else "DOWN"
            vetoes.append(
                f"VETO_NO_IMPULSE_FADE_1H (ไม่พบแท่ง 1H Impulse >= {IMPULSE_BODY_ATR_MULT:g} ATR ฝั่ง 4H {trend_4h} เพื่อ Fade)"
            )
    else:
        side = trend_4h if trend_4h in ("UP", "DOWN") else "NONE"
        if force and side == "NONE":
            side = "UP" if m1h["close"] >= m1h["ema20"] else "DOWN"

        # XAUUSD V20.1: Enforce 1D_LOCK (1D EMA20 vs EMA50 must align with 4H trend)
        if is_gold and side in ("UP", "DOWN") and trend_1d != side:
            if trend_1d in ("UP", "DOWN"):
                vetoes.append(f"VETO_COUNTER_1D (1D={trend_1d} สวนทาง 4H={trend_4h})")
            else:
                vetoes.append(f"VETO_1D_UNALIGNED (1D={trend_1d} ไม่ยืนยัน 4H={trend_4h})")

        # 1H Quant Gates (V20_BASE): ADX >= 20, RSI in 32..68, Pullback/Retest or Clean BOS
        if m1h["adx14"] < MIN_ADX_1H:
            vetoes.append(f"VETO_LOW_ADX_1H ({m1h['adx14']} < {MIN_ADX_1H})")

        if not (RSI_MIN_1H <= m1h["rsi14"] <= RSI_MAX_1H):
            vetoes.append(f"VETO_RSI_OUT_OF_RANGE_1H ({m1h['rsi14']} not in {RSI_MIN_1H:.0f}..{RSI_MAX_1H:.0f})")

        setup_type = _detect_1h_setup(m1h, side) if side in ("UP", "DOWN") else None
        if not setup_type:
            vetoes.append(f"VETO_NO_1H_SETUP (ไม่พบ Pullback EMA20/50 หรือ BOS ฝั่ง {side})")

    # Safety Veto 5: BTC extreme opposing Funding Rate (checked against actual trade side)
    if is_btc and isinstance(futures_metrics, dict):
        fr = futures_metrics.get("funding_rate")
        if fr is not None:
            try:
                fr_f = float(fr)
                if side == "UP" and fr_f >= EXTREME_BTC_FUNDING_LONG:
                    vetoes.append(f"VETO_BTC_EXTREME_FUNDING_LONG ({fr_f * 100:+.4f}% >= +{EXTREME_BTC_FUNDING_LONG * 100:.2f}%)")
                elif side == "DOWN" and fr_f <= EXTREME_BTC_FUNDING_SHORT:
                    vetoes.append(f"VETO_BTC_EXTREME_FUNDING_SHORT ({fr_f * 100:+.4f}% <= {EXTREME_BTC_FUNDING_SHORT * 100:.2f}%)")
            except (TypeError, ValueError):
                pass

    levels = calculate_levels(sym_u, side, m1h["close"], m1h["atr14"]) if side in ("UP", "DOWN") else None
    passed = (len(vetoes) == 0) or force

    alignment_1d = "UNKNOWN"
    if trend_1d in ("UP", "DOWN") and side in ("UP", "DOWN"):
        alignment_1d = "ALIGNED" if trend_1d == side else "COUNTER_1D"

    return {
        "passed": passed,
        "forced": force and len(vetoes) > 0,
        "reason": "PASS" if len(vetoes) == 0 else ("FORCED: " + " | ".join(vetoes) if force else " | ".join(vetoes)),
        "side": side,
        "setup_type": setup_type or ("FORCED_TEST" if force else "NONE"),
        "alignment_1d": alignment_1d,
        "metrics_1h": m1h,
        "metrics_4h": m4h,
        "metrics_1d": m1d,
        "levels": levels,
        "vetoes": vetoes,
    }


def fetch_mtf_candles(symbol: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """Fetch 1H, 4H, and 1D OHLCV candles via crypto_data.getter (preserving global Config)."""
    from crypto_data.getter import Config as GetterConfig, get_candles

    prev_sym, prev_tf = GetterConfig.SYMBOL, GetterConfig.INTERVAL
    df_1h = df_4h = df_1d = None
    try:
        GetterConfig.SYMBOL = symbol
        GetterConfig.INTERVAL = "1h"
        df_1h = get_candles(interval="1h", limit=220)
        GetterConfig.INTERVAL = "4h"
        df_4h = get_candles(interval="4h", limit=120)
        try:
            GetterConfig.INTERVAL = "1d"
            df_1d = get_candles(interval="1d", limit=120)
        except Exception as ex:
            print(f"⚠️ [HTF Sniper] {now_th_str()} โหลด 1D ของ {symbol} ไม่สำเร็จ (fail-open): {ex}", flush=True)
            df_1d = None
    finally:
        GetterConfig.SYMBOL = prev_sym
        GetterConfig.INTERVAL = prev_tf
    return df_1h, df_4h, df_1d


def assemble_dossier(
    symbol: str,
    stage1: dict[str, Any],
    futures_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full structured dossier from existing modules (strictly Fail-Open)."""
    dossier: dict[str, Any] = {
        "timestamp_th": now_th_str(),
        "symbol": symbol,
        "side": stage1.get("side"),
        "setup_type": stage1.get("setup_type"),
        "alignment_1d": stage1.get("alignment_1d"),
        "metrics_1h": stage1.get("metrics_1h"),
        "metrics_4h": stage1.get("metrics_4h"),
        "metrics_1d": stage1.get("metrics_1d"),
        "python_locked_levels": stage1.get("levels"),
        "macro_world": {},
        "futures_metrics": futures_metrics or {},
        "past_lessons": "",
        "public_context": {},
    }

    try:
        from engine.macro_radar import get_world_snapshot
        world = get_world_snapshot(use_cache=True)
        if isinstance(world, dict):
            dossier["macro_world"] = {
                "timestamp_th": world.get("timestamp_th"),
                "assets": world.get("assets", {}),
                "shocks": world.get("shocks", []),
                "headlines": (world.get("headlines") or [])[:8],
            }
    except Exception as ex:
        print(f"⚠️ [Dossier] {now_th_str()} macro_radar fail-open: {ex}", flush=True)

    if is_btc_symbol(symbol) and not dossier["futures_metrics"]:
        try:
            from engine.crypto_squeeze_radar import get_futures_metrics
            dossier["futures_metrics"] = get_futures_metrics(symbol)
        except Exception as ex:
            print(f"⚠️ [Dossier] {now_th_str()} crypto_squeeze_radar fail-open: {ex}", flush=True)

    try:
        from engine.cause_effect_memory import recall_relevant_lessons
        dossier["past_lessons"] = recall_relevant_lessons(symbol, limit=6)
    except Exception as ex:
        print(f"⚠️ [Dossier] {now_th_str()} cause_effect_memory fail-open: {ex}", flush=True)

    pub_ctx: dict[str, Any] = {}
    try:
        from helper.public_market_context import (
            get_macro_news_sentiment,
            get_usd_thb_rate,
            is_us_market_holiday,
        )
        try:
            pub_ctx["usd_thb"] = get_usd_thb_rate()
        except Exception:
            pub_ctx["usd_thb"] = None
        try:
            is_hol, hol_name = is_us_market_holiday()
            pub_ctx["us_market_holiday"] = {"is_holiday": is_hol, "name": hol_name}
        except Exception:
            pub_ctx["us_market_holiday"] = {"is_holiday": False, "name": None}
        try:
            pub_ctx["finlight_sentiment"] = get_macro_news_sentiment(limit=3)
        except Exception:
            pub_ctx["finlight_sentiment"] = []
    except Exception as ex:
        print(f"⚠️ [Dossier] {now_th_str()} public_market_context fail-open: {ex}", flush=True)
    dossier["public_context"] = pub_ctx
    return dossier


def build_cro_prompt(symbol: str, stage1: dict[str, Any], dossier: dict[str, Any]) -> str:
    """Build Chief Risk Officer + Devil's Advocate prompt for Gemini Thinking Committee."""
    levels = stage1["levels"]
    side_label = "LONG (BUY)" if stage1["side"] == "UP" else "SHORT (SELL)"
    min_conv = get_min_conviction_gate(symbol)
    sl_mult = levels.get("sl_atr_mult", get_sl_atr_mult(symbol))
    compact_dossier = {
        "timestamp_th": dossier.get("timestamp_th"),
        "symbol": symbol,
        "proposed_direction": side_label,
        "setup_type": stage1.get("setup_type"),
        "alignment_1d": stage1.get("alignment_1d"),
        "metrics_1h_closed": dossier.get("metrics_1h"),
        "metrics_4h_closed": dossier.get("metrics_4h"),
        "metrics_1d_closed": dossier.get("metrics_1d"),
        "python_locked_levels": levels,
        "macro_world": dossier.get("macro_world"),
        "futures_metrics": dossier.get("futures_metrics") if is_btc_symbol(symbol) else None,
        "public_context": dossier.get("public_context"),
    }
    lessons = str(dossier.get("past_lessons") or "").strip()[:1800]

    if is_btc_symbol(symbol):
        strategy_ctx = (
            "STRATEGY CONTEXT (BTCUSDT — IMPULSE_FADE_4H + R_WIDE_BE):\n"
            "This is an intentional, data-proven 1H exhaustion-fade setup (180d walk-forward PASS: PF 1.63, +13.09R, BOTH_POS). "
            "Stage 1 detects a 1H >= 1.5*ATR impulse bar spiking WITH the 4H trend and fades AGAINST it for mean-reversion, "
            f"using wide {sl_mult:g}*ATR SL, 2.5R TP, and causal Break-Even once any closed 1H bar closes >= +1.0R. "
            "Do NOT reject merely because the trade fades the 4H trend; instead evaluate whether the impulse is an overextended "
            "exhaustion/liquidity grab (good fade) versus a fresh macro-catalyst runaway breakout (reject).\n\n"
        )
    elif is_gold_symbol(symbol):
        strategy_ctx = (
            "STRATEGY CONTEXT (XAUUSD — [CAUTIOUS / 1D+SESSION] V20_BASE + R_BASE):\n"
            "Stage 1 already enforced 4H+1D trend alignment (1D_LOCK) and London/NY active hours (13:00-23:00 TH / 06:00-16:00 UTC) "
            f"with {sl_mult:g}*ATR SL and 2.5R TP (fixed SL/TP, no BE). Because Gold Stage 1 alone was 0/51 BOTH_POS, "
            f"apply an EXTRA STRICT institutional bar (conviction >= {min_conv}) and reject any DXY/US10Y/VIX conflict or S/R trap.\n\n"
        )
    else:
        strategy_ctx = ""

    return (
        "You are the Chief Risk Officer (CRO) and Devil's Advocate for V20.1 HTF Sniper (Asset-Specific High-Conviction Trading Desk).\n"
        f"Asset: {symbol} | Proposed Trade: {side_label} | 1H Setup: {stage1.get('setup_type')} | 1D Alignment: {stage1.get('alignment_1d')}\n"
        f"Python-Locked Levels (CANNOT BE MODIFIED): Entry={levels['entry']}, SL={levels['sl']} (-{levels['sl_pct']}% | {sl_mult:g} ATR), "
        f"TP={levels['tp']} (+{levels['tp_pct']}%), R:R={levels['rr']}\n\n"
        f"{strategy_ctx}"
        "MANDATORY RISK PROTOCOL:\n"
        "1. FIRST play Devil's Advocate: explicitly identify the strongest reasons why this trade could hit Stop-Loss "
        "(e.g., overhead swing resistance / support trap, DXY/US10Y/VIX conflict, macro shock breakout, thin US holiday liquidity, "
        "crowded BTC funding, or recurring past loss pattern).\n"
        f"2. ONLY approve high-conviction institutional setups (conviction >= {min_conv}) where structure, key swing S/R room to TP, "
        "and macro environment clearly support the trade. When in doubt, REJECT.\n"
        "3. Return ONLY a single valid JSON object with EXACTLY these 5 keys:\n"
        "{\n"
        '  "devils_advocate": "เหตุผลสำคัญที่ไม้นี้อาจโดน SL (ภาษาไทยกระชับ 1-2 ประโยค)",\n'
        '  "macro_alignment": "ALIGNED | NEUTRAL | CONFLICTED — สรุปภาพมหภาคสั้นๆ 1 บรรทัด",\n'
        '  "decision": "APPROVE หรือ REJECT",\n'
        f'  "conviction": {min_conv},\n'
        '  "reasons": ["เหตุผลสั้นภาษาไทยข้อ 1", "เหตุผลสั้นภาษาไทยข้อ 2", "เหตุผลสั้นภาษาไทยข้อ 3"]\n'
        "}\n\n"
        f"=== STRUCTURED MARKET DOSSIER ===\n{json.dumps(compact_dossier, ensure_ascii=False)}\n\n"
        f"=== CAUSE-EFFECT & PAST TRADE MEMORY ===\n{lessons or 'No prior lessons recorded.'}"
    )


def should_execute_trade(verdict: dict[str, Any] | None, rr: float, symbol: str = "") -> tuple[bool, str]:
    """Hard Gate: APPROVE AND conviction >= asset_min_conv (80 BTC / 85 XAU) AND rr >= 2.0."""
    if not isinstance(verdict, dict):
        return False, "AI_COMMITTEE_UNAVAILABLE"
    decision = str(verdict.get("decision") or "").upper().strip()
    try:
        conviction = int(verdict.get("conviction", 0))
    except (TypeError, ValueError):
        conviction = 0
    min_conv = get_min_conviction_gate(symbol)
    if decision != "APPROVE":
        return False, f"AI_REJECTED (conviction={conviction})"
    if conviction < min_conv:
        return False, f"LOW_CONVICTION ({conviction} < {min_conv})"
    if rr < MIN_RR_GATE:
        return False, f"LOW_RR ({rr:.2f} < {MIN_RR_GATE:.2f})"
    return True, "APPROVED"


def draw_sniper_chart(
    df_1h: pd.DataFrame,
    out_path: Path,
    ref_id: str,
    symbol: str,
    side: str,
    levels: dict[str, float],
    conviction: int,
) -> Path | None:
    """Render clean 1H candlestick chart with EMA20/50 and Entry/SL/TP lines (fail-open)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import mplfinance as mpf
        from PIL import Image, ImageDraw

        plot_df = df_1h.tail(72).copy()
        plot_df["time"] = pd.to_datetime(plot_df["time"])
        plot_df = plot_df.set_index("time")
        rename_map = {c: c.capitalize() for c in ("open", "high", "low", "close", "volume") if c in plot_df.columns}
        plot_df = plot_df.rename(columns=rename_map)

        hlines = dict(
            hlines=[levels["entry"], levels["sl"], levels["tp"]],
            colors=["#facc15", "#ef4444", "#22c55e"],
            linestyle=["-", "--", "-."],
            linewidths=[1.4, 1.4, 1.5],
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mpf.plot(
            plot_df,
            type="candle",
            style="nightclouds",
            hlines=hlines,
            ema=(20, 50),
            volume=not is_gold_symbol(symbol),
            figsize=(10, 6),
            title=f"V20 HTF SNIPER | {symbol} 1H ({side}) | Conv {conviction}/100",
            savefig=dict(fname=str(out_path), dpi=130, bbox_inches="tight"),
        )
        try:
            img = Image.open(out_path).convert("RGB")
            w, h = img.size
            banner_h = 36
            canvas = Image.new("RGB", (w, h + banner_h), color=(15, 23, 42))
            canvas.paste(img, (0, banner_h))
            draw = ImageDraw.Draw(canvas)
            txt = (
                f"[{ref_id}] HTF_SNIPER 1H | {symbol} ({side}) | "
                f"Entry:{levels['entry']} | SL:{levels['sl']} | TP:{levels['tp']} | R:R {levels['rr']}"
            )
            draw.text((12, 10), txt, fill=(250, 204, 21))
            canvas.save(out_path)
        except Exception:
            pass
        return out_path
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} วาดชาร์ตไม่สำเร็จ (fail-open): {ex}", flush=True)
        return None


def append_chart_index(
    ref_id: str,
    symbol: str,
    side: str,
    levels: dict[str, float],
    conviction: int,
    model_name: str,
    chart_rel: str,
    index_csv: Path = INDEX_CSV,
) -> None:
    """Append approved HTF Sniper trade to charts/chart_index.csv with mode='htf_sniper', interval='1h'."""
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = index_csv.exists() and index_csv.stat().st_size > 0
    existing_cols = list(pd.read_csv(index_csv, nrows=0).columns) if file_exists else CSV_HEADERS

    row = {
        "ref_id": ref_id,
        "record_id": f"HTF-{int(time.time())}",
        "timestamp": now_th().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "htf_sniper",
        "interval": "1h",
        "symbol": symbol.upper().strip(),
        "scenario": side.upper().strip(),
        "entry_price": levels["entry"],
        "target_price": levels["tp"],
        "stop_loss": levels["sl"],
        "confidence": round(conviction / 100.0, 2),
        "rr": levels["rr"],
        "model_name": model_name or "gemini-thinking",
        "status": "PENDING",
        "pnl_pct": 0.0,
        "closed_at": "-",
        "chart_path": chart_rel,
    }
    with index_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=existing_cols, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _format_position_sizing(entry: float, sl: float) -> str:
    try:
        portfolio = float(os.getenv("PORTFOLIO_USDT", 100.0))
        risk_pct = float(os.getenv("RISK_PCT", 2.0))
        lev = float(os.getenv("TRADE_LEVERAGE", 5.0))
    except (TypeError, ValueError):
        portfolio, risk_pct, lev = 100.0, 2.0, 5.0

    sl_ratio = max(abs(entry - sl) / max(entry, 1e-9), 1e-5)
    risk_usd = portfolio * (risk_pct / 100.0)
    notional = min(risk_usd / sl_ratio, portfolio * lev)
    margin = notional / max(lev, 1.0)
    actual_risk = notional * sl_ratio
    return (
        f"💰 Sizing (พอร์ต ${portfolio:.0f} | {lev:g}x): "
        f"ขนาด ${notional:.1f} | Margin ${margin:.1f} | เสี่ยงจริง ~${actual_risk:.2f}"
    )


def _get_telegram_creds() -> tuple[str, str]:
    load_dotenv(BASE_DIR / ".env", override=False)
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("BOOM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("BOOM_CHAT_ID") or "").strip()
    return token, chat_id


def send_telegram_alert(caption: str, chart_path: Path | None = None) -> bool:
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        print(f"⚠️ [HTF Sniper] {now_th_str()} ไม่พบ TELEGRAM_BOT_TOKEN หรือ TELEGRAM_CHAT_ID", flush=True)
        return False
    try:
        if chart_path and chart_path.exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with chart_path.open("rb") as f:
                resp = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": caption[:1020]},
                    files={"photo": f},
                    timeout=20,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            resp = requests.post(url, data={"chat_id": chat_id, "text": caption}, timeout=20)
        ok = resp.status_code == 200
        print(
            f"📨 [HTF Sniper] {now_th_str()} Telegram: {'ส่งสำเร็จ' if ok else f'ล้มเหลว HTTP {resp.status_code}'}",
            flush=True,
        )
        return ok
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} ส่ง Telegram ไม่สำเร็จ: {ex}", flush=True)
        return False


def _format_telegram_caption(
    ref_id: str,
    symbol: str,
    stage1: dict[str, Any],
    verdict: dict[str, Any],
    model_name: str,
    dossier: dict[str, Any],
) -> str:
    levels = stage1["levels"]
    side = stage1["side"]
    sl_mult = levels.get("sl_atr_mult", get_sl_atr_mult(symbol))
    dir_icon = "🚀 LONG (BUY)" if side == "UP" else "🩸 SHORT (SELL)"
    reasons_txt = "\n".join(f"  • {r}" for r in verdict["reasons"][:3])
    sizing_line = _format_position_sizing(levels["entry"], levels["sl"])

    if is_gold_symbol(symbol):
        header = "🎯 V20.1 HTF SNIPER [CAUTIOUS / 1D+SESSION] (1H/4H/1D)"
        be_line = ""
    elif is_btc_symbol(symbol):
        header = "🎯 V20.1 HTF SNIPER (BTC IMPULSE_FADE_4H + R_WIDE_BE)"
        be_line = "🛡️ กฎกันทุน (BE): ขยับ SL มาจุดเข้าเมื่อแท่ง 1H ปิดบวก >= +1.0R\n"
    else:
        header = "🎯 V20.1 HTF SNIPER (1H/4H High-Conviction)"
        be_line = ""

    shadow_parts: list[str] = []
    pub = dossier.get("public_context") or {}
    if isinstance(pub.get("usd_thb"), (int, float)):
        shadow_parts.append(f"USD/THB {pub['usd_thb']:.2f}")
    hol = pub.get("us_market_holiday") or {}
    if hol.get("is_holiday"):
        shadow_parts.append(f"🇺🇸 วันหยุด US ({hol.get('name') or 'Holiday'})")
    shadow_line = f"\n🌐 Context: {' | '.join(shadow_parts)}" if shadow_parts else ""

    return (
        f"{header}\n"
        f"🔖 {ref_id} | {now_th_str()}\n"
        f"📌 {symbol} (1H) | {dir_icon} | Setup: {stage1['setup_type']}\n"
        f"📊 4H: {stage1['metrics_4h']['trend_dir']} | 1D: {stage1['alignment_1d']} | "
        f"ADX: {stage1['metrics_1h']['adx14']} | RSI: {stage1['metrics_1h']['rsi14']}\n"
        f"🎯 แผน (Python-Locked R:R {levels['rr']}):\n"
        f"  • Entry: {levels['entry']}\n"
        f"  • SL: {levels['sl']} (-{levels['sl_pct']}% | {sl_mult:g} ATR)\n"
        f"  • TP: {levels['tp']} (+{levels['tp_pct']}% | 2.5R)\n"
        f"{be_line}"
        f"{sizing_line}\n"
        f"🧠 Committee ({model_name} | Conviction {verdict['conviction']}/100):\n"
        f"{reasons_txt}\n"
        f"🌍 Macro: {verdict['macro_alignment']}\n"
        f"⚠️ Devil's Advocate: {verdict['devils_advocate']}"
        f"{shadow_line}"
    )


def run_symbol(
    symbol: str,
    state: dict[str, Any],
    usd_red_news: list[str],
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run full 2-stage V20.1 HTF Sniper pipeline for a single symbol."""
    sym_u = symbol.upper().strip()
    run_time_th = now_th().strftime("%Y-%m-%d %H:%M")
    print("-" * 68, flush=True)
    print(f"🔎 [V20.1 HTF Sniper] {now_th_str()} | {sym_u} (dry_run={dry_run}, force={force})", flush=True)

    open_ok = check_open_positions(sym_u)
    cooldown_ok = check_cooldown(sym_u, state)

    futures_metrics: dict[str, Any] | None = None
    if is_btc_symbol(sym_u):
        try:
            from engine.crypto_squeeze_radar import get_futures_metrics
            futures_metrics = get_futures_metrics(sym_u)
        except Exception as ex:
            print(f"⚠️ [HTF Sniper] {now_th_str()} futures metrics fail-open: {ex}", flush=True)

    try:
        df_1h, df_4h, df_1d = fetch_mtf_candles(sym_u)
    except Exception as ex:
        msg = f"DATA_FETCH_ERROR: {ex}"
        print(f"⚠️ [HTF Sniper] {now_th_str()} {sym_u} {msg}", flush=True)
        return {
            "symbol": sym_u,
            "time_th": run_time_th,
            "trend_4h": "-",
            "stage1": "ERROR",
            "adx_rsi": "- / -",
            "model": "-",
            "decision": "-",
            "action": f"ERROR ({msg[:60]})",
            "status": "ERROR",
            "reason": msg,
        }

    stage1 = evaluate_stage1(
        symbol=sym_u,
        df_1h=df_1h,
        df_4h=df_4h,
        df_1d=df_1d,
        now_dt_th=now_th(),
        usd_red_news=usd_red_news,
        futures_metrics=futures_metrics,
        open_ok=open_ok,
        cooldown_ok=cooldown_ok,
        force=force,
    )

    m1h = stage1.get("metrics_1h") or {}
    m4h = stage1.get("metrics_4h") or {}
    trend_4h_lbl = str(m4h.get("trend_dir") or "-")
    adx_rsi_lbl = f"{m1h.get('adx14', '-')} / {m1h.get('rsi14', '-')}"
    candle_time = str(m1h.get("candle_time") or "")
    print(
        f"📐 [Stage 1] {sym_u} bar={candle_time} | 4H={trend_4h_lbl} | 1D={stage1.get('alignment_1d')} | "
        f"1H close={m1h.get('close')} ADX={m1h.get('adx14')} RSI={m1h.get('rsi14')} | "
        f"setup={stage1.get('setup_type')} | result={stage1.get('reason')}",
        flush=True,
    )

    if not stage1["passed"]:
        print(f"😴 [Stage 1 VETO] {sym_u} -> ไม่เรียก LLM (ประหยัดโควต้า 100%)", flush=True)
        return {
            "symbol": sym_u,
            "time_th": run_time_th,
            "trend_4h": trend_4h_lbl,
            "stage1": "VETO",
            "adx_rsi": adx_rsi_lbl,
            "model": "-",
            "decision": "-",
            "action": f"VETO ({stage1['reason'][:80]})",
            "status": "STAGE1_SKIP",
            "reason": stage1["reason"],
        }

    # Avoid re-running Gemini on the exact same closed 1H bar unless --force
    if not force and candle_time and (state.get("last_analyzed_bar") or {}).get(sym_u) == candle_time:
        reason = f"ALREADY_ANALYZED_BAR ({candle_time})"
        print(f"⏭️ [HTF Sniper] {sym_u} {reason} -> ข้ามเพื่อไม่เผาคีย์ซ้ำ", flush=True)
        return {
            "symbol": sym_u,
            "time_th": run_time_th,
            "trend_4h": trend_4h_lbl,
            "stage1": "PASS",
            "adx_rsi": adx_rsi_lbl,
            "model": "-",
            "decision": "-",
            "action": f"SKIP ({reason})",
            "status": "DUPLICATE_BAR",
            "reason": reason,
        }

    # Stage 2: Gemini Deep Thinking Committee
    from engine.thinking_router import run_thinking_committee

    dossier = assemble_dossier(sym_u, stage1, futures_metrics=futures_metrics)
    prompt = build_cro_prompt(sym_u, stage1, dossier)
    verdict, model_name = run_thinking_committee(prompt, timeout=35.0)

    levels = stage1["levels"]
    execute_ok, gate_reason = should_execute_trade(verdict, float(levels["rr"]), symbol=sym_u)
    model_lbl = model_name or "-"
    if isinstance(verdict, dict):
        decision_lbl = f"{str(verdict.get('decision', '-')).upper()} / {verdict.get('conviction', '-')}"
    else:
        decision_lbl = "UNAVAILABLE / -"

    if not execute_ok:
        print(f"🛡️ [Stage 2 GATE] {sym_u} ไม่ผ่านเกณฑ์ ({gate_reason}) -> บันทึกเงียบลง skipped log", flush=True)
        if not dry_run:
            log_skipped({
                "symbol": sym_u,
                "candle_time": candle_time,
                "side": stage1["side"],
                "setup_type": stage1["setup_type"],
                "levels": levels,
                "model_name": model_name,
                "gate_reason": gate_reason,
                "verdict": verdict,
            })
        return {
            "symbol": sym_u,
            "time_th": run_time_th,
            "trend_4h": trend_4h_lbl,
            "stage1": "PASS",
            "adx_rsi": adx_rsi_lbl,
            "model": model_lbl,
            "decision": decision_lbl,
            "action": f"SKIP ({gate_reason})",
            "status": "STAGE2_SKIP",
            "reason": gate_reason,
        }

    now_tag = now_th().strftime("%Y%m%d_%H%M%S")
    ref_id = f"REF-HTF-1H-{now_tag}"
    caption = _format_telegram_caption(ref_id, sym_u, stage1, verdict, model_name, dossier)
    print("\n" + caption + "\n", flush=True)

    if dry_run:
        print("🧪 [DRY RUN] ไม่ส่ง Telegram, ไม่วาดชาร์ตลงดิสก์, ไม่บันทึก state/CSV", flush=True)
        return {
            "symbol": sym_u,
            "time_th": run_time_th,
            "trend_4h": trend_4h_lbl,
            "stage1": "PASS",
            "adx_rsi": adx_rsi_lbl,
            "model": model_lbl,
            "decision": decision_lbl,
            "action": f"DRY_RUN_APPROVED ({ref_id})",
            "status": "DRY_RUN_APPROVED",
            "ref_id": ref_id,
        }

    chart_path = BASE_DIR / "charts" / "htf_sniper" / "1h" / sym_u / f"{ref_id}_{sym_u}_{stage1['side']}.png"
    rendered = draw_sniper_chart(df_1h, chart_path, ref_id, sym_u, stage1["side"], levels, verdict["conviction"])
    chart_rel = str(rendered.relative_to(BASE_DIR)) if rendered else ""

    append_chart_index(
        ref_id=ref_id,
        symbol=sym_u,
        side=stage1["side"],
        levels=levels,
        conviction=verdict["conviction"],
        model_name=model_name,
        chart_rel=chart_rel,
    )
    send_telegram_alert(caption, rendered)

    # Persist state ONLY when a trade is actually executed (no non-trade commit spam)
    state.setdefault("last_sent_ts", {})[sym_u] = time.time()
    if candle_time:
        state.setdefault("last_analyzed_bar", {})[sym_u] = candle_time
    save_state(state)
    print(f"✅ [V20.1 HTF Sniper] เปิดไม้ {ref_id} ({sym_u} {stage1['side']}) เรียบร้อย!", flush=True)
    return {
        "symbol": sym_u,
        "time_th": run_time_th,
        "trend_4h": trend_4h_lbl,
        "stage1": "PASS",
        "adx_rsi": adx_rsi_lbl,
        "model": model_lbl,
        "decision": decision_lbl,
        "action": f"EXECUTED ({ref_id})",
        "status": "EXECUTED",
        "ref_id": ref_id,
    }


def _md_cell(val: Any) -> str:
    return str(val if val is not None else "-").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip() or "-"


def write_github_step_summary(results: list[dict[str, Any]], summary_path: str | None = None) -> bool:
    """Append a readable Markdown audit table to $GITHUB_STEP_SUMMARY (if configured)."""
    target = (summary_path if summary_path is not None else os.getenv("GITHUB_STEP_SUMMARY", "")).strip()
    if not target:
        return False

    lines = [
        f"### V20.1 HTF Sniper Run Summary ({now_th_str()})",
        "",
        "| Symbol | Time (TH) | 4H Trend | Stage 1 | ADX / RSI | Stage 2 Model | Decision / Conviction | Action |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            "| "
            + " | ".join([
                _md_cell(r.get("symbol", "-")),
                _md_cell(r.get("time_th", "-")),
                _md_cell(r.get("trend_4h", "-")),
                _md_cell(r.get("stage1", "-")),
                _md_cell(r.get("adx_rsi", "-")),
                _md_cell(r.get("model", "-")),
                _md_cell(r.get("decision", "-")),
                _md_cell(r.get("action") or r.get("status", "-")),
            ])
            + " |"
        )
    lines.append("")

    try:
        out_file = Path(target)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return True
    except Exception as ex:
        print(f"⚠️ [HTF Sniper] {now_th_str()} เขียน GITHUB_STEP_SUMMARY ไม่สำเร็จ: {ex}", flush=True)
        return False


def run_htf_sniper(symbols: list[str], dry_run: bool = False, force: bool = False) -> list[dict[str, Any]]:
    load_dotenv(BASE_DIR / ".env", override=False)
    print("=" * 68, flush=True)
    print(f"🎯 [V20.1 HTF SNIPER] เริ่มสแกน {now_th_str()} | Symbols={symbols} | DryRun={dry_run} | Force={force}", flush=True)
    print("=" * 68, flush=True)

    usd_red_news: list[str] = []
    try:
        from engine.gold_pro_signals import check_usd_high_impact_news
        usd_red_news = check_usd_high_impact_news(window_mins=45)
        if usd_red_news:
            print(f"🚨 [News Veto] พบข่าวแดง USD ภายใน ±45 นาที: {usd_red_news}", flush=True)
    except Exception as ex:
        print(f"⚠️ [News Check] fail-open: {ex}", flush=True)

    state = load_state()
    results = []
    for sym in symbols:
        res = run_symbol(sym, state=state, usd_red_news=usd_red_news, dry_run=dry_run, force=force)
        results.append(res)

    if not dry_run:
        write_github_step_summary(results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V20.1 HTF Sniper (Asset-Specific 1H/4H/1D Engine)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["XAUUSD", "BTCUSDT"],
        help="Target symbols to scan (default: XAUUSD BTCUSDT)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run without Telegram/CSV/state side effects")
    parser.add_argument("--force", action="store_true", help="Bypass Stage 1 vetoes and force Stage 2 evaluation")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    # Allow comma or space separated symbol tokens (e.g. --symbols "XAUUSD BTCUSDT")
    clean_syms: list[str] = []
    for token in args.symbols:
        for part in str(token).replace(",", " ").split():
            s = part.strip().upper()
            if s and s not in clean_syms:
                clean_syms.append(s)
    run_htf_sniper(clean_syms or ["XAUUSD", "BTCUSDT"], dry_run=args.dry_run, force=args.force)
