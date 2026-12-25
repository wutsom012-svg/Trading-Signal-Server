#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-Lookahead Historical / Walk-Forward Backtester for V20 HTF Sniper Stage 1 & Impulse Setups.

Evaluates pure Stage 1 deterministic edge (0 LLM tokens) with strict execution rigor:
- Signal evaluated ONLY on closed 1H bar i using 1H bars <= i and fully closed 4H/1D bars
  whose close timestamp <= bar i close timestamp.
- Entry price = next bar (i+1) Open price (never bar i Close).
- Pessimistic round-trip friction (spread + fees + slippage) applied to every trade:
    * BTCUSDT: 0.10% round-trip (0.05% entry + 0.05% exit)
    * XAUUSD:  0.05% round-trip (0.025% entry + 0.025% exit)
- Intrabar SL/TP collision: if BOTH SL and TP are touched in the same 1H candle, ALWAYS SL first.
- Gap-through-SL on later bars fills pessimistically at bar Open (worse than SL); TP fills at TP.
- Enforces max 1 open trade per symbol, 4-hour cooldown after exit, Python-locked calculate_levels
  (SL = max(1.5 * ATR_1H, min_pct), TP = 2.5 * SL_dist), and Gold rollover block (04:00-06:00 TH).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import htf_sniper as hs

BINANCE_BASE_URLS = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
)

ROUND_TRIP_FRICTION = {
    "BTC": 0.0010,  # 0.10% round-trip (0.05% entry + 0.05% exit)
    "GOLD": 0.0005,  # 0.05% round-trip (0.025% entry + 0.025% exit)
}

VARIANTS = (
    "V20_BASE",
    "V20_PLUS_IMPULSE",
    "IMPULSE_FOLLOW",
    "IMPULSE_FADE",
)

MIN_WARMUP_BARS = 55
IMPULSE_BODY_ATR_MULT = 1.5
IMPULSE_MAX_OPPOSING_WICK_RATIO = 0.35
IMPULSE_RSI_MAX_UP = 74.0
IMPULSE_RSI_MIN_DOWN = 26.0


@dataclass
class Trade:
    symbol: str
    variant: str
    side: str
    setup_type: str
    alignment_1d: str
    signal_ts: pd.Timestamp
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_raw: float
    exit_raw: float
    sl: float
    tp: float
    sl_dist: float
    outcome: str  # "TP" or "SL"
    pnl_r: float
    bars_held: int
    both_touched: bool = False
    gap_sl: bool = False


@dataclass
class SymbolDataset:
    symbol: str
    source: str
    df_1h: pd.DataFrame
    df_4h: pd.DataFrame
    df_1d: pd.DataFrame | None
    eval_start_utc: pd.Timestamp
    eval_end_utc: pd.Timestamp
    notes: list[str]


def get_round_trip_friction(symbol: str) -> float:
    return ROUND_TRIP_FRICTION["GOLD"] if hs.is_gold_symbol(symbol) else ROUND_TRIP_FRICTION["BTC"]


def _binance_interval_delta(interval: str) -> pd.Timedelta:
    mapping = {
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }
    return mapping[interval]


def fetch_binance_klines(
    symbol: str,
    interval: str,
    start_utc: datetime,
    end_utc: datetime,
) -> pd.DataFrame:
    """Paginate Binance public klines cleanly between start_utc and end_utc (closed bars only)."""
    start_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    step_ms = int(_binance_interval_delta(interval).total_seconds() * 1000)

    rows: list[list[Any]] = []
    cursor_ms = start_ms
    session = requests.Session()

    while cursor_ms < end_ms:
        params = {
            "symbol": symbol.upper().strip(),
            "interval": interval,
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        batch = None
        last_err: Exception | None = None
        for base_url in BINANCE_BASE_URLS:
            try:
                resp = session.get(f"{base_url}/api/v3/klines", params=params, timeout=20)
                if resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, list):
                        batch = payload
                        break
                    last_err = RuntimeError(f"Unexpected payload from {base_url}: {payload}")
                else:
                    last_err = RuntimeError(f"HTTP {resp.status_code} from {base_url}: {resp.text[:160]}")
            except Exception as exc:
                last_err = exc
        if batch is None:
            raise RuntimeError(f"Binance klines fetch failed for {symbol} {interval}: {last_err}")
        if not batch:
            break

        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        next_cursor = last_open_ms + step_ms
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor
        if len(batch) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["open_ts", "close_ts", "open", "high", "low", "close", "volume"])

    raw = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
        ],
    )
    raw["open_time"] = raw["open_time"].astype(np.int64)
    raw["close_time"] = raw["close_time"].astype(np.int64)
    # Keep strictly closed bars only (drop currently forming candle)
    raw = raw[raw["close_time"] < now_ms].copy()
    raw = raw.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

    df = pd.DataFrame({
        "open_ts": pd.to_datetime(raw["open_time"], unit="ms", utc=True),
        # Use exact bar boundary (open_ts + interval) so 4H/1D close aligns cleanly with 1H close
        "close_ts": pd.to_datetime(raw["open_time"] + step_ms, unit="ms", utc=True),
        "open": pd.to_numeric(raw["open"], errors="coerce"),
        "high": pd.to_numeric(raw["high"], errors="coerce"),
        "low": pd.to_numeric(raw["low"], errors="coerce"),
        "close": pd.to_numeric(raw["close"], errors="coerce"),
        "volume": pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0),
    })
    return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [str(c[0]).lower().strip() for c in d.columns]
    else:
        d.columns = [str(c).lower().strip() for c in d.columns]
    d = d.reset_index()
    time_col = "Datetime" if "Datetime" in d.columns else ("Date" if "Date" in d.columns else d.columns[0])
    d = d.rename(columns={time_col: "open_ts"})
    ts = pd.to_datetime(d["open_ts"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    else:
        ts = ts.dt.tz_convert("UTC")
    d["open_ts"] = ts
    for col in ("open", "high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0) if "volume" in d.columns else 0.0
    d = d.dropna(subset=["open", "high", "low", "close"])
    d = d.drop_duplicates(subset=["open_ts"]).sort_values("open_ts").reset_index(drop=True)
    return d[["open_ts", "open", "high", "low", "close", "volume"]]


def fetch_yfinance_gold(days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Fetch GC=F 1H (with warmup, graceful fallback) and derive causal UTC 4H + 1D bars."""
    notes: list[str] = []
    now_utc = datetime.now(timezone.utc)
    # 100 calendar days (~70+ UTC trading days) ensures 1D EMA50 and 4H EMA50 are fully warmed up
    warmup_days = 100
    target_total_days = days + warmup_days

    df_1h = pd.DataFrame()
    # Try explicit start/end first, then progressively shorter fallback windows if Yahoo limits 1H
    attempts: list[tuple[str, dict[str, Any]]] = [
        (
            f"start/end ({target_total_days}d incl. warmup)",
            {
                "start": (now_utc - timedelta(days=target_total_days)).strftime("%Y-%m-%d"),
                "end": (now_utc + timedelta(days=1)).strftime("%Y-%m-%d"),
            },
        ),
    ]
    for fallback_d in (180, 120, 90, 60):
        if fallback_d < target_total_days:
            attempts.append((f"period={fallback_d}d", {"period": f"{fallback_d}d"}))

    for label, kwargs in attempts:
        try:
            raw = yf.download("GC=F", interval="1h", progress=False, auto_adjust=False, **kwargs)
            parsed = _normalize_yf_df(raw)
            if len(parsed) >= MIN_WARMUP_BARS + 20:
                df_1h = parsed
                if label != attempts[0][0]:
                    notes.append(f"GC=F 1H fell back to {label}")
                break
        except Exception as exc:
            notes.append(f"GC=F 1H attempt {label} failed: {exc}")

    if df_1h.empty:
        raise RuntimeError(f"Failed to fetch GC=F 1H data from yfinance ({'; '.join(notes)})")

    now_ts = pd.Timestamp(now_utc)
    df_1h["close_ts"] = df_1h["open_ts"] + pd.Timedelta(hours=1)
    # Strictly drop any still-forming candle
    df_1h = df_1h[df_1h["close_ts"] <= now_ts].reset_index(drop=True)

    # Resample 1H -> 4H strictly in UTC (matches crypto_data/getter.py boundary convention).
    # Each 4H bucket [B, B+4h) is marked closed at B + 4h, ensuring zero lookahead.
    df_4h = (
        df_1h.set_index("open_ts")
        .resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    df_4h["close_ts"] = df_4h["open_ts"] + pd.Timedelta(hours=4)
    df_4h = df_4h[df_4h["close_ts"] <= now_ts].reset_index(drop=True)

    # Resample 1H -> 1D strictly in UTC (avoids Yahoo 1D holiday empty-response bugs and keeps
    # 1H/4H/1D prices 100% consistent). Each 1D bucket [D, D+1d) closes at D + 1d (zero lookahead).
    df_1d = (
        df_1h.set_index("open_ts")
        .resample("1D", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    df_1d["close_ts"] = df_1d["open_ts"] + pd.Timedelta(days=1)
    df_1d = df_1d[df_1d["close_ts"] <= now_ts].reset_index(drop=True)

    return df_1h, df_4h, df_1d, notes


def fetch_symbol_dataset(symbol: str, days: int) -> SymbolDataset:
    sym_u = symbol.upper().strip()
    now_utc = datetime.now(timezone.utc)
    notes: list[str] = []

    if hs.is_gold_symbol(sym_u):
        df_1h, df_4h, df_1d, yf_notes = fetch_yfinance_gold(days)
        notes.extend(yf_notes)
        source = "yfinance (GC=F)"
    else:
        df_1h = fetch_binance_klines(sym_u, "1h", now_utc - timedelta(days=days + 20), now_utc)
        df_4h = fetch_binance_klines(sym_u, "4h", now_utc - timedelta(days=days + 45), now_utc)
        df_1d = fetch_binance_klines(sym_u, "1d", now_utc - timedelta(days=days + 140), now_utc)
        source = "Binance public klines"

    if len(df_1h) < MIN_WARMUP_BARS + 2 or len(df_4h) < MIN_WARMUP_BARS:
        raise RuntimeError(f"Insufficient historical data for {sym_u}: 1H={len(df_1h)}, 4H={len(df_4h)}")

    eval_end_utc = df_1h["open_ts"].iloc[-1]
    requested_start_utc = eval_end_utc - pd.Timedelta(days=days)
    # Ensure at least MIN_WARMUP_BARS of both 1H and 4H exist before eval_start_utc
    earliest_1h_valid = df_1h["open_ts"].iloc[MIN_WARMUP_BARS - 1]
    earliest_4h_valid = df_4h["close_ts"].iloc[MIN_WARMUP_BARS - 1]
    eval_start_utc = max(requested_start_utc, earliest_1h_valid, earliest_4h_valid)

    actual_days = (eval_end_utc - eval_start_utc).total_seconds() / 86400.0
    if actual_days < days - 2:
        notes.append(f"Window constrained by available history/warmup: {actual_days:.1f}d vs requested {days}d")

    return SymbolDataset(
        symbol=sym_u,
        source=source,
        df_1h=df_1h,
        df_4h=df_4h,
        df_1d=df_1d,
        eval_start_utc=eval_start_utc,
        eval_end_utc=eval_end_utc,
        notes=notes,
    )


def precompute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute strictly causal indicators matching htf_sniper.compute_tf_metrics."""
    d = df.copy().reset_index(drop=True)
    d["ema20"] = EMAIndicator(d["close"], window=20).ema_indicator()
    d["ema50"] = EMAIndicator(d["close"], window=50).ema_indicator()
    d["rsi14"] = RSIIndicator(d["close"], window=14).rsi()
    with np.errstate(divide="ignore", invalid="ignore"):
        d["adx14"] = ADXIndicator(d["high"], d["low"], d["close"], window=14).adx()
    d["atr14"] = AverageTrueRange(d["high"], d["low"], d["close"], window=14).average_true_range()

    # Prior 20 closed bars strictly excluding bar i (matches d.iloc[len-22:-2] in htf_sniper.py)
    d["prev_20_high"] = d["high"].shift(1).rolling(20, min_periods=1).max()
    d["prev_20_low"] = d["low"].shift(1).rolling(20, min_periods=1).min()
    d["body"] = (d["close"] - d["open"]).abs()
    d["upper_wick"] = (d["high"] - np.maximum(d["open"], d["close"])).clip(lower=0.0)
    d["lower_wick"] = (np.minimum(d["open"], d["close"]) - d["low"]).clip(lower=0.0)
    return d


def _bar_metrics_1h(row: pd.Series) -> dict[str, Any]:
    c_open = float(row["open"])
    c_high = float(row["high"])
    c_low = float(row["low"])
    c_close = float(row["close"])
    ema20 = float(row["ema20"]) if pd.notna(row["ema20"]) else c_close
    ema50 = float(row["ema50"]) if pd.notna(row["ema50"]) else c_close
    rsi14 = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50.0
    adx14 = float(row["adx14"]) if pd.notna(row["adx14"]) else 0.0
    atr_raw = float(row["atr14"]) if pd.notna(row["atr14"]) and float(row["atr14"]) > 0 else c_close * 0.005
    prev_20_high = float(row["prev_20_high"]) if pd.notna(row["prev_20_high"]) else c_high
    prev_20_low = float(row["prev_20_low"]) if pd.notna(row["prev_20_low"]) else c_low

    return {
        "open": round(c_open, 4),
        "high": round(c_high, 4),
        "low": round(c_low, 4),
        "close": round(c_close, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "adx14": round(adx14, 2),
        "rsi14": round(rsi14, 2),
        "atr14": round(atr_raw, 4),
        "prev_20_high": round(prev_20_high, 4),
        "prev_20_low": round(prev_20_low, 4),
        "body": round(float(row["body"]), 4),
        "upper_wick": round(float(row["upper_wick"]), 4),
        "lower_wick": round(float(row["lower_wick"]), 4),
    }


def _trend_dir_from_row(row: pd.Series) -> str:
    ema20 = row["ema20"]
    ema50 = row["ema50"]
    if pd.isna(ema20) or pd.isna(ema50):
        return "FLAT"
    if float(ema20) > float(ema50):
        return "UP"
    if float(ema20) < float(ema50):
        return "DOWN"
    return "FLAT"


@dataclass(frozen=True)
class RiskProfile:
    name: str
    sl_atr_mult: float
    target_rr: float
    move_be_at_1r: bool = False


RISK_PROFILES: dict[str, RiskProfile] = {
    "R_BASE": RiskProfile("R_BASE", sl_atr_mult=1.5, target_rr=2.5, move_be_at_1r=False),
    "R_WIDE_2": RiskProfile("R_WIDE_2", sl_atr_mult=2.0, target_rr=2.0, move_be_at_1r=False),
    "R_WIDE_BE": RiskProfile("R_WIDE_BE", sl_atr_mult=2.0, target_rr=2.5, move_be_at_1r=True),
}

# Gold active London/NY window: 13:00-23:00 Asia/Bangkok (UTC+7) == 06:00-16:00 UTC
GOLD_SESSION_START_UTC = 6
GOLD_SESSION_END_UTC = 16

# Anti-overfitting acceptance gate thresholds
GATE_MIN_PF = 1.25
GATE_MIN_TRADES_TOTAL = 20
GATE_MIN_TRADES_HALF = 8
GATE_MAX_DD_R = 12.0


@dataclass(frozen=True)
class SweepConfig:
    name: str
    archetype: str
    risk: RiskProfile
    lock_1d: bool = False
    lock_4h: bool = False
    session_filter: bool = False
    min_adx: float | None = None


@dataclass
class PreparedSymbolData:
    dataset: SymbolDataset
    n_1h: int
    open_ts: np.ndarray
    close_ts: np.ndarray
    open_ns: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    entry_utc_hours: np.ndarray
    gold_rollover_entry: np.ndarray
    m1h_list: list[dict[str, Any]]
    trend_4h_at_i: list[str]
    trend_1d_at_i: list[str]
    k4_valid: np.ndarray
    eval_start_ns: int


def is_gold_active_session(dt_utc: datetime) -> bool:
    """Allow Gold entries only during London/NY active hours: 06:00-16:00 UTC (13:00-23:00 TH)."""
    return GOLD_SESSION_START_UTC <= dt_utc.hour < GOLD_SESSION_END_UTC


def calculate_profile_levels(
    symbol: str,
    side: str,
    entry: float,
    atr_1h: float,
    risk: RiskProfile,
) -> dict[str, float]:
    """Compute Python-locked SL/TP levels for a given RiskProfile (exact htf_sniper parity for R_BASE)."""
    if risk.sl_atr_mult == hs.SL_ATR_MULT and risk.target_rr == hs.TARGET_RR:
        return hs.calculate_levels(symbol, side, entry, atr_1h, sl_atr_mult=risk.sl_atr_mult)

    min_sl_pct = hs.MIN_SL_PCT_GOLD if hs.is_gold_symbol(symbol) else hs.MIN_SL_PCT_CRYPTO
    min_sl_dist = entry * (min_sl_pct / 100.0)
    raw_sl_dist = max(risk.sl_atr_mult * atr_1h, min_sl_dist)

    entry_r = round(float(entry), 2)
    if side == "UP":
        sl_r = hs._round_outward(entry_r - raw_sl_dist, away_up=False, decimals=2)
        actual_sl_dist = max(entry_r - sl_r, 0.01)
        tp_r = hs._round_outward(entry_r + risk.target_rr * actual_sl_dist, away_up=True, decimals=2)
    else:
        sl_r = hs._round_outward(entry_r + raw_sl_dist, away_up=True, decimals=2)
        actual_sl_dist = max(sl_r - entry_r, 0.01)
        tp_r = hs._round_outward(entry_r - risk.target_rr * actual_sl_dist, away_up=False, decimals=2)

    sl_dist_final = abs(entry_r - sl_r)
    tp_dist_final = abs(tp_r - entry_r)
    return {
        "entry": entry_r,
        "sl": sl_r,
        "tp": tp_r,
        "sl_dist": round(sl_dist_final, 4),
        "sl_pct": round((sl_dist_final / max(entry_r, 1e-9)) * 100.0, 2),
        "tp_pct": round((tp_dist_final / max(entry_r, 1e-9)) * 100.0, 2),
        "rr": round(tp_dist_final / max(sl_dist_final, 1e-9), 2),
    }


def detect_v20_base(
    m1h: dict[str, Any],
    trend_4h: str,
    min_adx: float = hs.MIN_ADX_1H,
) -> tuple[str, str] | None:
    """Exact Stage 1 quant setup from htf_sniper.py (4H EMA trend + ADX>=min_adx + RSI 32..68 + Pullback/BOS)."""
    if trend_4h not in ("UP", "DOWN"):
        return None
    if m1h["adx14"] < min_adx:
        return None
    if not (hs.RSI_MIN_1H <= m1h["rsi14"] <= hs.RSI_MAX_1H):
        return None
    setup = hs._detect_1h_setup(m1h, trend_4h)
    if not setup:
        return None
    return trend_4h, setup


def detect_ema_pullback(
    m1h: dict[str, Any],
    trend_4h: str,
    min_adx: float = hs.MIN_ADX_1H,
) -> tuple[str, str] | None:
    """Pure 1H EMA20/EMA50 pullback setup (excludes BOS), aligned with 4H trend."""
    res = detect_v20_base(m1h, trend_4h, min_adx=min_adx)
    if res is None:
        return None
    side, setup = res
    if not setup.startswith("EMA_PULLBACK"):
        return None
    return side, setup


def detect_impulse_breakout(m1h: dict[str, Any], trend_4h: str) -> str | None:
    """Detect closed 1H IMPULSE_BREAKOUT aligned with 4H trend.

    Rules:
    - body >= 1.5 * ATR_1H
    - candle direction aligned with 4H trend (bullish for UP, bearish for DOWN)
    - opposing rejection wick <= 35% of bar range (upper_wick for UP, lower_wick for DOWN)
    - RSI not extreme (<= 74 for UP, >= 26 for DOWN)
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
        return "UP"

    if trend_4h == "DOWN":
        if m1h["close"] >= m1h["open"]:
            return None
        if m1h["lower_wick"] > IMPULSE_MAX_OPPOSING_WICK_RATIO * bar_range:
            return None
        if m1h["rsi14"] < IMPULSE_RSI_MIN_DOWN:
            return None
        return "DOWN"

    return None


def detect_impulse_unconstrained(m1h: dict[str, Any]) -> str | None:
    """Detect any closed 1H spike >= 1.5*ATR with opposing wick <= 35% range (no 4H/RSI cap)."""
    bar_range = m1h["high"] - m1h["low"]
    if bar_range <= 0.0 or m1h["atr14"] <= 0.0:
        return None
    if m1h["body"] < IMPULSE_BODY_ATR_MULT * m1h["atr14"]:
        return None
    if m1h["close"] > m1h["open"] and m1h["upper_wick"] <= IMPULSE_MAX_OPPOSING_WICK_RATIO * bar_range:
        return "UP"
    if m1h["close"] < m1h["open"] and m1h["lower_wick"] <= IMPULSE_MAX_OPPOSING_WICK_RATIO * bar_range:
        return "DOWN"
    return None


def detect_sweep_reversal(m1h: dict[str, Any]) -> tuple[str, str] | None:
    """Detect 1H liquidity wick sweep beyond prior 20-bar high/low that closes back inside range."""
    bar_range = m1h["high"] - m1h["low"]
    if bar_range <= 0.0:
        return None
    bull_sweep = (
        m1h["low"] < m1h["prev_20_low"]
        and m1h["close"] > m1h["prev_20_low"]
        and m1h["lower_wick"] >= 0.35 * bar_range
    )
    bear_sweep = (
        m1h["high"] > m1h["prev_20_high"]
        and m1h["close"] < m1h["prev_20_high"]
        and m1h["upper_wick"] >= 0.35 * bar_range
    )
    if bull_sweep and bear_sweep:
        return None
    if bull_sweep:
        return "UP", "SWEEP_REVERSAL_UP"
    if bear_sweep:
        return "DOWN", "SWEEP_REVERSAL_DOWN"
    return None


def evaluate_variant_signal(
    variant: str,
    m1h: dict[str, Any],
    trend_4h: str,
    min_adx: float | None = None,
) -> tuple[str, str] | None:
    """Return (trade_side, setup_type) or None for a given strategy archetype."""
    adx_floor = min_adx if min_adx is not None else hs.MIN_ADX_1H

    if variant == "V20_BASE":
        return detect_v20_base(m1h, trend_4h, min_adx=adx_floor)

    if variant == "EMA_PULLBACK":
        return detect_ema_pullback(m1h, trend_4h, min_adx=adx_floor)

    if variant == "V20_PLUS_IMPULSE":
        base = detect_v20_base(m1h, trend_4h, min_adx=adx_floor)
        if base is not None:
            return base
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            return imp_dir, f"IMPULSE_BREAKOUT_{imp_dir}"
        return None

    if variant == "PULLBACK_OR_IMPULSE_FOLLOW":
        pb = detect_ema_pullback(m1h, trend_4h, min_adx=adx_floor)
        if pb is not None:
            return pb
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            return imp_dir, f"IMPULSE_FOLLOW_{imp_dir}"
        return None

    if variant == "IMPULSE_FOLLOW":
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            return imp_dir, f"IMPULSE_FOLLOW_{imp_dir}"
        return None

    if variant in ("IMPULSE_FADE", "IMPULSE_FADE_4H"):
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            fade_side = "DOWN" if imp_dir == "UP" else "UP"
            return fade_side, f"IMPULSE_FADE_{fade_side}"
        return None

    if variant == "IMPULSE_FADE_ANY":
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        imp_dir = detect_impulse_unconstrained(m1h)
        if imp_dir is not None:
            fade_side = "DOWN" if imp_dir == "UP" else "UP"
            return fade_side, f"IMPULSE_FADE_ANY_{fade_side}"
        return None

    if variant == "SWEEP_REVERSAL":
        if min_adx is not None and m1h["adx14"] < min_adx:
            return None
        return detect_sweep_reversal(m1h)

    raise ValueError(f"Unknown variant/archetype: {variant}")


def _series_to_utc_ns(series: pd.Series) -> np.ndarray:
    """Convert a datetime Series to int64 UTC nanoseconds safely across pandas 2.x/3.x."""
    s = pd.to_datetime(series, utc=True)
    return s.dt.as_unit("ns").astype("int64").to_numpy()


def prepare_symbol_data(
    dataset: SymbolDataset,
    df_1h_ind: pd.DataFrame,
    df_4h_ind: pd.DataFrame,
    df_1d_ind: pd.DataFrame | None,
) -> PreparedSymbolData:
    """Pre-align strictly causal 4H/1D trends and execution bar metadata once per symbol."""
    n_1h = len(df_1h_ind)
    is_gold = hs.is_gold_symbol(dataset.symbol)

    open_ts_series = df_1h_ind["open_ts"]
    close_ts_series = df_1h_ind["close_ts"]
    open_ns = _series_to_utc_ns(open_ts_series)
    close_1h_ns = _series_to_utc_ns(close_ts_series)

    close_4h_ns = _series_to_utc_ns(df_4h_ind["close_ts"])
    trends_4h = [_trend_dir_from_row(df_4h_ind.iloc[k]) for k in range(len(df_4h_ind))]

    has_1d = df_1d_ind is not None and not df_1d_ind.empty
    close_1d_ns = _series_to_utc_ns(df_1d_ind["close_ts"]) if has_1d and df_1d_ind is not None else None
    trends_1d = (
        [_trend_dir_from_row(df_1d_ind.iloc[k]) for k in range(len(df_1d_ind))]
        if has_1d and df_1d_ind is not None
        else []
    )

    k4_arr = np.searchsorted(close_4h_ns, close_1h_ns, side="right") - 1
    k4_valid = k4_arr >= (MIN_WARMUP_BARS - 1)
    trend_4h_at_i = [
        trends_4h[int(k4_arr[i])] if k4_valid[i] else "FLAT"
        for i in range(n_1h)
    ]

    if close_1d_ns is not None:
        k1d_arr = np.searchsorted(close_1d_ns, close_1h_ns, side="right") - 1
        trend_1d_at_i = [
            trends_1d[int(k1d_arr[i])] if k1d_arr[i] >= (MIN_WARMUP_BARS - 1) else "UNKNOWN"
            for i in range(n_1h)
        ]
    else:
        trend_1d_at_i = ["UNKNOWN"] * n_1h

    m1h_list = [_bar_metrics_1h(df_1h_ind.iloc[i]) for i in range(n_1h)]

    entry_utc_hours = np.zeros(n_1h, dtype=np.int32)
    gold_rollover_entry = np.zeros(n_1h, dtype=bool)
    for idx in range(n_1h):
        ts_val = pd.Timestamp(open_ts_series.iloc[idx])
        if ts_val.tzinfo is None:
            ts_val = ts_val.tz_localize("UTC")
        py_dt = ts_val.to_pydatetime()
        entry_utc_hours[idx] = py_dt.hour
        if is_gold:
            gold_rollover_entry[idx] = hs.is_gold_rollover(py_dt)

    return PreparedSymbolData(
        dataset=dataset,
        n_1h=n_1h,
        open_ts=open_ts_series.to_numpy(),
        close_ts=close_ts_series.to_numpy(),
        open_ns=open_ns,
        opens=df_1h_ind["open"].to_numpy(dtype=float),
        highs=df_1h_ind["high"].to_numpy(dtype=float),
        lows=df_1h_ind["low"].to_numpy(dtype=float),
        closes=df_1h_ind["close"].to_numpy(dtype=float),
        entry_utc_hours=entry_utc_hours,
        gold_rollover_entry=gold_rollover_entry,
        m1h_list=m1h_list,
        trend_4h_at_i=trend_4h_at_i,
        trend_1d_at_i=trend_1d_at_i,
        k4_valid=k4_valid,
        eval_start_ns=int(dataset.eval_start_utc.value),
    )


def simulate_config(
    prep: PreparedSymbolData,
    cfg: SweepConfig,
) -> tuple[list[Trade], int]:
    """Run strict zero-lookahead walk-forward simulation for one symbol and SweepConfig."""
    symbol = prep.dataset.symbol
    is_gold = hs.is_gold_symbol(symbol)
    half_fee = get_round_trip_friction(symbol) / 2.0
    cooldown_ns = int(pd.Timedelta(hours=hs.COOLDOWN_HOURS).value)

    n_1h = prep.n_1h
    opens = prep.opens
    highs = prep.highs
    lows = prep.lows
    closes = prep.closes
    open_ns = prep.open_ns
    open_ts = prep.open_ts
    close_ts = prep.close_ts
    entry_utc_hours = prep.entry_utc_hours
    gold_rollover_entry = prep.gold_rollover_entry
    m1h_list = prep.m1h_list
    trend_4h_at_i = prep.trend_4h_at_i
    trend_1d_at_i = prep.trend_1d_at_i
    k4_valid = prep.k4_valid
    eval_start_ns = prep.eval_start_ns

    needs_4h_base = cfg.archetype not in ("IMPULSE_FADE_ANY", "SWEEP_REVERSAL")

    trades: list[Trade] = []
    open_at_eof = 0
    cooldown_until_ns: int = -1

    # Bar i is the closed signal bar; entry is ALWAYS bar i+1 Open.
    i = MIN_WARMUP_BARS - 1
    while i < n_1h - 1:
        if open_ns[i] < eval_start_ns:
            i += 1
            continue

        entry_idx = i + 1
        # Enforce 4-hour cooldown after previous trade exit
        if cooldown_until_ns > 0 and open_ns[entry_idx] < cooldown_until_ns:
            i += 1
            continue

        # Gold rollover veto (04:00-06:00 TH) checked at execution timestamp (bar i+1 open)
        if is_gold and gold_rollover_entry[entry_idx]:
            i += 1
            continue

        # Optional Gold London/NY session filter (06:00-16:00 UTC == 13:00-23:00 TH)
        if cfg.session_filter and is_gold:
            h_utc = int(entry_utc_hours[entry_idx])
            if not (GOLD_SESSION_START_UTC <= h_utc < GOLD_SESSION_END_UTC):
                i += 1
                continue

        if not k4_valid[i]:
            i += 1
            continue

        trend_4h = trend_4h_at_i[i]
        if needs_4h_base and trend_4h not in ("UP", "DOWN"):
            i += 1
            continue

        m1h = m1h_list[i]
        sig = evaluate_variant_signal(cfg.archetype, m1h, trend_4h, min_adx=cfg.min_adx)
        if sig is None:
            i += 1
            continue

        side, setup_type = sig

        # Optional 4H alignment lock (for reversal setups like SWEEP_REVERSAL)
        if cfg.lock_4h and trend_4h != side:
            i += 1
            continue

        # Strictly causal 1D trend alignment (eliminates COUNTER_1D trades when lock_1d=True)
        trend_1d = trend_1d_at_i[i]
        alignment_1d = "UNKNOWN"
        if trend_1d in ("UP", "DOWN"):
            alignment_1d = "ALIGNED" if trend_1d == side else "COUNTER_1D"
        if cfg.lock_1d and trend_1d != side:
            i += 1
            continue

        # Entry at next bar (i+1) Open; levels anchored to entry_raw using closed bar i ATR_1H
        entry_raw = float(opens[entry_idx])
        levels = calculate_profile_levels(symbol, side, entry_raw, m1h["atr14"], cfg.risk)
        sl = float(levels["sl"])
        tp = float(levels["tp"])
        sl_dist = max(abs(entry_raw - sl), 1e-9)

        # Break-even stop level covers round-trip friction (exit_eff == entry_eff => 0.00 R)
        if side == "UP":
            be_sl = entry_raw * (1.0 + half_fee) / (1.0 - half_fee)
        else:
            be_sl = entry_raw * (1.0 - half_fee) / (1.0 + half_fee)
        be_active = False

        # Simulate intrabar execution starting on entry bar (j = i+1)
        exit_idx: int | None = None
        exit_raw = 0.0
        outcome = ""
        both_touched = False
        gap_sl = False

        for j in range(entry_idx, n_1h):
            o_j = opens[j]
            h_j = highs[j]
            l_j = lows[j]
            c_j = closes[j]

            # 1) Check exits during bar j using current active SL (causal: BE cannot activate mid-bar)
            if side == "UP":
                if j > entry_idx and o_j <= sl:
                    exit_idx = j
                    exit_raw = o_j
                    outcome = "BE" if be_active else "SL"
                    gap_sl = True
                    break
                sl_hit = l_j <= sl
                tp_hit = h_j >= tp
                if sl_hit and tp_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "BE" if be_active else "SL"
                    both_touched = True
                    break
                if sl_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "BE" if be_active else "SL"
                    break
                if tp_hit:
                    exit_idx = j
                    exit_raw = tp
                    outcome = "TP"
                    break

                # 2) Strictly causal BE trigger: only after bar j closes >= +1.0 R -> active from bar j+1
                if cfg.risk.move_be_at_1r and not be_active and c_j >= (entry_raw + sl_dist):
                    sl = max(sl, be_sl)
                    be_active = True
            else:
                if j > entry_idx and o_j >= sl:
                    exit_idx = j
                    exit_raw = o_j
                    outcome = "BE" if be_active else "SL"
                    gap_sl = True
                    break
                sl_hit = h_j >= sl
                tp_hit = l_j <= tp
                if sl_hit and tp_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "BE" if be_active else "SL"
                    both_touched = True
                    break
                if sl_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "BE" if be_active else "SL"
                    break
                if tp_hit:
                    exit_idx = j
                    exit_raw = tp
                    outcome = "TP"
                    break

                # 2) Strictly causal BE trigger: only after bar j closes >= +1.0 R -> active from bar j+1
                if cfg.risk.move_be_at_1r and not be_active and c_j <= (entry_raw - sl_dist):
                    sl = min(sl, be_sl)
                    be_active = True

        if exit_idx is None:
            open_at_eof += 1
            break

        # Apply pessimistic round-trip friction (spread + fees + slippage)
        if side == "UP":
            entry_eff = entry_raw * (1.0 + half_fee)
            exit_eff = exit_raw * (1.0 - half_fee)
            pnl_r = (exit_eff - entry_eff) / sl_dist
        else:
            entry_eff = entry_raw * (1.0 - half_fee)
            exit_eff = exit_raw * (1.0 + half_fee)
            pnl_r = (entry_eff - exit_eff) / sl_dist

        entry_open_ts = pd.Timestamp(open_ts[entry_idx])
        if entry_open_ts.tzinfo is None:
            entry_open_ts = entry_open_ts.tz_localize("UTC")
        exit_ts_val = pd.Timestamp(close_ts[exit_idx])
        if exit_ts_val.tzinfo is None:
            exit_ts_val = exit_ts_val.tz_localize("UTC")
        signal_ts_val = pd.Timestamp(close_ts[i])
        if signal_ts_val.tzinfo is None:
            signal_ts_val = signal_ts_val.tz_localize("UTC")

        trades.append(
            Trade(
                symbol=symbol,
                variant=cfg.name,
                side=side,
                setup_type=setup_type,
                alignment_1d=alignment_1d,
                signal_ts=signal_ts_val,
                entry_ts=entry_open_ts,
                exit_ts=exit_ts_val,
                entry_raw=entry_raw,
                exit_raw=exit_raw,
                sl=float(levels["sl"]),
                tp=tp,
                sl_dist=sl_dist,
                outcome=outcome,
                pnl_r=pnl_r,
                bars_held=(exit_idx - entry_idx + 1),
                both_touched=both_touched,
                gap_sl=gap_sl,
            )
        )

        # Max 1 open trade at a time + 4h cooldown after exit
        cooldown_until_ns = int(exit_ts_val.value) + cooldown_ns
        i = exit_idx

    return trades, open_at_eof


def simulate_variant(
    dataset: SymbolDataset,
    df_1h_ind: pd.DataFrame,
    df_4h_ind: pd.DataFrame,
    df_1d_ind: pd.DataFrame | None,
    variant: str,
) -> tuple[list[Trade], int]:
    """Compatibility wrapper running a baseline R_BASE variant through simulate_config."""
    prep = prepare_symbol_data(dataset, df_1h_ind, df_4h_ind, df_1d_ind)
    cfg = SweepConfig(name=variant, archetype=variant, risk=RISK_PROFILES["R_BASE"])
    return simulate_config(prep, cfg)


def compute_metrics(trades: list[Trade]) -> dict[str, Any]:
    """Compute standard quant performance metrics in R-multiples."""
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "net_r": 0.0,
            "pf": 0.0,
            "max_dd": 0.0,
            "expectancy": 0.0,
            "collisions": 0,
            "gap_sls": 0,
            "be_exits": 0,
        }

    # Sort chronologically by exit timestamp for accurate equity curve & Max DD
    ordered = sorted(trades, key=lambda t: (t.exit_ts, t.entry_ts))
    rs = np.array([t.pnl_r for t in ordered], dtype=float)
    wins = rs[rs > 1e-6]
    losses = rs[rs < -1e-6]

    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    if gross_loss > 0.0:
        pf = gross_win / gross_loss
    else:
        pf = math.inf if gross_win > 0.0 else 0.0

    cum = np.concatenate([[0.0], np.cumsum(rs)])
    peaks = np.maximum.accumulate(cum)
    drawdowns = peaks - cum
    max_dd = float(drawdowns.max()) if len(drawdowns) else 0.0

    net_r = float(rs.sum())
    return {
        "trades": n,
        "win_rate": (len(wins) / n) * 100.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "net_r": net_r,
        "pf": pf,
        "max_dd": max_dd,
        "expectancy": net_r / n,
        "collisions": sum(1 for t in ordered if t.both_touched),
        "gap_sls": sum(1 for t in ordered if t.gap_sl),
        "be_exits": sum(1 for t in ordered if t.outcome == "BE"),
    }


def _fmt_pf(pf: float) -> str:
    if math.isinf(pf):
        return "INF"
    return f"{pf:.2f}"


def format_metrics_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    header = (
        "| Variant | Trades | Win Rate % | Avg Win (R) | Avg Loss (R) | "
        "Net Profit (R) | Profit Factor | Max DD (R) | Expectancy (R/trade) |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for label, m in rows:
        lines.append(
            f"| {label} | {m['trades']} | {m['win_rate']:.1f}% | "
            f"{m['avg_win']:+.2f} | {m['avg_loss']:+.2f} | {m['net_r']:+.2f} | "
            f"{_fmt_pf(m['pf'])} | {m['max_dd']:.2f} | {m['expectancy']:+.3f} |"
        )
    return "\n".join(lines)


def format_split_table(rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    header = (
        "| Variant | H1 Trades | H1 WR % | H1 Net (R) | H1 Exp (R) | "
        "H2 Trades | H2 WR % | H2 Net (R) | H2 Exp (R) | Stability |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    lines = [header, sep]
    for label, m1, m2 in rows:
        if m1["trades"] == 0 or m2["trades"] == 0:
            stab = "LOW_SAMPLE"
        elif m1["net_r"] > 0 and m2["net_r"] > 0:
            stab = "BOTH_POS"
        elif m1["net_r"] <= 0 and m2["net_r"] <= 0:
            stab = "BOTH_NEG"
        else:
            stab = "REGIME_FLIP"
        lines.append(
            f"| {label} | {m1['trades']} | {m1['win_rate']:.1f}% | {m1['net_r']:+.2f} | {m1['expectancy']:+.3f} | "
            f"{m2['trades']} | {m2['win_rate']:.1f}% | {m2['net_r']:+.2f} | {m2['expectancy']:+.3f} | {stab} |"
        )
    return "\n".join(lines)


def evaluate_acceptance_gate(
    full_m: dict[str, Any],
    h1_m: dict[str, Any],
    h2_m: dict[str, Any],
) -> tuple[bool, str, list[str]]:
    """Strict 4-gate anti-overfitting check: BOTH_POS, PF>=1.25, Trades>=20 (>=8/half), Max DD<=12R."""
    both_pos = (h1_m["trades"] > 0 and h2_m["trades"] > 0 and h1_m["net_r"] > 0.0 and h2_m["net_r"] > 0.0)
    if h1_m["trades"] == 0 or h2_m["trades"] == 0:
        stability = "LOW_SAMPLE"
    elif h1_m["net_r"] > 0.0 and h2_m["net_r"] > 0.0:
        stability = "BOTH_POS"
    elif h1_m["net_r"] <= 0.0 and h2_m["net_r"] <= 0.0:
        stability = "BOTH_NEG"
    else:
        stability = "REGIME_FLIP"

    fails: list[str] = []
    if not both_pos:
        fails.append(stability)
    if full_m["pf"] < GATE_MIN_PF:
        fails.append(f"PF<{GATE_MIN_PF:.2f}")
    if full_m["trades"] < GATE_MIN_TRADES_TOTAL or h1_m["trades"] < GATE_MIN_TRADES_HALF or h2_m["trades"] < GATE_MIN_TRADES_HALF:
        fails.append("N<20/8")
    if full_m["max_dd"] > GATE_MAX_DD_R:
        fails.append(f"DD>{GATE_MAX_DD_R:.0f}R")

    return (len(fails) == 0), stability, fails


def build_sweep_configs(symbol: str) -> list[SweepConfig]:
    """Build targeted, economically grounded hypothesis configs per symbol (no blind grid search)."""
    risks = list(RISK_PROFILES.values())
    configs: list[SweepConfig] = []

    def add(
        archetype: str,
        filter_tag: str,
        *,
        lock_1d: bool = False,
        lock_4h: bool = False,
        session_filter: bool = False,
        min_adx: float | None = None,
    ) -> None:
        for r in risks:
            name = f"{archetype} :: {filter_tag} :: {r.name}"
            configs.append(
                SweepConfig(
                    name=name,
                    archetype=archetype,
                    risk=r,
                    lock_1d=lock_1d,
                    lock_4h=lock_4h,
                    session_filter=session_filter,
                    min_adx=min_adx,
                )
            )

    if hs.is_gold_symbol(symbol):
        # 1. Baseline & isolated filter ablations on V20_BASE
        add("V20_BASE", "NONE")
        add("V20_BASE", "1D_LOCK", lock_1d=True)
        add("V20_BASE", "SESSION", session_filter=True)
        add("V20_BASE", "ADX25", min_adx=25.0)
        add("V20_BASE", "1D+SESSION", lock_1d=True, session_filter=True)
        add("V20_BASE", "1D+SESSION+ADX25", lock_1d=True, session_filter=True, min_adx=25.0)

        # 2. Pure EMA_PULLBACK (drops losing BOS) with 1D & London/NY session upgrades
        add("EMA_PULLBACK", "1D_LOCK", lock_1d=True)
        add("EMA_PULLBACK", "SESSION", session_filter=True)
        add("EMA_PULLBACK", "1D+SESSION", lock_1d=True, session_filter=True)
        add("EMA_PULLBACK", "1D+SESSION+ADX25", lock_1d=True, session_filter=True, min_adx=25.0)

        # 3. IMPULSE_FOLLOW (showed +3.28R raw on Gold) with 1D & session upgrades
        add("IMPULSE_FOLLOW", "NONE")
        add("IMPULSE_FOLLOW", "1D_LOCK", lock_1d=True)
        add("IMPULSE_FOLLOW", "SESSION", session_filter=True)
        add("IMPULSE_FOLLOW", "1D+SESSION", lock_1d=True, session_filter=True)
        add("IMPULSE_FOLLOW", "1D+SESSION+ADX25", lock_1d=True, session_filter=True, min_adx=25.0)

        # 4. Combined PULLBACK_OR_IMPULSE_FOLLOW
        add("PULLBACK_OR_IMPULSE_FOLLOW", "1D+SESSION", lock_1d=True, session_filter=True)
        add("PULLBACK_OR_IMPULSE_FOLLOW", "1D+SESSION+ADX25", lock_1d=True, session_filter=True, min_adx=25.0)
    else:
        # 1. Baseline & isolated filter ablations on V20_BASE
        add("V20_BASE", "NONE")
        add("V20_BASE", "1D_LOCK", lock_1d=True)
        add("V20_BASE", "ADX25", min_adx=25.0)
        add("V20_BASE", "1D+ADX25", lock_1d=True, min_adx=25.0)

        # 2. Pure EMA_PULLBACK (drops losing BOS)
        add("EMA_PULLBACK", "NONE")
        add("EMA_PULLBACK", "1D_LOCK", lock_1d=True)
        add("EMA_PULLBACK", "1D+ADX25", lock_1d=True, min_adx=25.0)

        # 3. IMPULSE_FADE: 4H-aligned spike fade & unconstrained spike fade
        add("IMPULSE_FADE_4H", "NONE")
        add("IMPULSE_FADE_4H", "1D_LOCK", lock_1d=True)
        add("IMPULSE_FADE_4H", "ADX25", min_adx=25.0)
        add("IMPULSE_FADE_ANY", "NONE")
        add("IMPULSE_FADE_ANY", "1D_LOCK", lock_1d=True)
        add("IMPULSE_FADE_ANY", "ADX25", min_adx=25.0)

        # 4. SWEEP_REVERSAL: 1H liquidity sweep beyond 20-bar H/L closing back inside range
        add("SWEEP_REVERSAL", "NONE")
        add("SWEEP_REVERSAL", "1D_LOCK", lock_1d=True)
        add("SWEEP_REVERSAL", "4H_LOCK", lock_4h=True)
        add("SWEEP_REVERSAL", "1D+4H_LOCK", lock_1d=True, lock_4h=True)
        add("SWEEP_REVERSAL", "ADX25", min_adx=25.0)

    return configs


def format_sweep_top_table(records: list[dict[str, Any]], top_n: int = 10) -> str:
    header = (
        "| Config | Trades (H1/H2) | WR % | PF | Net R (H1 / H2) | Max DD | Exp | Gate PASS? |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    lines = [header, sep]
    for rec in records[:top_n]:
        m = rec["full"]
        m1 = rec["h1"]
        m2 = rec["h2"]
        gate_str = "PASS" if rec["gate_pass"] else f"NO ({', '.join(rec['fails'])})"
        lines.append(
            f"| {rec['cfg'].name} | {m['trades']} ({m1['trades']}/{m2['trades']}) | "
            f"{m['win_rate']:.1f}% | {_fmt_pf(m['pf'])} | "
            f"{m['net_r']:+.2f} ({m1['net_r']:+.2f} / {m2['net_r']:+.2f}) | "
            f"{m['max_dd']:.2f}R | {m['expectancy']:+.3f} | {gate_str} |"
        )
    return "\n".join(lines)


def run_diagnostic_sweep(symbols: list[str], days: int) -> dict[str, list[dict[str, Any]]]:
    """Run targeted H1/H2 Walk-Forward Diagnostic Sweep with strict 4-gate acceptance filter."""
    print("=" * 108)
    print(f"V20 HTF SNIPER H1/H2 WALK-FORWARD DIAGNOSTIC SWEEP (target window: {days}d)")
    print("=" * 108)
    print(
        "Execution Rules: Closed 1H bar i signal (causal 4H/1D close_ts <= 1H close_ts) | Entry = bar i+1 Open | "
        "SL/TP collision = SL first | Causal BE (bar t closes >= +1.0R -> BE active bar t+1) | Max 1 open/symbol | "
        "4h cooldown | Gold rollover 04:00-06:00 TH blocked | Friction: BTC 0.10% RT, XAU 0.05% RT"
    )
    print(
        f"Acceptance Gate (ALL 4 required): BOTH_POS (H1>0 & H2>0) | PF >= {GATE_MIN_PF:.2f} | "
        f"Trades >= {GATE_MIN_TRADES_TOTAL} (>= {GATE_MIN_TRADES_HALF}/half) | Max DD <= {GATE_MAX_DD_R:.1f}R"
    )
    print()

    all_ranked: dict[str, list[dict[str, Any]]] = {}

    for sym in symbols:
        ds = fetch_symbol_dataset(sym, days)
        mid_ts = ds.eval_start_utc + (ds.eval_end_utc - ds.eval_start_utc) / 2
        eval_1h_bars = int((ds.df_1h["open_ts"] >= ds.eval_start_utc).sum())
        actual_days = (ds.eval_end_utc - ds.eval_start_utc).total_seconds() / 86400.0
        print(
            f"[DATA] {sym} ({ds.source}): "
            f"eval {ds.eval_start_utc.strftime('%Y-%m-%d %H:%M UTC')} -> "
            f"{ds.eval_end_utc.strftime('%Y-%m-%d %H:%M UTC')} ({actual_days:.1f}d, {eval_1h_bars} 1H bars) | "
            f"fetched 1H={len(ds.df_1h)}, 4H={len(ds.df_4h)}, 1D={len(ds.df_1d) if ds.df_1d is not None else 0} | "
            f"H1/H2 split={mid_ts.strftime('%Y-%m-%d %H:%M UTC')}"
        )
        for note in ds.notes:
            print(f"       Note: {note}")

        df_1h_ind = precompute_indicators(ds.df_1h)
        df_4h_ind = precompute_indicators(ds.df_4h)
        df_1d_ind = (
            precompute_indicators(ds.df_1d)
            if ds.df_1d is not None and len(ds.df_1d) >= MIN_WARMUP_BARS
            else None
        )
        prep = prepare_symbol_data(ds, df_1h_ind, df_4h_ind, df_1d_ind)

        configs = build_sweep_configs(sym)
        records: list[dict[str, Any]] = []
        for cfg in configs:
            trades, open_eof = simulate_config(prep, cfg)
            h1_trades = [t for t in trades if t.entry_ts < mid_ts]
            h2_trades = [t for t in trades if t.entry_ts >= mid_ts]
            full_m = compute_metrics(trades)
            h1_m = compute_metrics(h1_trades)
            h2_m = compute_metrics(h2_trades)
            gate_pass, stability, fails = evaluate_acceptance_gate(full_m, h1_m, h2_m)
            records.append(
                {
                    "cfg": cfg,
                    "full": full_m,
                    "h1": h1_m,
                    "h2": h2_m,
                    "gate_pass": gate_pass,
                    "stability": stability,
                    "fails": fails,
                    "open_eof": open_eof,
                }
            )

        def rank_key(rec: dict[str, Any]) -> tuple[Any, ...]:
            m, m1, m2 = rec["full"], rec["h1"], rec["h2"]
            enough_n = (
                m["trades"] >= GATE_MIN_TRADES_TOTAL
                and m1["trades"] >= GATE_MIN_TRADES_HALF
                and m2["trades"] >= GATE_MIN_TRADES_HALF
            )
            both_pos = rec["stability"] == "BOTH_POS"
            pf_val = min(m["pf"], 99.0)
            min_half_exp = min(m1["expectancy"], m2["expectancy"]) if both_pos else -999.0
            return (
                1 if rec["gate_pass"] else 0,
                1 if (both_pos and enough_n) else 0,
                1 if both_pos else 0,
                1 if enough_n else 0,
                round(min_half_exp, 4),
                round(m["net_r"], 4),
                round(pf_val, 4),
            )

        records.sort(key=rank_key, reverse=True)
        all_ranked[sym] = records

        passed = [r for r in records if r["gate_pass"]]
        both_pos_any = [r for r in records if r["stability"] == "BOTH_POS"]

        print()
        print(f"### {sym} Diagnostic Sweep Top 10 (evaluated {len(records)} targeted configs)")
        if passed:
            print(f"GATE SUMMARY ({sym}): {len(passed)}/{len(records)} config(s) PASSED all 4 anti-overfitting gates.")
        else:
            print(
                f"GATE SUMMARY ({sym}): 0/{len(records)} configs passed all 4 anti-overfitting gates "
                f"({len(both_pos_any)} achieved BOTH_POS stability)."
            )
        print(format_sweep_top_table(records, top_n=10))

        # Isolated V20_BASE filter & geometry ablation view (R_BASE vs R_WIDE_2 vs R_WIDE_BE)
        print(f"\n**{sym} Filter & Geometry Ablation on `V20_BASE`**")
        ablation_recs = [r for r in records if r["cfg"].archetype == "V20_BASE"]
        ablation_recs.sort(key=lambda r: r["cfg"].name)
        print(format_sweep_top_table(ablation_recs, top_n=len(ablation_recs)))
        print()

    return all_ranked


def run_backtest(symbols: list[str], days: int) -> dict[str, Any]:
    datasets: dict[str, SymbolDataset] = {}
    all_trades: dict[str, dict[str, list[Trade]]] = {v: {} for v in VARIANTS}
    open_eof_counts: dict[str, dict[str, int]] = {v: {} for v in VARIANTS}
    midpoints: dict[str, pd.Timestamp] = {}

    print("=" * 96)
    print(f"V20 HTF SNIPER ZERO-LOOKAHEAD STAGE 1 & IMPULSE BACKTESTER (target window: {days}d)")
    print("=" * 96)
    print(
        "Execution Rules: Signal on closed 1H bar i (causal 4H/1D close_ts <= 1H close_ts) | "
        "Entry = bar i+1 Open | SL/TP collision = SL first | Max 1 open/symbol | 4h cooldown after exit | "
        "Gold rollover 04:00-06:00 TH blocked | Friction: BTC 0.10% RT, XAU 0.05% RT"
    )
    print()

    for sym in symbols:
        ds = fetch_symbol_dataset(sym, days)
        datasets[sym] = ds
        mid_ts = ds.eval_start_utc + (ds.eval_end_utc - ds.eval_start_utc) / 2
        midpoints[sym] = mid_ts
        eval_1h_bars = int((ds.df_1h["open_ts"] >= ds.eval_start_utc).sum())
        actual_days = (ds.eval_end_utc - ds.eval_start_utc).total_seconds() / 86400.0
        print(
            f"[DATA] {sym} ({ds.source}): "
            f"eval {ds.eval_start_utc.strftime('%Y-%m-%d %H:%M UTC')} -> "
            f"{ds.eval_end_utc.strftime('%Y-%m-%d %H:%M UTC')} ({actual_days:.1f}d, {eval_1h_bars} 1H bars) | "
            f"total fetched 1H={len(ds.df_1h)}, 4H={len(ds.df_4h)}, 1D={len(ds.df_1d) if ds.df_1d is not None else 0} | "
            f"split mid={mid_ts.strftime('%Y-%m-%d %H:%M UTC')}"
        )
        for note in ds.notes:
            print(f"       Note: {note}")

        df_1h_ind = precompute_indicators(ds.df_1h)
        df_4h_ind = precompute_indicators(ds.df_4h)
        df_1d_ind = precompute_indicators(ds.df_1d) if ds.df_1d is not None and len(ds.df_1d) >= MIN_WARMUP_BARS else None
        prep = prepare_symbol_data(ds, df_1h_ind, df_4h_ind, df_1d_ind)

        for variant in VARIANTS:
            cfg = SweepConfig(name=variant, archetype=variant, risk=RISK_PROFILES["R_BASE"])
            trades, open_eof = simulate_config(prep, cfg)
            all_trades[variant][sym] = trades
            open_eof_counts[variant][sym] = open_eof

    print()
    for sym in symbols:
        print(f"### {sym} ({datasets[sym].eval_start_utc.strftime('%Y-%m-%d')} to {datasets[sym].eval_end_utc.strftime('%Y-%m-%d')})")
        rows = [(v, compute_metrics(all_trades[v][sym])) for v in VARIANTS]
        print(format_metrics_table(rows))
        diag_parts = []
        for v, m in rows:
            eof = open_eof_counts[v][sym]
            if m["collisions"] or m["gap_sls"] or eof:
                diag_parts.append(f"{v}: collisions={m['collisions']}, gap_SL={m['gap_sls']}, open_at_EOF={eof}")
        if diag_parts:
            print("Diagnostics: " + " | ".join(diag_parts))
        print()

    if len(symbols) > 1:
        print(f"### COMBINED ({' + '.join(symbols)})")
        comb_rows = []
        for v in VARIANTS:
            merged = [t for sym in symbols for t in all_trades[v][sym]]
            comb_rows.append((v, compute_metrics(merged)))
        print(format_metrics_table(comb_rows))
        print()

    # Walk-Forward Stability Check: First-Half (H1) vs Second-Half (H2)
    print("### First-Half (H1) vs Second-Half (H2) Stability Check")
    for sym in symbols:
        mid_ts = midpoints[sym]
        split_rows = []
        for v in VARIANTS:
            tr = all_trades[v][sym]
            h1 = [t for t in tr if t.entry_ts < mid_ts]
            h2 = [t for t in tr if t.entry_ts >= mid_ts]
            split_rows.append((v, compute_metrics(h1), compute_metrics(h2)))
        print(f"\n**{sym}** (split @ `{mid_ts.strftime('%Y-%m-%d %H:%M UTC')}`)")
        print(format_split_table(split_rows))

    if len(symbols) > 1:
        comb_split_rows = []
        for v in VARIANTS:
            h1 = [t for sym in symbols for t in all_trades[v][sym] if t.entry_ts < midpoints[sym]]
            h2 = [t for sym in symbols for t in all_trades[v][sym] if t.entry_ts >= midpoints[sym]]
            comb_split_rows.append((v, compute_metrics(h1), compute_metrics(h2)))
        print(f"\n**COMBINED ({' + '.join(symbols)})**")
        print(format_split_table(comb_split_rows))

    # Setup composition breakdown for V20_BASE & V20_PLUS_IMPULSE
    print("\n### Setup Breakdown (Closed Trades)")
    print("| Symbol | Variant | Setup Type | Trades | Win Rate % | Net Profit (R) | Expectancy (R/trade) |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for sym in symbols:
        for v in ("V20_BASE", "V20_PLUS_IMPULSE"):
            by_setup: dict[str, list[Trade]] = {}
            for t in all_trades[v][sym]:
                key = t.setup_type.rsplit("_", 1)[0]  # Group UP/DOWN of same setup family
                by_setup.setdefault(key, []).append(t)
            for setup_key in sorted(by_setup):
                m = compute_metrics(by_setup[setup_key])
                print(
                    f"| {sym} | {v} | {setup_key} | {m['trades']} | {m['win_rate']:.1f}% | "
                    f"{m['net_r']:+.2f} | {m['expectancy']:+.3f} |"
                )

    return {"datasets": datasets, "trades": all_trades, "open_at_eof": open_eof_counts}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-lookahead historical backtester for V20 HTF Sniper Stage 1 & Impulse setups",
    )
    parser.add_argument("--days", type=int, default=180, help="Historical lookback window in days (default: 180)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["XAUUSD", "BTCUSDT"],
        help="Target symbols to backtest (default: XAUUSD BTCUSDT)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run strict H1/H2 walk-forward diagnostic sweep across targeted filters, archetypes & SL/TP geometries",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    clean_syms: list[str] = []
    for token in args.symbols:
        for part in str(token).replace(",", " ").split():
            s = part.strip().upper()
            if s and s not in clean_syms:
                clean_syms.append(s)
    syms = clean_syms or ["XAUUSD", "BTCUSDT"]
    days = max(1, int(args.days))
    if args.sweep:
        run_diagnostic_sweep(syms, days=days)
    else:
        run_backtest(syms, days=days)


if __name__ == "__main__":
    main()
