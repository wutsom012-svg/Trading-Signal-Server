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
    # 80 calendar days (~56 trading days) ensures 1D EMA50 and 4H EMA50 are warmed up cleanly
    warmup_days = 80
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


def detect_v20_base(m1h: dict[str, Any], trend_4h: str) -> tuple[str, str] | None:
    """Exact Stage 1 quant setup from htf_sniper.py (4H EMA trend + ADX>=20 + RSI 32..68 + Pullback/BOS)."""
    if trend_4h not in ("UP", "DOWN"):
        return None
    if m1h["adx14"] < hs.MIN_ADX_1H:
        return None
    if not (hs.RSI_MIN_1H <= m1h["rsi14"] <= hs.RSI_MAX_1H):
        return None
    setup = hs._detect_1h_setup(m1h, trend_4h)
    if not setup:
        return None
    return trend_4h, setup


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


def evaluate_variant_signal(
    variant: str,
    m1h: dict[str, Any],
    trend_4h: str,
) -> tuple[str, str] | None:
    """Return (trade_side, setup_type) or None for a given strategy variant."""
    if variant == "V20_BASE":
        return detect_v20_base(m1h, trend_4h)

    if variant == "V20_PLUS_IMPULSE":
        base = detect_v20_base(m1h, trend_4h)
        if base is not None:
            return base
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            return imp_dir, f"IMPULSE_BREAKOUT_{imp_dir}"
        return None

    if variant == "IMPULSE_FOLLOW":
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            return imp_dir, f"IMPULSE_FOLLOW_{imp_dir}"
        return None

    if variant == "IMPULSE_FADE":
        imp_dir = detect_impulse_breakout(m1h, trend_4h)
        if imp_dir is not None:
            fade_side = "DOWN" if imp_dir == "UP" else "UP"
            return fade_side, f"IMPULSE_FADE_{fade_side}"
        return None

    raise ValueError(f"Unknown variant: {variant}")


def simulate_variant(
    dataset: SymbolDataset,
    df_1h_ind: pd.DataFrame,
    df_4h_ind: pd.DataFrame,
    df_1d_ind: pd.DataFrame | None,
    variant: str,
) -> tuple[list[Trade], int]:
    """Run strict zero-lookahead walk-forward simulation for one symbol and variant."""
    symbol = dataset.symbol
    is_gold = hs.is_gold_symbol(symbol)
    half_fee = get_round_trip_friction(symbol) / 2.0
    cooldown_delta = pd.Timedelta(hours=hs.COOLDOWN_HOURS)

    close_1h_ns = df_1h_ind["close_ts"].astype("int64").to_numpy()
    open_1h_ts = df_1h_ind["open_ts"].to_numpy()
    close_1h_ts = df_1h_ind["close_ts"].to_numpy()
    opens = df_1h_ind["open"].to_numpy(dtype=float)
    highs = df_1h_ind["high"].to_numpy(dtype=float)
    lows = df_1h_ind["low"].to_numpy(dtype=float)

    close_4h_ns = df_4h_ind["close_ts"].astype("int64").to_numpy()
    close_1d_ns = (
        df_1d_ind["close_ts"].astype("int64").to_numpy()
        if df_1d_ind is not None and not df_1d_ind.empty
        else None
    )

    eval_start_ns = int(dataset.eval_start_utc.value)
    n_1h = len(df_1h_ind)

    trades: list[Trade] = []
    open_at_eof = 0
    cooldown_until_ns: int = -1

    # Bar i is the closed signal bar; entry is ALWAYS bar i+1 Open.
    i = MIN_WARMUP_BARS - 1
    while i < n_1h - 1:
        # Only evaluate signals inside the requested backtest window
        if int(df_1h_ind["open_ts"].iloc[i].value) < eval_start_ns:
            i += 1
            continue

        entry_idx = i + 1
        entry_open_ts = pd.Timestamp(open_1h_ts[entry_idx])
        if entry_open_ts.tzinfo is None:
            entry_open_ts = entry_open_ts.tz_localize("UTC")

        # Enforce 4-hour cooldown after previous trade exit
        if cooldown_until_ns > 0 and int(entry_open_ts.value) < cooldown_until_ns:
            i += 1
            continue

        # Gold rollover veto (04:00-06:00 TH) checked at execution timestamp (bar i+1 open)
        if is_gold and hs.is_gold_rollover(entry_open_ts.to_pydatetime()):
            i += 1
            continue

        # Strictly causal 4H pointer: latest 4H bar whose close_ts <= bar i close_ts
        k4 = int(np.searchsorted(close_4h_ns, close_1h_ns[i], side="right")) - 1
        if k4 < MIN_WARMUP_BARS - 1:
            i += 1
            continue

        trend_4h = _trend_dir_from_row(df_4h_ind.iloc[k4])
        if trend_4h not in ("UP", "DOWN"):
            i += 1
            continue

        m1h = _bar_metrics_1h(df_1h_ind.iloc[i])
        sig = evaluate_variant_signal(variant, m1h, trend_4h)
        if sig is None:
            i += 1
            continue

        side, setup_type = sig

        # Optional 1D alignment tag (strictly causal: 1D close_ts <= bar i close_ts)
        alignment_1d = "UNKNOWN"
        if close_1d_ns is not None and df_1d_ind is not None:
            k1d = int(np.searchsorted(close_1d_ns, close_1h_ns[i], side="right")) - 1
            if k1d >= MIN_WARMUP_BARS - 1:
                t1d = _trend_dir_from_row(df_1d_ind.iloc[k1d])
                if t1d in ("UP", "DOWN"):
                    alignment_1d = "ALIGNED" if t1d == side else "COUNTER_1D"

        # Entry at next bar (i+1) Open; levels anchored to entry_raw using closed bar i ATR_1H
        entry_raw = float(opens[entry_idx])
        levels = hs.calculate_levels(symbol, side, entry_raw, m1h["atr14"])
        sl = float(levels["sl"])
        tp = float(levels["tp"])
        sl_dist = max(abs(entry_raw - sl), 1e-9)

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

            if side == "UP":
                if j > entry_idx and o_j <= sl:
                    exit_idx = j
                    exit_raw = o_j
                    outcome = "SL"
                    gap_sl = True
                    break
                sl_hit = l_j <= sl
                tp_hit = h_j >= tp
                if sl_hit and tp_hit:
                    # Pessimistic intrabar collision rule: SL always hits first
                    exit_idx = j
                    exit_raw = sl
                    outcome = "SL"
                    both_touched = True
                    break
                if sl_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "SL"
                    break
                if tp_hit:
                    exit_idx = j
                    exit_raw = tp
                    outcome = "TP"
                    break
            else:
                if j > entry_idx and o_j >= sl:
                    exit_idx = j
                    exit_raw = o_j
                    outcome = "SL"
                    gap_sl = True
                    break
                sl_hit = h_j >= sl
                tp_hit = l_j <= tp
                if sl_hit and tp_hit:
                    # Pessimistic intrabar collision rule: SL always hits first
                    exit_idx = j
                    exit_raw = sl
                    outcome = "SL"
                    both_touched = True
                    break
                if sl_hit:
                    exit_idx = j
                    exit_raw = sl
                    outcome = "SL"
                    break
                if tp_hit:
                    exit_idx = j
                    exit_raw = tp
                    outcome = "TP"
                    break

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

        exit_ts = pd.Timestamp(close_1h_ts[exit_idx])
        if exit_ts.tzinfo is None:
            exit_ts = exit_ts.tz_localize("UTC")
        signal_ts = pd.Timestamp(close_1h_ts[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")

        trades.append(
            Trade(
                symbol=symbol,
                variant=variant,
                side=side,
                setup_type=setup_type,
                alignment_1d=alignment_1d,
                signal_ts=signal_ts,
                entry_ts=entry_open_ts,
                exit_ts=exit_ts,
                entry_raw=entry_raw,
                exit_raw=exit_raw,
                sl=sl,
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
        cooldown_until_ns = int((exit_ts + cooldown_delta).value)
        # Advance signal bar to exit_idx (entry_idx = exit_idx + 1 will be checked against cooldown)
        i = exit_idx

    return trades, open_at_eof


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
        }

    # Sort chronologically by exit timestamp for accurate equity curve & Max DD
    ordered = sorted(trades, key=lambda t: (t.exit_ts, t.entry_ts))
    rs = np.array([t.pnl_r for t in ordered], dtype=float)
    wins = rs[rs > 0.0]
    losses = rs[rs <= 0.0]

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

        for variant in VARIANTS:
            trades, open_eof = simulate_variant(ds, df_1h_ind, df_4h_ind, df_1d_ind, variant)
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    clean_syms: list[str] = []
    for token in args.symbols:
        for part in str(token).replace(",", " ").split():
            s = part.strip().upper()
            if s and s not in clean_syms:
                clean_syms.append(s)
    run_backtest(clean_syms or ["XAUUSD", "BTCUSDT"], days=max(1, int(args.days)))


if __name__ == "__main__":
    main()
