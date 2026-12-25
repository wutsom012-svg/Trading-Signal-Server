# -*- coding: utf-8 -*-
"""Verification test suite for V20 HTF Sniper Engine & Gemini Thinking Router."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.thinking_router as tr
import helper.feedback_tracker as ft
import htf_sniper as hs

TH_TZ = timezone(timedelta(hours=7))


def _make_uptrend_df(
    n: int = 100,
    start: float = 2600.0,
    step: float = 3.0,
    pullback_closed: bool = False,
    bos_closed: bool = False,
) -> pd.DataFrame:
    """Create a deterministic synthetic uptrend OHLCV DataFrame."""
    times = pd.date_range("2026-12-01 00:00:00", periods=n, freq="h")
    rows = []
    px = start
    for i in range(n):
        # Gentle zigzag uptrend so ADX >= 20 and RSI stays healthy in 32..68
        wave = np.sin(i * 0.45) * (step * 1.4)
        o = px
        c = px + step * 0.65 + wave * 0.35
        h = max(o, c) + step * 0.9
        l = min(o, c) - step * 0.9
        rows.append({"time": times[i].strftime("%Y-%m-%d %H:%M:%S"), "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})
        px = c

    df = pd.DataFrame(rows)
    if pullback_closed:
        # Shape closed bar iloc[-2] as a healthy pullback near EMA20 with RSI in 32..68
        ema20 = df["close"].ewm(span=20, adjust=False).mean().iloc[-3]
        # Pull back several bars mildly to bring RSI comfortably into ~48-58
        for offset in (5, 4, 3):
            idx = len(df) - offset
            prev_c = float(df.loc[idx - 1, "close"])
            df.loc[idx, "open"] = prev_c
            df.loc[idx, "close"] = prev_c - step * 0.7
            df.loc[idx, "high"] = prev_c + step * 0.4
            df.loc[idx, "low"] = prev_c - step * 1.2
        ema20_now = df["close"].ewm(span=20, adjust=False).mean().iloc[-3]
        idx2 = len(df) - 2
        df.loc[idx2, "open"] = ema20_now - step * 0.1
        df.loc[idx2, "low"] = ema20_now - step * 0.6
        df.loc[idx2, "close"] = ema20_now + step * 0.5
        df.loc[idx2, "high"] = ema20_now + step * 0.8
    elif bos_closed:
        idx2 = len(df) - 2
        prior_high = float(df.iloc[-22:-2]["high"].max())
        df.loc[idx2, "open"] = prior_high - step * 0.2
        df.loc[idx2, "low"] = prior_high - step * 0.5
        df.loc[idx2, "close"] = prior_high + step * 0.8
        df.loc[idx2, "high"] = prior_high + step * 1.0
    return df


def _make_downtrend_df(
    n: int = 100,
    start: float = 2900.0,
    step: float = 3.0,
) -> pd.DataFrame:
    """Create a deterministic synthetic downtrend OHLCV DataFrame."""
    times = pd.date_range("2026-12-01 00:00:00", periods=n, freq="h")
    rows = []
    px = start
    for i in range(n):
        wave = np.sin(i * 0.45) * (step * 1.4)
        o = px
        c = px - step * 0.65 + wave * 0.35
        h = max(o, c) + step * 0.9
        l = min(o, c) - step * 0.9
        rows.append({"time": times[i].strftime("%Y-%m-%d %H:%M:%S"), "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})
        px = c
    return pd.DataFrame(rows)


def _make_btc_impulse_df(
    n: int = 100,
    start: float = 90000.0,
    atr_bar: float = 900.0,
    impulse_dir: str = "UP",
    body_mult: float = 2.2,
    opp_wick_ratio: float = 0.08,
) -> pd.DataFrame:
    """Create a deterministic BTC 1H DataFrame whose closed bar iloc[-2] has a controlled impulse body & wick."""
    times = pd.date_range("2026-12-01 00:00:00", periods=n, freq="h")
    rows = []
    px = start
    for i in range(n):
        # Oscillating bars with ~atr_bar range (~1.0% of price) so 2.0*ATR_1H > 0.85% min_sl_pct and RSI stays ~50
        delta = (atr_bar * 0.35) if (i % 2 == 0) else -(atr_bar * 0.35)
        o = px
        c = px + delta
        h = max(o, c) + atr_bar * 0.32
        l = min(o, c) - atr_bar * 0.32
        rows.append({"time": times[i].strftime("%Y-%m-%d %H:%M:%S"), "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})
        px = c

    df = pd.DataFrame(rows)
    # Mild counter-drift over 3 bars before iloc[-2] so RSI stays safely <= 74 (UP) / >= 26 (DOWN) after impulse
    drift_sign = -1.0 if impulse_dir == "UP" else 1.0
    for offset in (5, 4, 3):
        idx = len(df) - offset
        prev_c = float(df.loc[idx - 1, "close"])
        df.loc[idx, "open"] = prev_c
        df.loc[idx, "close"] = prev_c + drift_sign * (atr_bar * 0.45)
        df.loc[idx, "high"] = max(prev_c, df.loc[idx, "close"]) + atr_bar * 0.25
        df.loc[idx, "low"] = min(prev_c, df.loc[idx, "close"]) - atr_bar * 0.25

    # Shape closed bar iloc[-2] with exact body_mult * atr_bar and opposing wick ratio
    idx2 = len(df) - 2
    base_o = float(df.loc[idx2 - 1, "close"])
    body = body_mult * atr_bar
    # Choose opposing wick so opp_wick / (body + opp_wick + tail_wick) == opp_wick_ratio
    # With tail_wick = 0.05 * body, solve opp_wick = opp_wick_ratio * (1.05 * body) / (1 - opp_wick_ratio)
    tail_wick = 0.05 * body
    opp_wick = (opp_wick_ratio * (body + tail_wick)) / max(1.0 - opp_wick_ratio, 0.05)

    if impulse_dir == "UP":
        c = base_o + body
        h = c + opp_wick
        l = base_o - tail_wick
    else:
        c = base_o - body
        h = base_o + tail_wick
        l = c - opp_wick

    df.loc[idx2, ["open", "high", "low", "close"]] = [base_o, h, l, c]
    df.loc[len(df) - 1, ["open", "high", "low", "close"]] = [c, c + 50.0, c - 50.0, c + 10.0]
    return df


def _make_sideways_df(n: int = 100, base: float = 2600.0) -> pd.DataFrame:
    times = pd.date_range("2026-12-01 00:00:00", periods=n, freq="h")
    rows = []
    for i in range(n):
        delta = 1.0 if i % 2 == 0 else -1.0
        o = base
        c = base + delta
        rows.append({"time": times[i].strftime("%Y-%m-%d %H:%M:%S"), "open": o, "high": base + 2.0, "low": base - 2.0, "close": c, "volume": 500.0})
    return pd.DataFrame(rows)


def test_stage1_pass_and_no_lookahead():
    df_4h = _make_uptrend_df(n=100, start=2500.0, step=6.0)
    df_1d = _make_uptrend_df(n=100, start=2300.0, step=12.0)
    df_1h = _make_uptrend_df(n=100, start=2600.0, step=3.0, pullback_closed=True)
    ok_time = datetime(2026, 12, 25, 15, 5, tzinfo=TH_TZ)

    res = hs.evaluate_stage1(
        symbol="XAUUSD",
        df_1h=df_1h,
        df_4h=df_4h,
        df_1d=df_1d,
        now_dt_th=ok_time,
        usd_red_news=[],
        open_ok=(True, "OK"),
        cooldown_ok=(True, "OK"),
    )
    assert res["passed"] is True, f"Expected Stage 1 PASS, got: {res['reason']}"
    assert res["side"] == "UP", f"Expected UP, got {res['side']}"
    assert res["setup_type"] in ("EMA_PULLBACK_UP", "BOS_UP"), f"Unexpected setup: {res['setup_type']}"
    assert res["alignment_1d"] == "ALIGNED"
    assert res["levels"]["rr"] >= 2.49, f"Expected R:R ~2.5, got {res['levels']['rr']}"
    assert res["levels"]["sl_pct"] >= hs.MIN_SL_PCT_GOLD
    assert res["levels"]["sl_atr_mult"] == hs.SL_ATR_MULT

    # Mutate forming bar iloc[-1] wildly -> verify zero lookahead/repainting
    df_1h_mut = df_1h.copy()
    df_1h_mut.loc[len(df_1h_mut) - 1, ["open", "high", "low", "close"]] = [9999.0, 12000.0, 500.0, 600.0]
    res_mut = hs.evaluate_stage1(
        symbol="XAUUSD",
        df_1h=df_1h_mut,
        df_4h=df_4h,
        df_1d=df_1d,
        now_dt_th=ok_time,
        usd_red_news=[],
        open_ok=(True, "OK"),
        cooldown_ok=(True, "OK"),
    )
    assert res_mut["metrics_1h"] == res["metrics_1h"], "Lookahead detected: iloc[-1] altered metrics_1h!"
    assert res_mut["levels"] == res["levels"], "Lookahead detected: iloc[-1] altered levels!"
    print("✅ test_stage1_pass_and_no_lookahead")


def test_btc_impulse_fade_4h_and_wide_be():
    df_4h_up = _make_uptrend_df(n=100, start=85000.0, step=200.0)
    df_4h_dn = _make_downtrend_df(n=100, start=95000.0, step=200.0)
    ok_time = datetime(2026, 12, 25, 10, 5, tzinfo=TH_TZ)  # BTC runs 24/7 (no Gold session restriction)

    # 1. 4H UP + bullish 1H impulse (>= 1.5*ATR, opposing wick <= 35%, RSI <= 74) -> triggers IMPULSE_FADE_DOWN
    df_1h_up_imp = _make_btc_impulse_df(n=100, start=90000.0, atr_bar=900.0, impulse_dir="UP", body_mult=2.2, opp_wick_ratio=0.08)
    res_up = hs.evaluate_stage1("BTCUSDT", df_1h_up_imp, df_4h_up, now_dt_th=ok_time)
    assert res_up["passed"] is True, f"Expected BTC IMPULSE_FADE_4H PASS, got: {res_up['reason']}"
    assert res_up["side"] == "DOWN", f"Expected fade side DOWN on 4H UP blowoff, got {res_up['side']}"
    assert res_up["setup_type"] == "IMPULSE_FADE_DOWN", res_up["setup_type"]
    atr_1h = res_up["metrics_1h"]["atr14"]
    assert res_up["levels"]["sl_atr_mult"] == 2.0, res_up["levels"]
    assert res_up["levels"]["sl_dist"] >= 2.0 * atr_1h - 0.02, (res_up["levels"]["sl_dist"], atr_1h)
    assert res_up["levels"]["sl_dist"] > 1.5 * atr_1h + 100.0, "BTC SL must use 2.0*ATR_1H (R_WIDE_BE), not 1.5*ATR_1H"
    assert res_up["levels"]["rr"] >= 2.49

    # Verify BTC Telegram alert includes exact BE note and 2 ATR label
    fake_verdict = {
        "decision": "APPROVE",
        "conviction": 82,
        "devils_advocate": "แรงซื้อโมเมนตัมอาจลากต่อได้หากมีข่าวหนุน",
        "macro_alignment": "NEUTRAL — ไม่พบช็อกมหภาค",
        "reasons": ["แท่ง 1H พุ่งเกิน 1.5 ATR", "SL กว้าง 2.0 ATR", "R:R 2.50"],
    }
    cap_btc = hs._format_telegram_caption("REF-BTC-TEST", "BTCUSDT", res_up, fake_verdict, "gemini-4-helium", {})
    assert "🛡️ กฎกันทุน (BE): ขยับ SL มาจุดเข้าเมื่อแท่ง 1H ปิดบวก >= +1.0R" in cap_btc, cap_btc
    assert "2 ATR" in cap_btc, cap_btc
    assert "[CAUTIOUS / 1D+SESSION]" not in cap_btc, cap_btc

    # 2. 4H DOWN + bearish 1H impulse -> triggers IMPULSE_FADE_UP
    df_1h_dn_imp = _make_btc_impulse_df(n=100, start=90000.0, atr_bar=900.0, impulse_dir="DOWN", body_mult=2.2, opp_wick_ratio=0.08)
    res_dn = hs.evaluate_stage1("BTCUSDT", df_1h_dn_imp, df_4h_dn, now_dt_th=ok_time)
    assert res_dn["passed"] is True, f"Expected BTC IMPULSE_FADE_UP PASS, got: {res_dn['reason']}"
    assert res_dn["side"] == "UP" and res_dn["setup_type"] == "IMPULSE_FADE_UP"

    # 3. Rejects non-impulse bar (normal EMA pullback / small body < 1.5*ATR)
    df_1h_pb = _make_uptrend_df(n=100, start=90000.0, step=120.0, pullback_closed=True)
    res_pb = hs.evaluate_stage1("BTCUSDT", df_1h_pb, df_4h_up, now_dt_th=ok_time)
    assert res_pb["passed"] is False, "BTC should reject non-impulse EMA pullback bars"
    assert any("VETO_NO_IMPULSE_FADE_1H" in v for v in res_pb["vetoes"]), res_pb["vetoes"]

    # 4. Rejects impulse bar with opposing wick > 35% of range
    df_1h_wick = _make_btc_impulse_df(n=100, start=90000.0, atr_bar=900.0, impulse_dir="UP", body_mult=2.2, opp_wick_ratio=0.45)
    res_wick = hs.evaluate_stage1("BTCUSDT", df_1h_wick, df_4h_up, now_dt_th=ok_time)
    assert res_wick["passed"] is False, "BTC should reject impulse bar with opposing wick > 35%"
    assert any("VETO_NO_IMPULSE_FADE_1H" in v for v in res_wick["vetoes"]), res_wick["vetoes"]

    # 5. Rejects impulse bar spiking AGAINST 4H trend (bearish spike on 4H UP is NOT IMPULSE_FADE_4H)
    res_wrong_dir = hs.evaluate_stage1("BTCUSDT", df_1h_dn_imp, df_4h_up, now_dt_th=ok_time)
    assert res_wrong_dir["passed"] is False
    assert any("VETO_NO_IMPULSE_FADE_1H" in v for v in res_wrong_dir["vetoes"]), res_wrong_dir["vetoes"]
    print("✅ test_btc_impulse_fade_4h_and_wide_be")


def test_xauusd_1d_lock_session_and_conv85():
    df_4h_up = _make_uptrend_df(n=100, start=2500.0, step=6.0)
    df_1d_up = _make_uptrend_df(n=100, start=2300.0, step=12.0)
    df_1d_dn = _make_downtrend_df(n=100, start=3100.0, step=12.0)
    df_1h_ok = _make_uptrend_df(n=100, start=2600.0, step=3.0, pullback_closed=True)

    # 1. Session boundaries: 13:00-23:00 TH (06:00-16:00 UTC)
    assert hs.is_gold_active_session(datetime(2026, 12, 25, 12, 59, tzinfo=TH_TZ)) is False
    assert hs.is_gold_active_session(datetime(2026, 12, 25, 13, 0, tzinfo=TH_TZ)) is True
    assert hs.is_gold_active_session(datetime(2026, 12, 25, 22, 59, tzinfo=TH_TZ)) is True
    assert hs.is_gold_active_session(datetime(2026, 12, 25, 23, 0, tzinfo=TH_TZ)) is False

    # 2. Outside 13:00-23:00 TH veto (Asian chop 10:30 TH and late NY 23:15 TH)
    res_asia = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h_up, df_1d=df_1d_up, now_dt_th=datetime(2026, 12, 25, 10, 30, tzinfo=TH_TZ))
    assert res_asia["passed"] is False
    assert any("VETO_GOLD_OUTSIDE_SESSION" in v for v in res_asia["vetoes"]), res_asia["vetoes"]

    res_late = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h_up, df_1d=df_1d_up, now_dt_th=datetime(2026, 12, 25, 23, 15, tzinfo=TH_TZ))
    assert res_late["passed"] is False
    assert any("VETO_GOLD_OUTSIDE_SESSION" in v for v in res_late["vetoes"]), res_late["vetoes"]

    # 3. COUNTER_1D veto (4H UP vs 1D DOWN) inside active session
    ok_time = datetime(2026, 12, 25, 15, 5, tzinfo=TH_TZ)
    res_c1d = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h_up, df_1d=df_1d_dn, now_dt_th=ok_time)
    assert res_c1d["passed"] is False
    assert res_c1d["alignment_1d"] == "COUNTER_1D"
    assert any("VETO_COUNTER_1D" in v for v in res_c1d["vetoes"]), res_c1d["vetoes"]

    # 4. Aligned 1D + active session passes with R_BASE (1.5 ATR) and Telegram tag [CAUTIOUS / 1D+SESSION]
    res_ok = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h_up, df_1d=df_1d_up, now_dt_th=ok_time)
    assert res_ok["passed"] is True, res_ok["reason"]
    assert res_ok["levels"]["sl_atr_mult"] == 1.5
    fake_verdict = {
        "decision": "APPROVE",
        "conviction": 86,
        "devils_advocate": "DXY อาจเด้งสั้นบริเวณแนวรับ",
        "macro_alignment": "ALIGNED — Yield อ่อนตัวหนุนทองคำ",
        "reasons": ["4H และ 1D เป็นขาขึ้นตรงกัน", "อยู่ในช่วง London/NY", "R:R 2.50"],
    }
    cap_xau = hs._format_telegram_caption("REF-XAU-TEST", "XAUUSD", res_ok, fake_verdict, "gemini-4-helium", {})
    assert "[CAUTIOUS / 1D+SESSION]" in cap_xau, cap_xau
    assert "1.5 ATR" in cap_xau, cap_xau
    assert "กฎกันทุน (BE)" not in cap_xau, cap_xau

    # 5. Stage 2 conviction threshold: XAUUSD requires >= 85; BTCUSDT remains >= 80
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 84}, 2.5, symbol="XAUUSD")[0] is False
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 85}, 2.5, symbol="XAUUSD")[0] is True
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 80}, 2.5, symbol="BTCUSDT")[0] is True
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 79}, 2.5, symbol="BTCUSDT")[0] is False
    print("✅ test_xauusd_1d_lock_session_and_conv85")


def test_stage1_vetoes():
    df_4h = _make_uptrend_df(n=100, start=2500.0, step=6.0)
    df_1d = _make_uptrend_df(n=100, start=2300.0, step=12.0)
    df_1h_ok = _make_uptrend_df(n=100, start=2600.0, step=3.0, pullback_closed=True)
    df_1h_flat = _make_sideways_df(n=100)
    ok_time = datetime(2026, 12, 25, 15, 5, tzinfo=TH_TZ)

    # 1. Gold rollover block (04:00-06:00 TH)
    rollover_time = datetime(2026, 12, 25, 4, 30, tzinfo=TH_TZ)
    res_roll = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, df_1d=df_1d, now_dt_th=rollover_time)
    assert res_roll["passed"] is False
    assert any("VETO_GOLD_ROLLOVER" in v for v in res_roll["vetoes"]), res_roll["vetoes"]

    # 2. Sideways / low ADX
    res_flat = hs.evaluate_stage1("XAUUSD", df_1h_flat, df_4h, df_1d=df_1d, now_dt_th=ok_time)
    assert res_flat["passed"] is False
    assert any("VETO_LOW_ADX_1H" in v for v in res_flat["vetoes"]), res_flat["vetoes"]

    # 3. USD High-Impact news veto
    res_news = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, df_1d=df_1d, now_dt_th=ok_time, usd_red_news=["CPI (+10m)"])
    assert res_news["passed"] is False
    assert any("VETO_USD_RED_NEWS" in v for v in res_news["vetoes"]), res_news["vetoes"]

    # 4. BTC extreme opposing Funding Rate veto (on fade side DOWN -> crowded shorts <= -0.03%)
    df_btc_4h = _make_uptrend_df(n=100, start=85000.0, step=200.0)
    df_btc_1h = _make_btc_impulse_df(n=100, start=90000.0, atr_bar=900.0, impulse_dir="UP", body_mult=2.2, opp_wick_ratio=0.08)
    res_fr = hs.evaluate_stage1(
        "BTCUSDT",
        df_btc_1h,
        df_btc_4h,
        now_dt_th=ok_time,
        futures_metrics={"funding_rate": -0.00045},
    )
    assert res_fr["passed"] is False
    assert any("VETO_BTC_EXTREME_FUNDING_SHORT" in v for v in res_fr["vetoes"]), res_fr["vetoes"]

    # 5. Cooldown & open position veto
    res_cd = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, df_1d=df_1d, now_dt_th=ok_time, cooldown_ok=(False, "VETO_COOLDOWN"))
    assert res_cd["passed"] is False
    assert "VETO_COOLDOWN" in res_cd["vetoes"]

    # 6. Hard Gate checks
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 85}, 2.5)[0] is True
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 79}, 2.5)[0] is False
    assert hs.should_execute_trade({"decision": "REJECT", "conviction": 95}, 2.5)[0] is False
    assert hs.should_execute_trade({"decision": "APPROVE", "conviction": 90}, 1.9)[0] is False
    assert hs.should_execute_trade(None, 2.5)[0] is False
    print("✅ test_stage1_vetoes")


def test_thinking_router_parsing_and_failsafe():
    # 1. Valid JSON with markdown fence & json_repair trailing comma
    raw_valid = """```json
    {
      "decision": "approve",
      "conviction": 86,
      "devils_advocate": "แนวต้าน 4H อยู่ใกล้และ DXY เริ่มรีบาวด์",
      "reasons": ["เทรนด์ 4H ชัดเจน", "1H ย่อแตะ EMA20 มีแรงรับ", "R:R 2.50 คุ้มเสี่ยง",],
      "macro_alignment": "ALIGNED — DXY อ่อนตัวหนุนทองคำ"
    }
    ```"""
    parsed = tr.parse_committee_json(raw_valid)
    assert parsed is not None
    assert parsed["decision"] == "APPROVE"
    assert parsed["conviction"] == 86
    assert len(parsed["reasons"]) == 3

    # 2. Gemini Thinking response skipping thought parts
    payload = {
        "candidates": [{
            "content": {
                "parts": [
                    {"thought": True, "text": "Internal chain of thought... maybe REJECT?"},
                    {"text": json.dumps({
                        "decision": "REJECT",
                        "conviction": 62,
                        "devils_advocate": "ใกล้แนวต้านใหญ่",
                        "reasons": ["เหตุผล 1", "เหตุผล 2", "เหตุผล 3"],
                        "macro_alignment": "NEUTRAL",
                    })},
                ]
            }
        }]
    }
    extracted = tr._extract_response_text(payload)
    parsed2 = tr.parse_committee_json(extracted)
    assert parsed2 is not None and parsed2["decision"] == "REJECT" and parsed2["conviction"] == 62

    # 3. Invalid schemas rejected cleanly
    assert tr.parse_committee_json('{"decision": "MAYBE", "conviction": 80}') is None
    assert tr.parse_committee_json('{"decision": "APPROVE", "conviction": 150, "devils_advocate": "x", "reasons": ["a"], "macro_alignment": "OK"}') is None
    assert tr.parse_committee_json("not json at all") is None

    # 4. Verify exact cascade order & absence of gemini-2.5-pro
    cascade_models = [m for m, _ in tr.MODEL_CASCADE]
    assert cascade_models == ["gemini-4-helium", "gemini-3.8-flash", "gemini-2.5-flash"], cascade_models
    assert "gemini-2.5-pro" not in cascade_models

    fake_secret = "AIzaSyFAKE_TEST_SECRET_KEY_1234567890"
    dead_secret = "AIzaSyDEAD_401_SECRET_KEY_0987654321"
    calls = []

    class FakeResp:
        def __init__(self, code: int, body: dict | None = None, text: str = ""):
            self.status_code = code
            self._body = body or {}
            self.text = text

        def json(self):
            return self._body

    def fake_post(url, json=None, timeout=None):
        calls.append((url, dict(json or {})))
        if "gemini-4-helium" in url:
            return FakeResp(429)
        if "gemini-3.8-flash" in url:
            gen_cfg = (json or {}).get("generationConfig", {})
            if "thinkingConfig" in gen_cfg:
                return FakeResp(400, text="Invalid JSON payload: thinkingConfig is not supported")
            return FakeResp(200, {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": '{"decision":"APPROVE","conviction":84,"devils_advocate":"อาจโดนไส้ข่าว","reasons":["ข้อ1","ข้อ2","ข้อ3"],"macro_alignment":"ALIGNED"}'
                        }]
                    }
                }]
            })
        return FakeResp(500)

    buf = io.StringIO()
    with mock.patch("engine.thinking_router.requests.post", side_effect=fake_post), contextlib.redirect_stdout(buf):
        verdict, mdl = tr.run_thinking_committee("test prompt", keys=[fake_secret])
    assert verdict is not None and verdict["decision"] == "APPROVE"
    assert mdl == "gemini-3.8-flash"
    # 1) gemini-4-helium (429), 2) gemini-3.8-flash with thinkingConfig (400), 3) gemini-3.8-flash without thinkingConfig (200)
    assert len(calls) == 3, f"Expected 3 calls, got {len(calls)}"
    assert "thinkingConfig" in calls[1][1].get("generationConfig", {})
    assert "thinkingConfig" not in calls[2][1].get("generationConfig", {})
    assert fake_secret not in buf.getvalue(), "API key leaked in logs!"

    # 5. Dead-key skipping: HTTP 401 key is skipped on all subsequent models
    calls_401 = []

    def fake_post_401(url, json=None, timeout=None):
        calls_401.append(url)
        if dead_secret in url:
            return FakeResp(401, text="API key not valid")
        if "gemini-2.5-flash" in url:
            return FakeResp(200, {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": '{"decision":"REJECT","conviction":60,"devils_advocate":"ต้านแข็ง","reasons":["ข้อ1"],"macro_alignment":"NEUTRAL"}'
                        }]
                    }
                }]
            })
        return FakeResp(503)

    buf_401 = io.StringIO()
    with mock.patch("engine.thinking_router.requests.post", side_effect=fake_post_401), contextlib.redirect_stdout(buf_401):
        v401, m401 = tr.run_thinking_committee("test prompt", keys=[dead_secret, fake_secret])
    assert v401 is not None and v401["decision"] == "REJECT"
    assert m401 == "gemini-2.5-flash"
    dead_calls = [u for u in calls_401 if dead_secret in u]
    assert len(dead_calls) == 1, f"HTTP 401 key should be attempted only once, got {len(dead_calls)}: {dead_calls}"
    assert "HTTP 401 — skipping key for rest of run" in buf_401.getvalue()
    assert dead_secret not in buf_401.getvalue() and fake_secret not in buf_401.getvalue(), "API key leaked in logs!"

    # 6. Total failure -> fail-safe (None, "") and zero key leakage
    buf2 = io.StringIO()
    with mock.patch("engine.thinking_router.requests.post", side_effect=RuntimeError(f"boom key={fake_secret}")), contextlib.redirect_stdout(buf2):
        verdict_fail, mdl_fail = tr.run_thinking_committee("test prompt", keys=[fake_secret])
    assert verdict_fail is None and mdl_fail == ""
    assert fake_secret not in buf2.getvalue(), "API key leaked in exception logs!"
    print("✅ test_thinking_router_parsing_and_failsafe")


def test_no_state_mutation_on_non_trade():
    df_4h = _make_uptrend_df(n=100, start=2500.0, step=6.0)
    df_1d = _make_uptrend_df(n=100, start=2300.0, step=12.0)
    df_1h_flat = _make_sideways_df(n=100)
    df_1h_ok = _make_uptrend_df(n=100, start=2600.0, step=3.0, pullback_closed=True)
    ok_time = datetime(2026, 12, 25, 15, 5, tzinfo=TH_TZ)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_state = Path(tmpdir) / "htf_sniper_state.json"
        tmp_skipped = Path(tmpdir) / "htf_sniper_skipped.jsonl"

        orig_save = hs.save_state
        orig_log_skipped = hs.log_skipped
        with (
            mock.patch.object(hs, "STATE_FILE", tmp_state),
            mock.patch.object(hs, "SKIPPED_LOG_FILE", tmp_skipped),
            mock.patch.object(hs, "now_th", return_value=ok_time),
            mock.patch.object(hs, "check_open_positions", return_value=(True, "OK")),
            mock.patch.object(hs, "save_state", side_effect=lambda st, **kw: orig_save(st, state_file=tmp_state)) as spy_save,
            mock.patch.object(hs, "log_skipped", side_effect=lambda rec, **kw: orig_log_skipped(rec, skipped_file=tmp_skipped)),
        ):
            # Case A: Stage 1 Veto -> must NOT create/modify state file
            with mock.patch.object(hs, "fetch_mtf_candles", return_value=(df_1h_flat, df_4h, df_1d)):
                res_v = hs.run_symbol("XAUUSD", state={"last_sent_ts": {}, "last_analyzed_bar": {}}, usd_red_news=[], dry_run=False)
            assert res_v["status"] == "STAGE1_SKIP"
            assert not tmp_state.exists(), "State file should not be created on Stage 1 Veto"
            assert spy_save.call_count == 0

            # Case B: Stage 2 AI Reject -> must NOT create/modify state file
            fake_reject = {
                "decision": "REJECT",
                "conviction": 55,
                "devils_advocate": "แนวต้านใกล้",
                "reasons": ["ไม่คุ้มเสี่ยง"],
                "macro_alignment": "CONFLICTED",
            }
            with (
                mock.patch.object(hs, "fetch_mtf_candles", return_value=(df_1h_ok, df_4h, df_1d)),
                mock.patch.object(hs, "assemble_dossier", return_value={}),
                mock.patch("engine.thinking_router.run_thinking_committee", return_value=(fake_reject, "gemini-3.8-flash")),
            ):
                res_r = hs.run_symbol("XAUUSD", state={"last_sent_ts": {}, "last_analyzed_bar": {}}, usd_red_news=[], dry_run=False)
            assert res_r["status"] == "STAGE2_SKIP"
            assert not tmp_state.exists(), "State file should not be created on Stage 2 AI Reject"
            assert spy_save.call_count == 0
            assert tmp_skipped.exists(), "Rejected setup should still append to local skipped jsonl"
    print("✅ test_no_state_mutation_on_non_trade")


def test_github_step_summary_writer():
    with tempfile.TemporaryDirectory() as tmpdir:
        summary_file = Path(tmpdir) / "step_summary.md"
        sample_results = [
            {
                "symbol": "XAUUSD",
                "time_th": "2026-12-25 15:05",
                "trend_4h": "UP",
                "stage1": "VETO",
                "adx_rsi": "14.2 / 51.0",
                "model": "-",
                "decision": "-",
                "action": "VETO (VETO_LOW_ADX_1H)",
            },
            {
                "symbol": "BTCUSDT",
                "time_th": "2026-12-25 15:05",
                "trend_4h": "UP",
                "stage1": "PASS",
                "adx_rsi": "28.4 / 56.2",
                "model": "gemini-4-helium",
                "decision": "REJECT / 62",
                "action": "SKIP (AI_REJECTED)",
            },
        ]
        with mock.patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": str(summary_file)}):
            ok = hs.write_github_step_summary(sample_results)
        assert ok is True
        content = summary_file.read_text(encoding="utf-8")
        assert "| Symbol | Time (TH) | 4H Trend | Stage 1 | ADX / RSI | Stage 2 Model | Decision / Conviction | Action |" in content
        assert "| XAUUSD | 2026-12-25 15:05 | UP | VETO | 14.2 / 51.0 | - | - | VETO (VETO_LOW_ADX_1H) |" in content
        assert "| BTCUSDT | 2026-12-25 15:05 | UP | PASS | 28.4 / 56.2 | gemini-4-helium | REJECT / 62 | SKIP (AI_REJECTED) |" in content
    print("✅ test_github_step_summary_writer")


def test_feedback_tracker_htf_cooldown_reset():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_state = Path(tmpdir) / "htf_sniper_state.json"
        tmp_state.write_text(
            json.dumps({
                "last_sent_ts": {"XAUUSD": time.time(), "BTCUSDT": time.time()},
                "last_analyzed_bar": {"XAUUSD": "2026-12-25 14:00:00"},
            }),
            encoding="utf-8",
        )
        with mock.patch.object(ft, "HTF_SNIPER_STATE_FILE", tmp_state):
            ft._reset_symbol_cooldown("XAUUSD", mode="htf_sniper")
        updated = json.loads(tmp_state.read_text(encoding="utf-8"))
        assert "XAUUSD" not in updated["last_sent_ts"], "XAUUSD cooldown should be cleared on WIN"
        assert "BTCUSDT" in updated["last_sent_ts"], "BTCUSDT cooldown should remain intact"
    print("✅ test_feedback_tracker_htf_cooldown_reset")


def test_feedback_tracker_htf_btc_causal_be():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        tmp_csv = tmp_dir / "chart_index.csv"
        tmp_trailing = tmp_dir / "trailing_state.json"
        tmp_report = tmp_dir / "ai_review_report.txt"
        tmp_lessons = tmp_dir / "lessons"

        # Case 1: 1H eval on BTCUSDT htf_sniper UP -> bar 1 closes >= +1.0R (92000), bar 2 hits entry (90000) -> BE (0.0%)
        # Case 2: 1H eval on BTCUSDT htf_sniper UP -> bar 1 spikes >= +1.0R intrabar (high 92500) but closes < +1.0R (91200) -> stays PENDING
        # Case 3: 5m precision eval on BTCUSDT htf_sniper DOWN -> 1H bar 14:00 closes <= -1.0R (88000), 5m bar at 15:05 touches entry -> BE (0.0%)
        # Case 4: 1H eval on XAUUSD htf_sniper UP -> no BE rule (stays PENDING when retracing to entry after +1.5R)
        rows = [
            {
                "ref_id": "REF-BTC-BE-1H",
                "record_id": "HTF-1",
                "timestamp": "2026-12-25 10:00:00",
                "mode": "htf_sniper",
                "interval": "1h",
                "symbol": "BTCUSDT",
                "scenario": "UP",
                "entry_price": 90000.0,
                "target_price": 95000.0,
                "stop_loss": 88000.0,
                "confidence": 0.85,
                "rr": 2.5,
                "model_name": "gemini-4-helium",
                "status": "PENDING",
                "pnl_pct": 0.0,
                "closed_at": "-",
                "chart_path": "",
            },
            {
                "ref_id": "REF-BTC-NO-CLOSE-1R",
                "record_id": "HTF-2",
                "timestamp": "2026-12-25 14:00:00",
                "mode": "htf_sniper",
                "interval": "1h",
                "symbol": "BTCUSDT",
                "scenario": "UP",
                "entry_price": 90000.0,
                "target_price": 95000.0,
                "stop_loss": 88000.0,
                "confidence": 0.85,
                "rr": 2.5,
                "model_name": "gemini-4-helium",
                "status": "PENDING",
                "pnl_pct": 0.0,
                "closed_at": "-",
                "chart_path": "",
            },
            {
                "ref_id": "REF-XAU-NO-BE",
                "record_id": "HTF-3",
                "timestamp": "2026-12-25 10:00:00",
                "mode": "htf_sniper",
                "interval": "1h",
                "symbol": "XAUUSD",
                "scenario": "UP",
                "entry_price": 2600.0,
                "target_price": 2650.0,
                "stop_loss": 2580.0,
                "confidence": 0.88,
                "rr": 2.5,
                "model_name": "gemini-4-helium",
                "status": "PENDING",
                "pnl_pct": 0.0,
                "closed_at": "-",
                "chart_path": "",
            },
        ]
        pd.DataFrame(rows).to_csv(tmp_csv, index=False)

        btc_1h_df = pd.DataFrame([
            # Closed bars for REF-BTC-BE-1H (starts 10:00)
            {"time": pd.Timestamp("2026-12-25 10:00:00"), "high": 92400.0, "low": 89600.0, "close": 92100.0},  # >= +1.0R (92000) -> arms BE
            {"time": pd.Timestamp("2026-12-25 11:00:00"), "high": 92200.0, "low": 89900.0, "close": 90500.0},  # hits entry 90000 -> BE
            {"time": pd.Timestamp("2026-12-25 12:00:00"), "high": 91000.0, "low": 90100.0, "close": 90800.0},
            {"time": pd.Timestamp("2026-12-25 13:00:00"), "high": 91000.0, "low": 90100.0, "close": 90800.0},
            # Closed bars for REF-BTC-NO-CLOSE-1R (starts 14:00): spikes > 92000 intrabar but closes 91200 < 92000
            {"time": pd.Timestamp("2026-12-25 14:00:00"), "high": 92600.0, "low": 89700.0, "close": 91200.0},  # NOT >= +1.0R close
            {"time": pd.Timestamp("2026-12-25 15:00:00"), "high": 91300.0, "low": 89800.0, "close": 90400.0},  # crosses entry 90000 -> must NOT close BE
            # Forming bar (last row)
            {"time": pd.Timestamp("2026-12-25 16:00:00"), "high": 90800.0, "low": 90100.0, "close": 90500.0},
        ])
        xau_1h_df = pd.DataFrame([
            {"time": pd.Timestamp("2026-12-25 10:00:00"), "high": 2645.0, "low": 2598.0, "close": 2642.0},  # >80% TP & >+2R
            {"time": pd.Timestamp("2026-12-25 11:00:00"), "high": 2642.0, "low": 2595.0, "close": 2610.0},  # below entry, above SL -> stays PENDING
            {"time": pd.Timestamp("2026-12-25 12:00:00"), "high": 2615.0, "low": 2605.0, "close": 2612.0},  # forming
        ])

        def fake_get_candles(symbol: str, tf: str) -> pd.DataFrame:
            return btc_1h_df.copy() if symbol == "BTCUSDT" else xau_1h_df.copy()

        with (
            mock.patch.object(ft, "INDEX_CSV", tmp_csv),
            mock.patch.object(ft, "TRAILING_STATE_FILE", tmp_trailing),
            mock.patch.object(ft, "REPORT_FILE", tmp_report),
            mock.patch.object(ft, "LESSONS_DIR", tmp_lessons),
            mock.patch.object(ft, "_pick_precision_tf", return_value="1h"),
            mock.patch.object(ft, "_get_eval_candles", side_effect=fake_get_candles),
            mock.patch("engine.cause_effect_memory.record_trade_outcome"),
        ):
            summary = ft.check_and_feedback(notify_telegram=False)

        out_df = pd.read_csv(tmp_csv).set_index("ref_id")
        assert summary["be"] == 1, summary
        assert out_df.loc["REF-BTC-BE-1H", "status"] == "BE", out_df.loc["REF-BTC-BE-1H"].to_dict()
        assert float(out_df.loc["REF-BTC-BE-1H", "pnl_pct"]) == 0.0
        assert out_df.loc["REF-BTC-NO-CLOSE-1R", "status"] == "PENDING", "Intrabar +1R without 1H close must NOT arm BE"
        assert out_df.loc["REF-XAU-NO-BE", "status"] == "PENDING", "XAUUSD htf_sniper must NOT use BE (pure R_BASE)"

        # Case 3: Sub-1H precision eval (5m) on BTCUSDT htf_sniper DOWN using causal 1H close >= +1.0R
        tmp_csv2 = tmp_dir / "chart_index_5m.csv"
        tmp_trailing2 = tmp_dir / "trailing_state_5m.json"
        pd.DataFrame([{
            "ref_id": "REF-BTC-BE-5M-DOWN",
            "record_id": "HTF-4",
            "timestamp": "2026-12-25 14:00:00",
            "mode": "htf_sniper",
            "interval": "1h",
            "symbol": "BTCUSDT",
            "scenario": "DOWN",
            "entry_price": 90000.0,
            "target_price": 85000.0,
            "stop_loss": 92000.0,
            "confidence": 85 / 100.0,
            "rr": 2.5,
            "model_name": "gemini-4-helium",
            "status": "PENDING",
            "pnl_pct": 0.0,
            "closed_at": "-",
            "chart_path": "",
        }]).to_csv(tmp_csv2, index=False)

        btc_1h_down = pd.DataFrame([
            {"time": pd.Timestamp("2026-12-25 14:00:00"), "high": 90500.0, "low": 87500.0, "close": 87900.0},  # closes <= 88000 (+1.0R) -> BE arms @ 15:00
            {"time": pd.Timestamp("2026-12-25 15:00:00"), "high": 90300.0, "low": 87800.0, "close": 89900.0},  # forming 1H
        ])
        btc_5m_down = pd.DataFrame([
            {"time": pd.Timestamp("2026-12-25 14:05:00"), "high": 90400.0, "low": 88500.0, "close": 88700.0},  # pre-15:00 -> original SL 92000
            {"time": pd.Timestamp("2026-12-25 14:55:00"), "high": 88900.0, "low": 87600.0, "close": 87900.0},
            {"time": pd.Timestamp("2026-12-25 15:05:00"), "high": 90100.0, "low": 88000.0, "close": 89800.0},  # post-15:00 -> hits entry 90000 -> BE!
            {"time": pd.Timestamp("2026-12-25 15:10:00"), "high": 90200.0, "low": 89500.0, "close": 89900.0},  # forming 5m
        ])

        def fake_get_candles_5m(symbol: str, tf: str) -> pd.DataFrame:
            return btc_1h_down.copy() if tf == "1h" else btc_5m_down.copy()

        with (
            mock.patch.object(ft, "INDEX_CSV", tmp_csv2),
            mock.patch.object(ft, "TRAILING_STATE_FILE", tmp_trailing2),
            mock.patch.object(ft, "REPORT_FILE", tmp_report),
            mock.patch.object(ft, "LESSONS_DIR", tmp_lessons),
            mock.patch.object(ft, "_pick_precision_tf", return_value="5m"),
            mock.patch.object(ft, "_get_eval_candles", side_effect=fake_get_candles_5m),
            mock.patch("engine.cause_effect_memory.record_trade_outcome"),
        ):
            summary2 = ft.check_and_feedback(notify_telegram=False)

        out_df2 = pd.read_csv(tmp_csv2).set_index("ref_id")
        assert summary2["be"] == 1, summary2
        assert out_df2.loc["REF-BTC-BE-5M-DOWN", "status"] == "BE"
        assert float(out_df2.loc["REF-BTC-BE-5M-DOWN", "pnl_pct"]) == 0.0
    print("✅ test_feedback_tracker_htf_btc_causal_be")


def test_cli_dry_run():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "htf_sniper.py"), "--dry-run", "--symbols", "XAUUSD", "BTCUSDT"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"htf_sniper.py --dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "V20.1 HTF SNIPER" in proc.stdout
    print("✅ test_cli_dry_run")


if __name__ == "__main__":
    test_stage1_pass_and_no_lookahead()
    test_btc_impulse_fade_4h_and_wide_be()
    test_xauusd_1d_lock_session_and_conv85()
    test_stage1_vetoes()
    test_thinking_router_parsing_and_failsafe()
    test_no_state_mutation_on_non_trade()
    test_github_step_summary_writer()
    test_feedback_tracker_htf_cooldown_reset()
    test_feedback_tracker_htf_btc_causal_be()
    test_cli_dry_run()
    print("\n🎉 ALL V20.1 HTF SNIPER TESTS PASSED!")
