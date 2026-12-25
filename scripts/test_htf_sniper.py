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


def test_stage1_vetoes():
    df_4h = _make_uptrend_df(n=100, start=2500.0, step=6.0)
    df_1h_ok = _make_uptrend_df(n=100, start=2600.0, step=3.0, pullback_closed=True)
    df_1h_flat = _make_sideways_df(n=100)
    ok_time = datetime(2026, 12, 25, 15, 5, tzinfo=TH_TZ)

    # 1. Gold rollover block (04:00-06:00 TH)
    rollover_time = datetime(2026, 12, 25, 4, 30, tzinfo=TH_TZ)
    res_roll = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, now_dt_th=rollover_time)
    assert res_roll["passed"] is False
    assert any("VETO_GOLD_ROLLOVER" in v for v in res_roll["vetoes"]), res_roll["vetoes"]

    # 2. Sideways / low ADX
    res_flat = hs.evaluate_stage1("XAUUSD", df_1h_flat, df_4h, now_dt_th=ok_time)
    assert res_flat["passed"] is False
    assert any("VETO_LOW_ADX_1H" in v for v in res_flat["vetoes"]), res_flat["vetoes"]

    # 3. USD High-Impact news veto
    res_news = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, now_dt_th=ok_time, usd_red_news=["CPI (+10m)"])
    assert res_news["passed"] is False
    assert any("VETO_USD_RED_NEWS" in v for v in res_news["vetoes"]), res_news["vetoes"]

    # 4. BTC extreme opposing Funding Rate veto
    df_btc_4h = _make_uptrend_df(n=100, start=85000.0, step=200.0)
    df_btc_1h = _make_uptrend_df(n=100, start=90000.0, step=120.0, pullback_closed=True)
    res_fr = hs.evaluate_stage1(
        "BTCUSDT",
        df_btc_1h,
        df_btc_4h,
        now_dt_th=ok_time,
        futures_metrics={"funding_rate": 0.00045},
    )
    assert res_fr["passed"] is False
    assert any("VETO_BTC_EXTREME_FUNDING_LONG" in v for v in res_fr["vetoes"]), res_fr["vetoes"]

    # 5. Cooldown & open position veto
    res_cd = hs.evaluate_stage1("XAUUSD", df_1h_ok, df_4h, now_dt_th=ok_time, cooldown_ok=(False, "VETO_COOLDOWN"))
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

    # 4. Cascade fallback: 2.5-pro (429) -> 2.5-flash (400) -> 3.1-flash-lite (200)
    fake_secret = "AIzaSyFAKE_TEST_SECRET_KEY_1234567890"
    calls = []

    class FakeResp:
        def __init__(self, code: int, body: dict | None = None):
            self.status_code = code
            self._body = body or {}

        def json(self):
            return self._body

    def fake_post(url, json=None, timeout=None):
        calls.append(url)
        if "gemini-2.5-pro" in url:
            return FakeResp(429)
        if "gemini-2.5-flash" in url:
            return FakeResp(400)
        return FakeResp(200, {
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": '{"decision":"APPROVE","conviction":84,"devils_advocate":"อาจโดนไส้ข่าว","reasons":["ข้อ1","ข้อ2","ข้อ3"],"macro_alignment":"ALIGNED"}'
                    }]
                }
            }]
        })

    buf = io.StringIO()
    with mock.patch("engine.thinking_router.requests.post", side_effect=fake_post), contextlib.redirect_stdout(buf):
        verdict, mdl = tr.run_thinking_committee("test prompt", keys=[fake_secret])
    assert verdict is not None and verdict["decision"] == "APPROVE"
    assert mdl == "gemini-3.1-flash-lite"
    assert len(calls) == 3
    assert fake_secret not in buf.getvalue(), "API key leaked in logs!"

    # 5. Total failure -> fail-safe (None, "") and zero key leakage
    buf2 = io.StringIO()
    with mock.patch("engine.thinking_router.requests.post", side_effect=RuntimeError(f"boom key={fake_secret}")), contextlib.redirect_stdout(buf2):
        verdict_fail, mdl_fail = tr.run_thinking_committee("test prompt", keys=[fake_secret])
    assert verdict_fail is None and mdl_fail == ""
    assert fake_secret not in buf2.getvalue(), "API key leaked in exception logs!"
    print("✅ test_thinking_router_parsing_and_failsafe")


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


def test_cli_dry_run():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "htf_sniper.py"), "--dry-run", "--symbols", "XAUUSD", "BTCUSDT"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"htf_sniper.py --dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "V20 HTF SNIPER" in proc.stdout
    print("✅ test_cli_dry_run")


if __name__ == "__main__":
    test_stage1_pass_and_no_lookahead()
    test_stage1_vetoes()
    test_thinking_router_parsing_and_failsafe()
    test_feedback_tracker_htf_cooldown_reset()
    test_cli_dry_run()
    print("\n🎉 ALL V20 HTF SNIPER TESTS PASSED!")
