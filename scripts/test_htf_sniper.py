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
    test_no_state_mutation_on_non_trade()
    test_github_step_summary_writer()
    test_feedback_tracker_htf_cooldown_reset()
    test_cli_dry_run()
    print("\n🎉 ALL V20 HTF SNIPER TESTS PASSED!")
