#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verification suite for helper/public_market_context.py (live calls + fail-open fallbacks)."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from helper import public_market_context as pmc

TH_TZ = timezone(timedelta(hours=7))


def _log(msg: str) -> None:
    now_th = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")
    print(f"[{now_th}] {msg}")


def test_live_calls() -> None:
    _log("=== 1. Live Public API Calls ===")

    # 1a. Frankfurter USD/THB
    rate = pmc.get_usd_thb_rate()
    assert isinstance(rate, float) and 15.0 < rate < 60.0, f"Unexpected USD/THB rate: {rate}"
    _log(f"PASS get_usd_thb_rate() -> {rate:.4f} THB/USD")

    # Verify cache file created with UTC+7 timestamp
    assert pmc.CACHE_FILE.exists(), f"Expected cache file at {pmc.CACHE_FILE}"
    cache_data = json.loads(pmc.CACHE_FILE.read_text(encoding="utf-8"))
    assert "usd_thb_rate" in cache_data, "usd_thb_rate missing from cache"
    assert str(cache_data["usd_thb_rate"].get("updated_at_th", "")).endswith(" TH"), "Cache timestamp not in UTC+7 TH"

    # 1b. Nager.Date US Market Holidays
    today_hol, today_name = pmc.is_us_market_holiday()
    assert isinstance(today_hol, bool), f"Expected bool, got {type(today_hol)}"
    assert today_name is None or isinstance(today_name, str)
    _log(f"PASS is_us_market_holiday(today TH) -> ({today_hol}, {today_name!r})")

    xmas_hol, xmas_name = pmc.is_us_market_holiday("2026-12-25")
    assert xmas_hol is True and xmas_name == "Christmas Day", f"Expected Christmas Day, got {(xmas_hol, xmas_name)}"
    _log(f"PASS is_us_market_holiday('2026-12-25') -> ({xmas_hol}, {xmas_name!r})")

    reg_hol, reg_name = pmc.is_us_market_holiday("2026-06-15")
    assert reg_hol is False and reg_name is None, f"Expected non-holiday, got {(reg_hol, reg_name)}"
    _log(f"PASS is_us_market_holiday('2026-06-15') -> ({reg_hol}, {reg_name!r})")

    # 1c. Finlight opt-in: must return [] immediately with zero HTTP calls when FINLIGHT_API_KEY is unset
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("FINLIGHT_API_KEY", None)
        with patch.object(pmc, "_http_post_json", side_effect=AssertionError("Should not call HTTP without key")):
            articles = pmc.get_macro_news_sentiment()
            assert articles == [], f"Expected [] without FINLIGHT_API_KEY, got {articles}"
    _log("PASS get_macro_news_sentiment() without FINLIGHT_API_KEY -> [] (silent, 0 HTTP calls)")

    # 1d. QuickChart Equity Curve URL
    assert pmc.build_quickchart_equity_url([], []) is None
    assert pmc.build_quickchart_equity_url(["12-20"], []) is None

    sample_labels = ["12-20", "12-21", "12-22", "12-23", "12-24", "12-25"]
    sample_cum_r = [1.0, 0.2, 2.0, 1.5, 3.3, 4.8]
    qc_url = pmc.build_quickchart_equity_url(sample_labels, sample_cum_r)
    assert isinstance(qc_url, str) and qc_url.startswith("https://quickchart.io/chart?c="), f"Bad QuickChart URL: {qc_url}"
    decoded = json.loads(urllib.parse.unquote(qc_url.split("?c=", 1)[1]))
    assert decoded["type"] == "line"
    assert decoded["data"]["labels"] == sample_labels
    assert decoded["data"]["datasets"][0]["data"] == sample_cum_r
    _log(f"PASS build_quickchart_equity_url() -> {qc_url}")

    # 1e. QuickChart > 50 points truncation + non-finite guard
    many_labels = [f"#{i}" for i in range(1, 66)]
    many_cum_r = [round(i * 0.25, 2) for i in range(1, 66)]
    many_cum_r[10] = float("nan")
    many_url = pmc.build_quickchart_equity_url(many_labels, many_cum_r)
    assert many_url is not None
    decoded_many = json.loads(urllib.parse.unquote(many_url.split("?c=", 1)[1]))
    assert len(decoded_many["data"]["labels"]) == 50
    assert len(decoded_many["data"]["datasets"][0]["data"]) == 50
    assert decoded_many["data"]["labels"][-1] == "#65"
    _log("PASS build_quickchart_equity_url() truncates to latest 50 points and skips NaN")

    # 1f. Shadow context 1-liner
    shadow_line = pmc.format_shadow_context_line()
    assert f"USD/THB {rate:.2f}" in shadow_line, f"Shadow line missing USD/THB: {shadow_line}"
    assert "\n" not in shadow_line, "Shadow context must be a single line"
    _log(f"PASS format_shadow_context_line() -> {shadow_line}")


def test_timeout_and_fail_open_fallbacks() -> None:
    _log("=== 2. Timeout / 429 / 5xx / JSON Fail-Open Fallback Tests ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cache = Path(tmpdir) / "public_api_cache.json"
        with patch.object(pmc, "CACHE_FILE", tmp_cache):
            # 2a. Timeout with NO cache -> returns None / (False, None) / [] without raising
            with patch.object(pmc, "_http_get_json", side_effect=socket.timeout("simulated timeout")):
                assert pmc.get_usd_thb_rate() is None
                assert pmc.is_us_market_holiday("2026-12-25") == (False, None)
            _log("PASS Timeout with empty cache -> fail-open None / (False, None)")

            # 2b. HTTP 429 & malformed JSON with NO cache -> fail-open
            err_429 = urllib.error.HTTPError(pmc.FRANKFURTER_URL, 429, "Too Many Requests", {}, None)
            with patch.object(pmc, "_http_get_json", side_effect=err_429):
                assert pmc.get_usd_thb_rate() is None
            with patch.object(pmc, "_http_get_json", side_effect=json.JSONDecodeError("bad", "", 0)):
                assert pmc.is_us_market_holiday("2026-12-25") == (False, None)
            _log("PASS HTTP 429 & JSONDecodeError with empty cache -> fail-open")

            # 2c. Seed expired (stale) cache entries and verify timeout returns Stale Cache
            stale_ts = time.time() - (40 * 86400)  # 40 days old (expired for all TTLs)
            stale_cache = {
                "usd_thb_rate": {
                    "ts": stale_ts,
                    "updated_at_th": "2026-11-01 10:00:00 TH",
                    "value": 34.56,
                },
                "us_holidays_2026": {
                    "ts": stale_ts,
                    "updated_at_th": "2026-11-01 10:00:00 TH",
                    "value": [
                        {"date": "2026-12-25", "name": "Christmas Day", "global": True},
                    ],
                },
                "finlight:Fed OR CPI OR Gold OR Bitcoin:3": {
                    "ts": stale_ts,
                    "updated_at_th": "2026-11-01 10:00:00 TH",
                    "value": [
                        {
                            "title": "Stale Fed Headline",
                            "sentiment": "negative",
                            "confidence": 0.88,
                            "score": -0.88,
                            "source": "reuters.com",
                            "published_at": "2026-11-01T03:00:00Z",
                            "link": "https://example.com/fed",
                        }
                    ],
                },
            }
            tmp_cache.write_text(json.dumps(stale_cache), encoding="utf-8")

            with patch.object(pmc, "_http_get_json", side_effect=TimeoutError("simulated timeout")):
                stale_rate = pmc.get_usd_thb_rate()
                assert stale_rate == 34.56, f"Expected stale USD/THB 34.56, got {stale_rate}"
                stale_hol = pmc.is_us_market_holiday("2026-12-25")
                assert stale_hol == (True, "Christmas Day"), f"Expected stale holiday, got {stale_hol}"
            _log("PASS Timeout with stale cache -> returned stale USD/THB (34.56) & US Holiday")

            # 2d. Finlight opt-in: timeout returns stale cache; live mock parses v3 schema
            with patch.dict(os.environ, {"FINLIGHT_API_KEY": "test-dummy-key"}, clear=False):
                with patch.object(pmc, "_http_post_json", side_effect=TimeoutError("finlight timeout")):
                    stale_news = pmc.get_macro_news_sentiment()
                    assert len(stale_news) == 1 and stale_news[0]["title"] == "Stale Fed Headline"
                _log("PASS Finlight timeout with stale cache -> returned stale articles")

                mock_v3_resp = {
                    "articles": [
                        {
                            "title": "Gold climbs as CPI cools",
                            "sentiment": {"label": "positive", "confidence": 0.91},
                            "source": {"domain": "reuters.com", "type": "newswire"},
                            "publishedAt": "2026-12-25T10:00:00Z",
                            "link": "https://reuters.com/gold",
                        },
                        {
                            "title": "Fed signals cautious stance",
                            "sentiment": {"label": "neutral", "confidence": 0.65},
                            "source": {"domain": "bloomberg.com", "type": "newswire"},
                            "publishedAt": "2026-12-25T09:00:00Z",
                            "link": "https://bloomberg.com/fed",
                        },
                    ]
                }
                with patch.object(pmc, "_http_post_json", return_value=mock_v3_resp):
                    fresh_news = pmc.get_macro_news_sentiment(query="Gold OR Fed", limit=3)
                    assert len(fresh_news) == 2
                    assert fresh_news[0]["sentiment"] == "positive"
                    assert fresh_news[0]["score"] == 0.91
                    assert fresh_news[1]["score"] == 0.0
                _log("PASS Finlight v3 POST mock -> parsed headline + sentiment score cleanly")

                # 500 error with no cache for a new query -> []
                err_500 = urllib.error.HTTPError(pmc.FINLIGHT_SEARCH_URL, 500, "Server Error", {}, None)
                with patch.object(pmc, "_http_post_json", side_effect=err_500):
                    assert pmc.get_macro_news_sentiment(query="UncachedQuery", limit=2) == []
                _log("PASS Finlight HTTP 500 with empty cache -> [] (fail-open)")

            # 2e. Shadow context line fail-open when every backend raises
            with patch.object(pmc, "get_usd_thb_rate", side_effect=RuntimeError("boom")):
                assert pmc.format_shadow_context_line() == ""
            _log("PASS format_shadow_context_line() fail-open on unexpected error -> ''")


def main() -> int:
    test_live_calls()
    test_timeout_and_fail_open_fallbacks()
    _log("=== ALL PUBLIC MARKET CONTEXT TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
