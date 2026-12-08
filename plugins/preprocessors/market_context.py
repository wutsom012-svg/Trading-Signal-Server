"""Fetch external market context: Crypto Funding Rate / OI / Fear&Greed, Gold Macro (DXY, US10Y), and Past SL Lessons."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
from typing import Any
import requests

from plugins.preprocessing import PreprocessingPlugin

BASE_DIR = Path(__file__).resolve().parent.parent.parent
LESSONS_FILE = BASE_DIR / "cache" / "trade_lessons.json"
TH_TZ = timezone(timedelta(hours=7))


class MarketContextPreprocessor(PreprocessingPlugin):
    """Add derivatives sentiment for crypto, macro pressure for gold, and similar past SL lessons."""

    def _extract_symbol(self, market_data: dict[str, Any]) -> str:
        for key in ("symbol", "ticker"):
            val = market_data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().upper()
        market = market_data.get("market")
        if isinstance(market, dict):
            for key in ("symbol", "ticker"):
                val = market.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip().upper()
        return ""

    def _extract_interval(self, market_data: dict[str, Any]) -> str:
        for key in ("interval", "time_frame"):
            val = market_data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
        market = market_data.get("market")
        if isinstance(market, dict):
            for key in ("current_time_frame", "interval", "time_frame"):
                val = market.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip().lower()
        return ""

    def _detect_current_tags(self, market_data: dict[str, Any]) -> tuple[str, str]:
        trend_tag, rsi_zone = "unknown", "neutral"
        candles = market_data.get("price_history")
        latest = candles[0] if isinstance(candles, list) and candles else None
        if isinstance(latest, dict):
            close_p = latest.get("close")
            ema20 = latest.get("EMA20") or latest.get("ema20")
            rsi = latest.get("rsi") or latest.get("RSI")
            try:
                if close_p is not None and ema20 is not None:
                    trend_tag = "above_ema20" if float(close_p) >= float(ema20) else "below_ema20"
            except (TypeError, ValueError):
                pass
            try:
                if rsi is not None:
                    r = float(rsi)
                    rsi_zone = "overbought" if r >= 65 else "oversold" if r <= 35 else "neutral"
            except (TypeError, ValueError):
                pass
        return trend_tag, rsi_zone

    def _is_recent_lesson(self, closed_at: Any, max_age_hours: int = 72) -> bool:
        if not closed_at or str(closed_at).strip() in {"-", ""}:
            return False
        try:
            dt = datetime.fromisoformat(str(closed_at).strip().replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(TH_TZ).replace(tzinfo=None)
            now_th = datetime.now(TH_TZ).replace(tzinfo=None)
            return (now_th - dt).total_seconds() <= max_age_hours * 3600
        except Exception:
            return False

    def _load_similar_sl_lessons(
        self,
        symbol: str,
        market_data: dict[str, Any],
        top_k: int = 2,
        max_age_hours: int = 72,
    ) -> list[dict[str, Any]]:
        if not LESSONS_FILE.exists():
            return []
        try:
            lessons = json.loads(LESSONS_FILE.read_text(encoding="utf-8"))
            if not isinstance(lessons, list) or not lessons:
                return []
        except Exception:
            return []

        cur_interval = self._extract_interval(market_data)
        cur_trend, cur_rsi_zone = self._detect_current_tags(market_data)
        scored = []
        for idx, item in enumerate(lessons):
            if str(item.get("symbol", "")).upper() != symbol:
                continue
            if not self._is_recent_lesson(item.get("closed_at"), max_age_hours=max_age_hours):
                continue

            score = 4
            item_tf = str(item.get("interval", "")).lower()
            if cur_interval and item_tf == cur_interval:
                score += 2
            if cur_trend != "unknown" and item.get("trend_tag") == cur_trend:
                score += 2
            if item.get("rsi_zone") == cur_rsi_zone:
                score += 1
            scored.append((score, idx, item))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_items = [x[2] for x in scored[:top_k] if x[0] >= 6]
        return [
            {
                "closed_at": it.get("closed_at"),
                "side": it.get("side"),
                "interval": it.get("interval"),
                "pnl_pct": it.get("pnl_pct"),
                "trend_tag": it.get("trend_tag"),
                "rsi_at_entry": it.get("rsi_at_entry"),
                "lesson": it.get("lesson"),
            }
            for it in top_items
        ]

    def _fetch_okx_derivatives(self, symbol: str) -> dict[str, Any]:
        base = symbol[:-4] if symbol.endswith("USDT") else symbol
        inst_id = f"{base}-USDT-SWAP"
        out: dict[str, Any] = {"exchange": "OKX", "inst_id": inst_id}

        try:
            r = requests.get(
                "https://www.okx.com/api/v5/public/funding-rate",
                params={"instId": inst_id},
                timeout=8,
            )
            data = r.json().get("data") or []
            if data:
                fr = float(data[0].get("fundingRate", 0.0))
                fr_pct = round(fr * 100.0, 4)
                out["funding_rate_pct"] = fr_pct
                if fr_pct >= 0.03:
                    out["funding_bias"] = "crowded_long (high squeeze/pullback risk)"
                elif fr_pct <= -0.02:
                    out["funding_bias"] = "crowded_short (short squeeze risk)"
                else:
                    out["funding_bias"] = "neutral"
        except Exception:
            pass

        try:
            r = requests.get(
                "https://www.okx.com/api/v5/public/open-interest",
                params={"instType": "SWAP", "instId": inst_id},
                timeout=8,
            )
            data = r.json().get("data") or []
            if data:
                out["open_interest_coin"] = round(float(data[0].get("oiCcy", 0.0)), 2)
        except Exception:
            pass

        return out

    def _fetch_fear_and_greed(self) -> dict[str, Any]:
        try:
            r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=6)
            data = r.json().get("data") or []
            if data:
                return {
                    "value": int(data[0]["value"]),
                    "classification": data[0]["value_classification"],
                }
        except Exception:
            pass
        return {}

    def _fetch_gold_macro(self) -> dict[str, Any]:
        macro: dict[str, Any] = {}
        try:
            import yfinance as yf

            for label, ticker in (("dxy", "DX-Y.NYB"), ("us10y", "^TNX")):
                hist = yf.Ticker(ticker).history(period="5d", interval="1h")
                if hist is not None and len(hist) >= 2:
                    latest = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2])
                    chg_pct = ((latest - prev) / prev * 100.0) if prev else 0.0
                    macro[label] = {
                        "price": round(latest, 3),
                        "change_1h_pct": round(chg_pct, 3),
                        "direction": "up" if chg_pct > 0.05 else "down" if chg_pct < -0.05 else "flat",
                    }
        except Exception:
            pass
        return macro

    def transform(self, market_data: dict[str, Any]) -> dict[str, Any]:
        symbol = self._extract_symbol(market_data)
        result: dict[str, Any] = {"status": "ok", "symbol": symbol or "UNKNOWN"}

        is_gold = symbol in {"XAUUSD", "GOLD", "GC=F"} or "PAXG" in symbol
        is_crypto = symbol.endswith("USDT")

        if is_crypto:
            result["derivatives"] = self._fetch_okx_derivatives(symbol)
            fng = self._fetch_fear_and_greed()
            if fng:
                result["fear_and_greed"] = fng

        if is_gold:
            macro = self._fetch_gold_macro()
            if macro:
                result["gold_macro"] = macro
                result["macro_note"] = "DXY or US10Y rising sharply usually pressures Gold downward."

        past_lessons = self._load_similar_sl_lessons(symbol, market_data, top_k=2, max_age_hours=72)
        if past_lessons:
            result["past_sl_lessons"] = past_lessons

        return result
