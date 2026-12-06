"""Fetch external market context: Crypto Funding Rate / OI / Fear&Greed and Gold Macro (DXY, US10Y)."""

from __future__ import annotations

from typing import Any
import requests

from plugins.preprocessing import PreprocessingPlugin


class MarketContextPreprocessor(PreprocessingPlugin):
    """Add derivatives sentiment for crypto and macro pressure (DXY/US10Y) for gold."""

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

        return result
