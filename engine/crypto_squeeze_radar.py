# -*- coding: utf-8 -*-
"""V15.2 Crypto Squeeze Radar: US-Safe Futures Metrics (OKX -> Hyperliquid -> Gate -> Binance) + Breaking Crypto/Tech RSS."""
import concurrent.futures
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
NEWS_CACHE_FILE = BASE_DIR / "cache" / "crypto_news_cache.json"
NEWS_TTL_SEC = 300
TH_TZ = timezone(timedelta(hours=7))

CRYPTO_RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=Bitcoin+OR+Solana+OR+crypto+OR+short+squeeze+OR+quantum+OR+Anthropic+OR+SEC+OR+ETF+when:1d&hl=en-US&gl=US&ceid=US:en",
]


def _base_coin(symbol: str) -> str:
    s = symbol.upper().strip()
    for suf in ("USDT", "USD", "PERP"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[:-len(suf)]
    return s


def _fetch_okx_futures(coin: str) -> dict | None:
    inst_id = f"{coin}-USDT-SWAP"
    out = {"source": "OKX", "funding_rate": None, "open_interest_usd": None, "oi_chg_1h_pct": None, "ls_ratio": None}
    try:
        r_fr = requests.get(
            "https://www.okx.com/api/v5/public/funding-rate",
            params={"instId": inst_id},
            timeout=6,
        )
        j_fr = r_fr.json()
        if j_fr.get("code") == "0" and j_fr.get("data"):
            out["funding_rate"] = float(j_fr["data"][0].get("fundingRate", 0.0))

        r_oi = requests.get(
            "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume",
            params={"ccy": coin, "period": "1H"},
            timeout=6,
        )
        j_oi = r_oi.json()
        if j_oi.get("code") == "0" and j_oi.get("data") and len(j_oi["data"]) >= 2:
            # OKX returns newest first: [ts, oi_usd, vol_usd]
            oi_now = float(j_oi["data"][0][1])
            oi_prev = float(j_oi["data"][1][1])
            out["open_interest_usd"] = round(oi_now, 0)
            if oi_prev > 0:
                out["oi_chg_1h_pct"] = round(((oi_now - oi_prev) / oi_prev) * 100.0, 2)

        r_ls = requests.get(
            "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio",
            params={"ccy": coin, "period": "1H"},
            timeout=6,
        )
        j_ls = r_ls.json()
        if j_ls.get("code") == "0" and j_ls.get("data"):
            out["ls_ratio"] = round(float(j_ls["data"][0][1]), 2)

        if out["funding_rate"] is not None:
            return out
    except Exception:
        pass
    return None


def _fetch_hyperliquid_futures(coin: str) -> dict | None:
    try:
        r = requests.post(
            "https://api.hyperliquid.xyz/info",
            json={"type": "metaAndAssetCtxs"},
            timeout=6,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        if not isinstance(data, list) or len(data) < 2:
            return None
        universe = data[0].get("universe", [])
        ctxs = data[1]
        for idx, meta in enumerate(universe):
            if str(meta.get("name", "")).upper() == coin and idx < len(ctxs):
                c = ctxs[idx]
                fr = float(c.get("funding", 0.0))
                oi_coins = float(c.get("openInterest", 0.0))
                mark_px = float(c.get("markPx", 0.0))
                return {
                    "source": "Hyperliquid",
                    "funding_rate": fr,
                    "open_interest_usd": round(oi_coins * mark_px, 0) if mark_px else None,
                    "oi_chg_1h_pct": None,
                    "ls_ratio": None,
                }
    except Exception:
        pass
    return None


def _fetch_gate_futures(coin: str) -> dict | None:
    try:
        r = requests.get(f"https://api.gateio.ws/api/v4/futures/usdt/contracts/{coin}_USDT", timeout=6)
        if r.status_code != 200:
            return None
        d = r.json()
        if "funding_rate" in d:
            return {
                "source": "GateIO",
                "funding_rate": float(d.get("funding_rate", 0.0)),
                "open_interest_usd": None,
                "oi_chg_1h_pct": None,
                "ls_ratio": None,
            }
    except Exception:
        pass
    return None


def get_futures_metrics(symbol: str) -> dict:
    """Fetch Funding Rate, OI change, and Long/Short ratio using US-friendly public exchanges."""
    coin = _base_coin(symbol)
    for fn in (_fetch_okx_futures, _fetch_hyperliquid_futures, _fetch_gate_futures):
        res = fn(coin)
        if res and res.get("funding_rate") is not None:
            fr = res["funding_rate"]
            fr_pct = round(fr * 100.0, 4)
            crowd = "NEUTRAL"
            if fr <= -0.00005:
                crowd = "SHORTS_CROWDED (พร้อม Short Squeeze)"
            elif fr >= 0.00015:
                crowd = "LONGS_CROWDED (พร้อม Long Flush)"
            res["funding_pct"] = fr_pct
            res["crowding"] = crowd
            return res
    return {
        "source": "NONE",
        "funding_rate": 0.0,
        "funding_pct": 0.0,
        "open_interest_usd": None,
        "oi_chg_1h_pct": None,
        "ls_ratio": None,
        "crowding": "UNAVAILABLE",
    }


def _fetch_one_rss(url: str) -> list[str]:
    out = []
    try:
        r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return out
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:6]:
            title = (item.findtext("title") or "").strip()
            if title:
                out.append(title)
    except Exception:
        pass
    return out


def get_crypto_breaking_news(use_cache: bool = True, limit: int = 10) -> list[str]:
    if use_cache and NEWS_CACHE_FILE.exists():
        try:
            cached = json.loads(NEWS_CACHE_FILE.read_text(encoding="utf-8"))
            if (time.time() - float(cached.get("ts", 0))) <= NEWS_TTL_SEC:
                return list(cached.get("headlines", []))[:limit]
        except Exception:
            pass

    headlines = []
    seen = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_one_rss, u) for u in CRYPTO_RSS_FEEDS]
        for fut in futs:
            for h in fut.result():
                if h not in seen:
                    seen.add(h)
                    headlines.append(h)

    try:
        NEWS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        NEWS_CACHE_FILE.write_text(
            json.dumps({
                "ts": time.time(),
                "updated_th": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH"),
                "headlines": headlines[:15],
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return headlines[:limit]
