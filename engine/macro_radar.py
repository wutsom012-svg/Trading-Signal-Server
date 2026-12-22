# -*- coding: utf-8 -*-
"""Layer 1: Fast Parallel Data & Macro Radar (10-min Cache + Concurrent yfinance/RSS)."""
import concurrent.futures
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_FILE = BASE_DIR / "cache" / "world_snapshot_cache.json"
CACHE_TTL_SEC = 600  # แคช 10 นาที ไม่ต้องโหลดซ้ำระหว่าง Gold กับ BTC
TH_TZ = timezone(timedelta(hours=7))

CROSS_ASSETS = {
    "GOLD": "GC=F",
    "OIL": "CL=F",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "SP500": "^GSPC",
}

RSS_FEEDS = [
    "https://news.google.com/rss/search?q=gold+price+OR+crude+oil+OR+Federal+Reserve+OR+US+dollar+OR+tariff+when:2d&hl=en-US&gl=US&ceid=US:en",
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
]


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df.dropna()


def _fetch_one_asset(name: str, ticker: str):
    try:
        df = _clean_df(yf.download(ticker, period="5d", interval="1h", progress=False))
        if len(df) < 25:
            return name, None
        close = df["Close"]
        last = float(close.iloc[-1])
        p1 = float(close.iloc[-2])
        p4 = float(close.iloc[-5])
        p24 = float(close.iloc[-24])
        return name, {
            "price": round(last, 2),
            "chg_1h": round(((last - p1) / p1) * 100.0, 2) if p1 else 0.0,
            "chg_4h": round(((last - p4) / p4) * 100.0, 2) if p4 else 0.0,
            "chg_24h": round(((last - p24) / p24) * 100.0, 2) if p24 else 0.0,
        }
    except Exception:
        return name, None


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


def detect_macro_shocks(snap: dict) -> list[str]:
    shocks = []
    oil = snap.get("OIL", {})
    dxy = snap.get("DXY", {})
    us10y = snap.get("US10Y", {})
    vix = snap.get("VIX", {})

    if oil.get("chg_4h", 0) >= 1.5 or oil.get("chg_24h", 0) >= 3.0:
        shocks.append(f"OIL_SURGE (+{oil.get('chg_4h')}% 4h / +{oil.get('chg_24h')}% 24h -> Bullish Gold)")
    if dxy.get("chg_4h", 0) <= -0.35:
        shocks.append(f"DXY_DROP ({dxy.get('chg_4h')}% 4h -> Weak USD Bullish Gold/BTC)")
    elif dxy.get("chg_4h", 0) >= 0.35:
        shocks.append(f"DXY_SPIKE (+{dxy.get('chg_4h')}% 4h -> Strong USD Headwind for Gold)")
    if us10y.get("chg_4h", 0) <= -1.2:
        shocks.append(f"US10Y_DROP ({us10y.get('chg_4h')}% 4h -> Lower Yields Bullish Gold)")
    elif us10y.get("chg_4h", 0) >= 1.5:
        shocks.append(f"US10Y_SPIKE (+{us10y.get('chg_4h')}% 4h -> Higher Yields Bearish Gold)")
    if vix.get("price", 0) >= 20.0 or vix.get("chg_4h", 0) >= 5.0:
        shocks.append(f"VIX_FEAR (VIX={vix.get('price')} / {vix.get('chg_4h')}% 4h -> Safe-Haven Gold)")
    return shocks


def get_world_snapshot(use_cache: bool = True) -> dict:
    if use_cache and CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if (time.time() - float(cached.get("cached_ts", 0))) <= CACHE_TTL_SEC:
                return cached
        except Exception:
            pass

    snap = {}
    headlines = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        asset_futs = [ex.submit(_fetch_one_asset, n, t) for n, t in CROSS_ASSETS.items()]
        rss_futs = [ex.submit(_fetch_one_rss, u) for u in RSS_FEEDS]
        for fut in asset_futs:
            name, data = fut.result()
            if data:
                snap[name] = data
        seen = set()
        for fut in rss_futs:
            for h in fut.result():
                if h not in seen:
                    seen.add(h)
                    headlines.append(h)

    world = {
        "cached_ts": time.time(),
        "timestamp_th": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH"),
        "assets": snap,
        "shocks": detect_macro_shocks(snap),
        "headlines": headlines[:10],
    }
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(world, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return world
