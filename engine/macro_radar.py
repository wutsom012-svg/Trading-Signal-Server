# -*- coding: utf-8 -*-
"""Layer 1: Data & Macro Radar (Cross-Asset + Breaking News + Macro Shock Detector)."""
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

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


def fetch_cross_asset_snapshot() -> dict:
    snap = {}
    for name, ticker in CROSS_ASSETS.items():
        try:
            df = _clean_df(yf.download(ticker, period="7d", interval="1h", progress=False))
            if len(df) < 25:
                continue
            close = df["Close"]
            last = float(close.iloc[-1])
            p1 = float(close.iloc[-2])
            p4 = float(close.iloc[-5])
            p24 = float(close.iloc[-24])
            snap[name] = {
                "price": round(last, 2),
                "chg_1h": round(((last - p1) / p1) * 100.0, 2) if p1 else 0.0,
                "chg_4h": round(((last - p4) / p4) * 100.0, 2) if p4 else 0.0,
                "chg_24h": round(((last - p24) / p24) * 100.0, 2) if p24 else 0.0,
            }
        except Exception:
            continue
    return snap


def fetch_breaking_headlines(limit: int = 10) -> list[str]:
    headlines = []
    seen = set()
    for url in RSS_FEEDS:
        try:
            r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                if title and title not in seen:
                    seen.add(title)
                    headlines.append(title)
                if len(headlines) >= limit:
                    return headlines
        except Exception:
            continue
    return headlines


def detect_macro_shocks(snap: dict) -> list[str]:
    """Detect high-impact cross-asset shocks (Cause & Effect triggers)."""
    shocks = []
    oil = snap.get("OIL", {})
    dxy = snap.get("DXY", {})
    us10y = snap.get("US10Y", {})
    vix = snap.get("VIX", {})

    if oil.get("chg_4h", 0) >= 1.5 or oil.get("chg_24h", 0) >= 3.0:
        shocks.append(f"OIL_SURGE (+{oil.get('chg_4h')}% 4h / +{oil.get('chg_24h')}% 24h -> Inflation/Geopolitics Bullish Gold)")
    if dxy.get("chg_4h", 0) <= -0.35:
        shocks.append(f"DXY_DROP ({dxy.get('chg_4h')}% 4h -> Weak USD Bullish Gold/BTC)")
    elif dxy.get("chg_4h", 0) >= 0.35:
        shocks.append(f"DXY_SPIKE (+{dxy.get('chg_4h')}% 4h -> Strong USD Headwind for Gold)")
    if us10y.get("chg_4h", 0) <= -1.2:
        shocks.append(f"US10Y_DROP ({us10y.get('chg_4h')}% 4h -> Lower Real Yields Bullish Gold)")
    elif us10y.get("chg_4h", 0) >= 1.5:
        shocks.append(f"US10Y_SPIKE (+{us10y.get('chg_4h')}% 4h -> Higher Yields Bearish Gold)")
    if vix.get("price", 0) >= 20.0 or vix.get("chg_4h", 0) >= 5.0:
        shocks.append(f"VIX_FEAR (VIX={vix.get('price')} / {vix.get('chg_4h')}% 4h -> Safe-Haven Bid for Gold, Caution on BTC)")
    return shocks


def get_world_snapshot() -> dict:
    snap = fetch_cross_asset_snapshot()
    news = fetch_breaking_headlines(limit=10)
    shocks = detect_macro_shocks(snap)
    return {
        "timestamp_th": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH"),
        "assets": snap,
        "shocks": shocks,
        "headlines": news,
    }
