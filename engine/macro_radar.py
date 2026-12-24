# -*- coding: utf-8 -*-
"""Layer 1: V15.7 Fast Parallel Data & Macro Radar (10-min Cache + Stale US Market Guard + Time-Based Lookback)."""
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
STALE_HOURS_LIMIT = 3.0  # ถ้าแท่งล่าสุดเก่าเกิน 3 ชม. (ตลาดสหรัฐฯ ปิด) ไม่ใช้เป็นสัญญาณ Shock ใหม่
TH_TZ = timezone(timedelta(hours=7))

CROSS_ASSETS = {
    "GOLD": "GC=F",
    "OIL": "CL=F",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "SP500": "^GSPC",
    "QQQ": "QQQ",
    "NVDA": "NVDA",
}

RSS_FEEDS = [
    "https://news.google.com/rss/search?q=gold+price+OR+crude+oil+OR+Federal+Reserve+OR+US+dollar+OR+tariff+when:2d&hl=en-US&gl=US&ceid=US:en",
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
    "https://news.google.com/rss/search?q=nvidia+OR+Iran+OR+sanction+OR+bitcoin+OR+CPI+OR+FOMC+when:1d&hl=en-US&gl=US&ceid=US:en",
]


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df.dropna()


def _price_hours_ago(close_series: pd.Series, last_ts_utc: pd.Timestamp, hours: int, fallback_offset: int) -> float:
    """Return closing price at or just before (last_ts_utc - hours) so sparse US-session assets don't look 3.5 days back."""
    try:
        idx = pd.to_datetime(close_series.index)
        idx_utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        target = last_ts_utc - pd.Timedelta(hours=hours)
        prior = close_series.iloc[(idx_utc <= target).nonzero()[0]]
        if len(prior) > 0:
            return float(prior.iloc[-1])
    except Exception:
        pass
    pos = max(0, len(close_series) - fallback_offset)
    return float(close_series.iloc[pos])


def _compute_asset_metrics(df: pd.DataFrame, now_utc: datetime | None = None) -> dict | None:
    if df is None or len(df) < 6 or "Close" not in df.columns:
        return None
    close = df["Close"].dropna()
    if len(close) < 6:
        return None

    now_dt = now_utc or datetime.now(timezone.utc)
    last_ts = pd.Timestamp(close.index[-1])
    last_ts_utc = last_ts.tz_localize("UTC") if last_ts.tzinfo is None else last_ts.tz_convert("UTC")
    age_hours = max(0.0, (now_dt - last_ts_utc.to_pydatetime()).total_seconds() / 3600.0)
    is_stale = age_hours > STALE_HOURS_LIMIT

    last = float(close.iloc[-1])
    p1 = float(close.iloc[-2])
    p4 = _price_hours_ago(close, last_ts_utc, hours=4, fallback_offset=5)
    p24 = _price_hours_ago(close, last_ts_utc, hours=24, fallback_offset=24)

    chg_1h = 0.0 if is_stale else (round(((last - p1) / p1) * 100.0, 2) if p1 else 0.0)
    chg_4h = 0.0 if is_stale else (round(((last - p4) / p4) * 100.0, 2) if p4 else 0.0)
    chg_24h = round(((last - p24) / p24) * 100.0, 2) if p24 else 0.0

    return {
        "price": round(last, 2),
        "chg_1h": chg_1h,
        "chg_4h": chg_4h,
        "chg_24h": chg_24h,
        "age_hours": round(age_hours, 1),
        "is_stale": is_stale,
    }


def _fetch_one_asset(name: str, ticker: str):
    try:
        df = _clean_df(yf.download(ticker, period="5d", interval="1h", progress=False))
        return name, _compute_asset_metrics(df)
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
    oil = snap.get("OIL", {}) or {}
    dxy = snap.get("DXY", {}) or {}
    us10y = snap.get("US10Y", {}) or {}
    vix = snap.get("VIX", {}) or {}

    if not oil.get("is_stale") and (oil.get("chg_4h", 0) >= 1.5 or oil.get("chg_24h", 0) >= 3.0):
        shocks.append(f"OIL_SURGE (+{oil.get('chg_4h')}% 4h / +{oil.get('chg_24h')}% 24h -> Bullish Gold)")
    if not dxy.get("is_stale"):
        if dxy.get("chg_4h", 0) <= -0.35:
            shocks.append(f"DXY_DROP ({dxy.get('chg_4h')}% 4h -> Weak USD Bullish Gold/BTC)")
        elif dxy.get("chg_4h", 0) >= 0.35:
            shocks.append(f"DXY_SPIKE (+{dxy.get('chg_4h')}% 4h -> Strong USD Headwind for Gold)")
    if not us10y.get("is_stale"):
        if us10y.get("chg_4h", 0) <= -1.2:
            shocks.append(f"US10Y_DROP ({us10y.get('chg_4h')}% 4h -> Lower Yields Bullish Gold)")
        elif us10y.get("chg_4h", 0) >= 1.5:
            shocks.append(f"US10Y_SPIKE (+{us10y.get('chg_4h')}% 4h -> Higher Yields Bearish Gold)")
    if not vix.get("is_stale") and (vix.get("price", 0) >= 20.0 or vix.get("chg_4h", 0) >= 5.0):
        shocks.append(f"VIX_FEAR (VIX={vix.get('price')} / {vix.get('chg_4h')}% 4h -> Safe-Haven Gold)")
    qqq = snap.get("QQQ", {}) or {}
    nvda = snap.get("NVDA", {}) or {}
    if not qqq.get("is_stale") and abs(float(qqq.get("chg_4h", 0) or 0)) >= 1.5:
        lbl = "TECH_SELLOFF" if float(qqq.get("chg_4h", 0)) < 0 else "TECH_SURGE"
        shocks.append(f"{lbl} (QQQ {qqq.get('chg_4h'):+}% 4h / NVDA {nvda.get('chg_4h', 0):+}% 4h)")
    elif not nvda.get("is_stale") and abs(float(nvda.get("chg_4h", 0) or 0)) >= 3.0:
        lbl = "NVDA_SHOCK_DOWN" if float(nvda.get("chg_4h", 0)) < 0 else "NVDA_SHOCK_UP"
        shocks.append(f"{lbl} (NVDA {nvda.get('chg_4h'):+}% 4h)")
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
        "headlines": headlines[:14],
    }
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(world, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return world
