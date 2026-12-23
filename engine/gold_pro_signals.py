# -*- coding: utf-8 -*-
"""V14 Gold Pro Signal Engine (Ported from GitHub: Verso NY ORB + AgentFxTrading Judas Sweep + SMC FVG/BOS + FF Calendar)."""
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

TH_TZ = timezone(timedelta(hours=7))


def get_gold_session_info(now_utc: datetime | None = None) -> dict:
    """Detect current Gold session / ICT Killzone & Rollover Spread Block."""
    now_utc = now_utc or datetime.now(timezone.utc)
    hm = now_utc.hour + now_utc.minute / 60.0

    # Gold daily rollover / thin liquidity break (~21:00-22:59 UTC / 04:00-05:59 TH)
    rollover_blocked = 21.0 <= hm < 23.0

    if 0.0 <= hm < 6.0:
        session = "ASIAN_RANGE"
        killzone = False
    elif 7.0 <= hm < 10.0:
        session = "LONDON_KILLZONE"
        killzone = True
    elif 12.5 <= hm < 16.5:
        session = "NY_OVERLAP_KILLZONE"
        killzone = True
    elif 16.5 <= hm < 21.0:
        session = "NY_AFTERNOON"
        killzone = False
    else:
        session = "OFF_SESSION"
        killzone = False

    return {
        "utc_time": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "th_time": now_utc.astimezone(TH_TZ).strftime("%Y-%m-%d %H:%M TH"),
        "session": session,
        "in_killzone": killzone,
        "rollover_blocked": rollover_blocked,
    }


def check_usd_high_impact_news(window_mins: int = 45) -> list[str]:
    """Check ForexFactory weekly calendar for USD High-Impact events near current time."""
    alerts = []
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=8)
        if r.status_code != 200:
            return alerts
        now_utc = datetime.now(timezone.utc)
        for ev in r.json():
            if ev.get("country") == "USD" and ev.get("impact") == "High":
                raw_dt = str(ev.get("date", "")).replace("Z", "+00:00")
                if not raw_dt:
                    continue
                ev_dt = datetime.fromisoformat(raw_dt)
                diff_min = (ev_dt - now_utc).total_seconds() / 60.0
                if -window_mins <= diff_min <= window_mins:
                    alerts.append(f"{ev.get('title')} ({diff_min:+.0f}m)")
    except Exception:
        pass
    return alerts


def analyze_gold_pro(df: pd.DataFrame, symbol: str = "XAUUSD", interval: str = "1h", strategy: str = "ALL_PRO") -> dict:
    """Compute Asian Range Judas Sweep, NY Opening Range Breakout (13:00 UTC), and SMC FVG/BOS."""
    sess = get_gold_session_info()
    news_alerts = check_usd_high_impact_news(window_mins=45)
    result = {
        **sess,
        "strategy": strategy,
        "usd_red_news": news_alerts,
        "asian_high": None,
        "asian_low": None,
        "ny_orb_high": None,
        "ny_orb_low": None,
        "smc_signals": [],
        "pro_triggers": [],
    }

    if df is None or len(df) < 30:
        return result

    d = df.copy()
    for col in ("open", "high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["dt_th"] = pd.to_datetime(d["time"], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close", "dt_th"]).reset_index(drop=True)
    if len(d) < 25:
        return result

    d["dt_utc"] = d["dt_th"] - pd.Timedelta(hours=7)
    closed = d.iloc[-2]
    prev1 = d.iloc[-3]
    prev2 = d.iloc[-4]
    today_utc = closed["dt_utc"].date()
    today_df = d[d["dt_utc"].dt.date == today_utc]

    # 1. Asian Range (00:00 - 06:00 UTC) & Judas Sweep
    asian_df = today_df[(today_df["dt_utc"].dt.hour >= 0) & (today_df["dt_utc"].dt.hour < 6)]
    if not asian_df.empty and closed["dt_utc"].hour >= 7:
        ah = float(asian_df["high"].max())
        al = float(asian_df["low"].min())
        result["asian_high"] = round(ah, 2)
        result["asian_low"] = round(al, 2)
        buf = max(0.8, (ah - al) * 0.05)

        if strategy in ("ALL_PRO", "ASIAN_JUDAS_SWEEP"):
            if float(closed["high"]) >= ah + buf and float(closed["close"]) < ah and float(closed["close"]) < float(closed["open"]):
                result["pro_triggers"].append("JUDAS_SWEEP_SELL")
            if float(closed["low"]) <= al - buf and float(closed["close"]) > al and float(closed["close"]) > float(closed["open"]):
                result["pro_triggers"].append("JUDAS_SWEEP_BUY")

    # 2. NY Opening Range Breakout (Auto EDT 13:00 UTC / EST 14:00 UTC via America/New_York)
    try:
        from zoneinfo import ZoneInfo
        ny_offset_h = int((datetime.now(ZoneInfo("America/New_York")).utcoffset() or timedelta(hours=-5)).total_seconds() // 3600)
        ny_open_utc_h = 9 - ny_offset_h  # 09:00 NY -> 13 UTC (EDT) or 14 UTC (EST)
    except Exception:
        ny_open_utc_h = 13
    ny_open_df = today_df[today_df["dt_utc"].dt.hour == ny_open_utc_h]
    if not ny_open_df.empty and (ny_open_utc_h + 1) <= closed["dt_utc"].hour <= (ny_open_utc_h + 5):
        ny_h = float(ny_open_df["high"].max())
        ny_l = float(ny_open_df["low"].min())
        result["ny_orb_high"] = round(ny_h, 2)
        result["ny_orb_low"] = round(ny_l, 2)
        if strategy in ("ALL_PRO", "SESSION_ORB_NY"):
            if float(closed["close"]) > ny_h and float(prev1["close"]) <= ny_h:
                result["pro_triggers"].append("NY_ORB_UP")
            elif float(closed["close"]) < ny_l and float(prev1["close"]) >= ny_l:
                result["pro_triggers"].append("NY_ORB_DOWN")

    # 3. SMC Lite: Fair Value Gap (FVG) & Break of Structure (BOS)
    if float(closed["low"]) > float(prev2["high"]):
        result["smc_signals"].append("FVG_BULL")
    elif float(closed["high"]) < float(prev2["low"]):
        result["smc_signals"].append("FVG_BEAR")

    swing_win = d.iloc[-22:-2]
    if not swing_win.empty:
        if float(closed["close"]) > float(swing_win["high"].max()):
            result["smc_signals"].append("BOS_UP")
        elif float(closed["close"]) < float(swing_win["low"].min()):
            result["smc_signals"].append("BOS_DOWN")

    return result
