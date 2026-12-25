# -*- coding: utf-8 -*-
"""V15.6 Macro Boom Hunter: Parallel leg for XAUUSD (1h) waiting for high-impact Macro Shocks + Trailing Stop."""
import argparse
import csv
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
STATE_FILE = CACHE_DIR / "boom_state.json"
NEWS_INTEL_FILE = CACHE_DIR / "news_intel.json"
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
TH_TZ = timezone(timedelta(hours=7))

CSV_HEADERS = [
    "ref_id", "record_id", "timestamp", "mode", "interval", "symbol",
    "scenario", "entry_price", "target_price", "stop_loss", "confidence",
    "rr", "model_name", "status", "pnl_pct", "closed_at", "chart_path",
    "pnl_usd", "fee_usd", "balance_after",
]


def load_env_vars() -> dict:
    env = dict(os.environ)
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if v and not env.get(k):
                env[k] = v
    return env


def format_vip_position_sizing(entry: float, sl: float) -> str:
    """Compute realistic capped Position Sizing for VIP Telegram alerts."""
    env = load_env_vars()
    try:
        portfolio = float(env.get("PORTFOLIO_USDT", 100.0))
        risk_pct = float(env.get("RISK_PCT", 2.0))
        lev = float(env.get("TRADE_LEVERAGE", 5.0))
    except (TypeError, ValueError):
        portfolio, risk_pct, lev = 100.0, 2.0, 5.0

    sl_ratio = max(abs(entry - sl) / max(entry, 1e-9), 1e-5)
    risk_usd = portfolio * (risk_pct / 100.0)
    raw_notional = risk_usd / sl_ratio
    max_notional = portfolio * lev
    notional = min(raw_notional, max_notional)
    margin = notional / max(lev, 1.0)
    actual_risk = notional * sl_ratio
    return (
        f"💰 ขนาดไม้ (พอร์ต ${portfolio:.0f} | {lev:g}x): "
        f"ขนาด ${notional:.1f} | Margin ${margin:.1f} | เสี่ยงจริง ~${actual_risk:.2f}"
    )


def get_boom_telegram_creds() -> tuple[str, str, bool]:
    """Return (token, chat_id, is_fallback). Uses BOOM_CHAT_ID first, falls back to TELEGRAM_CHAT_ID."""
    env = load_env_vars()
    token = (env.get("BOOM_BOT_TOKEN") or env.get("TELEGRAM_BOT_TOKEN") or "").strip()
    boom_chat = (env.get("BOOM_CHAT_ID") or "").strip()
    if boom_chat:
        return token, boom_chat, False
    fallback_chat = (env.get("TELEGRAM_CHAT_ID") or "").strip()
    return token, fallback_chat, True


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("last_sent_ts", {})
                data.setdefault("last_analyzed", {})
                return data
        except Exception:
            pass
    return {"last_sent_ts": {}, "last_analyzed": {}}


def _normalize_news_key(title: str) -> str:
    """Strip ticking countdown tags like (+40m), (-5m), (+2h 15m) so calendar events dedup cleanly."""
    import re as _re
    t = _re.sub(r"\s*\([+-]?\d+\s*[mh](?:\s*\d+\s*[mh])?\)\s*$", "", str(title or "").strip(), flags=_re.IGNORECASE)
    return _re.sub(r"\s+", " ", t).strip().lower()


def save_news_intel(source_tag: str, items: list[str], max_items: int = 30) -> bool:
    """Silently persist breaking headlines to cache/news_intel.json (deduping countdown ticks)."""
    clean = [str(x).strip() for x in (items or []) if str(x).strip()]
    if not clean:
        return False
    data = {"updated_th": "", "items": []}
    if NEWS_INTEL_FILE.exists():
        try:
            old = json.loads(NEWS_INTEL_FILE.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("items"), list):
                data = old
        except Exception:
            pass
    existing_keys = {_normalize_news_key(e.get("title", "")) for e in data["items"] if isinstance(e, dict)}
    now_th = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M TH")
    added = 0
    for title in clean:
        key = _normalize_news_key(title)
        if not key or key in existing_keys:
            continue
        data["items"].append({"time_th": now_th, "source": source_tag, "title": title})
        existing_keys.add(key)
        added += 1
    if added == 0:
        return False
    data["updated_th"] = now_th
    data["items"] = data["items"][-max_items:]
    NEWS_INTEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    NEWS_INTEL_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def save_state(state: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def has_open_boom_trade(symbol: str) -> bool:
    if not INDEX_CSV.exists():
        return False
    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "mode" not in df.columns or "status" not in df.columns:
            return False
        m = (
            (df["mode"].astype(str).str.lower() == "macro_boom")
            & (df["symbol"].astype(str).str.upper() == symbol.upper())
            & (df["status"].astype(str).str.upper() == "PENDING")
        )
        return bool(m.any())
    except Exception:
        return False


def score_macro_boom(world: dict, gold_pro: dict) -> dict:
    """Evaluate cross-asset macro alignment for a high-conviction Gold boom."""
    assets = world.get("assets", {}) or {}
    dxy = assets.get("DXY", {}) or {}
    us10y = assets.get("US10Y", {}) or {}
    oil = assets.get("OIL", {}) or {}
    vix = assets.get("VIX", {}) or {}
    qqq = assets.get("QQQ", {}) or {}
    nvda = assets.get("NVDA", {}) or {}
    red_news = gold_pro.get("usd_red_news", []) or []

    bull_score, bear_score = 0.0, 0.0
    bull_reasons, bear_reasons = [], []

    dxy_4h = float(dxy.get("chg_4h", 0.0) or 0.0)
    if not dxy.get("is_stale"):
        if dxy_4h <= -0.30:
            bull_score += 1.5
            bull_reasons.append(f"DXY ร่วงแรง ({dxy_4h:+.2f}% 4h)")
        elif dxy_4h >= 0.30:
            bear_score += 1.5
            bear_reasons.append(f"DXY พุ่งแรง ({dxy_4h:+.2f}% 4h)")

    y_4h = float(us10y.get("chg_4h", 0.0) or 0.0)
    if not us10y.get("is_stale"):
        if y_4h <= -1.00:
            bull_score += 1.5
            bull_reasons.append(f"US10Y ร่วง ({y_4h:+.2f}% 4h)")
        elif y_4h >= 1.20:
            bear_score += 1.5
            bear_reasons.append(f"US10Y พุ่ง ({y_4h:+.2f}% 4h)")

    oil_4h = float(oil.get("chg_4h", 0.0) or 0.0)
    oil_24h = float(oil.get("chg_24h", 0.0) or 0.0)
    if not oil.get("is_stale") and (oil_4h >= 1.50 or oil_24h >= 3.00):
        bull_score += 1.0
        bull_reasons.append(f"น้ำมันพุ่ง ({oil_4h:+.2f}% 4h / {oil_24h:+.2f}% 24h)")

    vix_p = float(vix.get("price", 0.0) or 0.0)
    vix_4h = float(vix.get("chg_4h", 0.0) or 0.0)
    if not vix.get("is_stale") and (vix_p >= 20.0 or vix_4h >= 5.0):
        bull_score += 1.0
        bull_reasons.append(f"VIX ตื่นกลัว ({vix_p:.1f} / {vix_4h:+.1f}% 4h)")

    qqq_4h = float(qqq.get("chg_4h", 0.0) or 0.0)
    nvda_4h = float(nvda.get("chg_4h", 0.0) or 0.0)
    if not qqq.get("is_stale") and qqq_4h <= -1.50 and dxy_4h < 0.30:
        bull_score += 0.5
        bull_reasons.append(f"หุ้นเทคร่วง Risk-Off (QQQ {qqq_4h:+.2f}% / NVDA {nvda_4h:+.2f}% 4h)")
    elif not nvda.get("is_stale") and nvda_4h <= -3.00 and dxy_4h < 0.30:
        bull_score += 0.5
        bull_reasons.append(f"NVDA ช็อกแรง ({nvda_4h:+.2f}% 4h -> หนุนทองหลบภัย)")

    if red_news:
        if bull_score >= bear_score and bull_score > 0:
            bull_score += 1.0
            bull_reasons.append(f"ข่าวแดง USD: {red_news[0]}")
        elif bear_score > bull_score:
            bear_score += 1.0
            bear_reasons.append(f"ข่าวแดง USD: {red_news[0]}")

    if bull_score >= bear_score and bull_score > 0:
        side, score, reasons = "UP", bull_score, bull_reasons
    elif bear_score > bull_score:
        side, score, reasons = "DOWN", bear_score, bear_reasons
    else:
        side, score, reasons = "NONE", 0.0, []

    return {
        "side": side,
        "score": round(score, 2),
        "factor_count": len(reasons),
        "reasons": reasons,
        "bull_score": round(bull_score, 2),
        "bear_score": round(bear_score, 2),
    }


def draw_boom_chart(df: pd.DataFrame, out_path: Path, ref_id: str, symbol: str, side: str, entry: float, sl: float, trail_start: float, tp: float):
    import matplotlib
    matplotlib.use("Agg")
    import mplfinance as mpf

    plot_df = df.tail(72).copy()
    plot_df["time"] = pd.to_datetime(plot_df["time"])
    plot_df = plot_df.set_index("time")
    rename_map = {c: c.capitalize() for c in ("open", "high", "low", "close", "volume") if c in plot_df.columns}
    plot_df = plot_df.rename(columns=rename_map)

    hlines = dict(
        hlines=[entry, sl, trail_start, tp],
        colors=["#facc15", "#ef4444", "#38bdf8", "#22c55e"],
        linestyle=["-", "--", ":", "-."],
        linewidths=[1.4, 1.4, 1.2, 1.4],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mpf.plot(
        plot_df,
        type="candle",
        style="nightclouds",
        hlines=hlines,
        ema=(20, 50),
        volume=False,
        figsize=(10, 6),
        title=f"MACRO BOOM HUNTER | {symbol} 1H ({side})",
        savefig=dict(fname=str(out_path), dpi=130, bbox_inches="tight"),
    )

    try:
        img = Image.open(out_path).convert("RGB")
        w, h = img.size
        banner_h = 36
        canvas = Image.new("RGB", (w, h + banner_h), color=(18, 20, 28))
        canvas.paste(img, (0, banner_h))
        draw = ImageDraw.Draw(canvas)
        txt = f"[{ref_id}] MACRO_BOOM 1H | {symbol} ({side}) | Entry:{entry} | SL:{sl} | Trail@1.5R:{trail_start} | Cap5R:{tp}"
        draw.text((12, 10), txt, fill=(250, 204, 21))
        canvas.save(out_path)
    except Exception:
        pass


def append_boom_csv(ref_id: str, symbol: str, interval: str, side: str, entry: float, tp: float, sl: float, conf: float, rr: float, model_name: str, chart_rel: str):
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = INDEX_CSV.exists() and INDEX_CSV.stat().st_size > 0
    existing_cols = list(pd.read_csv(INDEX_CSV, nrows=0).columns) if file_exists else CSV_HEADERS

    row = {
        "ref_id": ref_id,
        "record_id": f"BOOM-{int(time.time())}",
        "timestamp": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "macro_boom",
        "interval": interval,
        "symbol": symbol,
        "scenario": side,
        "entry_price": entry,
        "target_price": tp,
        "stop_loss": sl,
        "confidence": conf,
        "rr": rr,
        "model_name": model_name,
        "status": "PENDING",
        "pnl_pct": 0.0,
        "closed_at": "-",
        "chart_path": chart_rel,
    }
    with INDEX_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=existing_cols, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def send_boom_telegram(caption: str, chart_path: Path | None) -> bool:
    token, chat_id, is_fallback = get_boom_telegram_creds()
    if not token or not chat_id:
        print("⚠️ ไม่พบ TELEGRAM_BOT_TOKEN หรือ BOOM_CHAT_ID/TELEGRAM_CHAT_ID", flush=True)
        return False

    if is_fallback:
        caption = caption + "\n\nℹ️ [Fallback -> ห้องหลัก | เพิ่ม GitHub Secret BOOM_CHAT_ID เพื่อแยกห้อง VIP]"

    try:
        if chart_path and chart_path.exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with chart_path.open("rb") as f:
                r = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": caption[:1020]},
                    files={"photo": f},
                    timeout=20,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            r = requests.post(url, data={"chat_id": chat_id, "text": caption}, timeout=20)
        ok = r.status_code == 200
        dest = "ห้องหลัก (Fallback)" if is_fallback else "ห้อง VIP (BOOM_CHAT_ID)"
        print(f"📨 [MACRO BOOM] ส่งเข้า Telegram {dest}: {'สำเร็จ' if ok else f'ล้มเหลว HTTP {r.status_code}'}", flush=True)
        return ok
    except Exception as e:
        print(f"⚠️ [MACRO BOOM] ส่ง Telegram ไม่สำเร็จ: {e}", flush=True)
        return False


def run_boom_hunter(symbol: str = "XAUUSD", interval: str = "1h", cooldown_mins: int = 360, force: bool = False, dry_run: bool = False):
    from crypto_data.getter import Config as GetterConfig, get_candles
    from engine.gold_pro_signals import analyze_gold_pro, check_usd_high_impact_news
    from engine.macro_radar import get_world_snapshot
    from engine.oracle_debate import _parallel_oracle_json, _save_oracle_meta
    from engine.cause_effect_memory import recall_relevant_lessons
    from helper.risk_guard import check_daily_loss_only, check_portfolio_cap, compute_market_regime, get_htf_trend_state

    print("=" * 68, flush=True)
    print(f"💥 [V15.6 MACRO BOOM HUNTER] สแกน {symbol} ({interval}) | Cooldown: {cooldown_mins}m | Force={force}", flush=True)
    print("=" * 68, flush=True)

    world = get_world_snapshot(use_cache=True)
    if not dry_run:
        _usd_red_news = check_usd_high_impact_news(window_mins=45)
        save_news_intel("gold_macro", list(_usd_red_news[:4]) + list(world.get("headlines", [])[:6]))
        try:
            from engine.news_cause_effect import capture_news_events
            _nce_added = capture_news_events(list(_usd_red_news[:4]) + list(world.get("headlines", [])[:10]), world_snapshot=world, source_tag="gold_macro")
            if _nce_added:
                print(f"🧠 [NEWS DB] เก็บข่าวเหตุ-ผลใหม่ {_nce_added} รายการพร้อม Cross-Asset Snapshot แล้ว", flush=True)
        except Exception as _nce_err:
            print(f"⚠️ [NEWS DB] ข้ามการบันทึกเหตุ-ผล: {_nce_err}", flush=True)

    if not force:
        ok_cap, cap_msg = check_portfolio_cap()
        if not ok_cap:
            print(f"⏸️ [MACRO BOOM] ข้าม: {cap_msg}", flush=True)
            return
        ok_dl, dl_msg = check_daily_loss_only()
        if not ok_dl:
            print(f"🛑 [MACRO BOOM] ข้าม: {dl_msg}", flush=True)
            return

    if not force and has_open_boom_trade(symbol):
        print(f"⏸️ [MACRO BOOM] มีไม้ {symbol} สถานะ PENDING ค้างอยู่แล้ว -> รอ Trailing Stop ปิดไม้ก่อน", flush=True)
        return

    state = load_state()
    last_ts = float((state.get("last_sent_ts") or {}).get(symbol, 0.0))
    elapsed_m = (time.time() - last_ts) / 60.0
    if not force and elapsed_m < cooldown_mins:
        print(f"⏳ [MACRO BOOM] ติด Cooldown ({elapsed_m:.0f}/{cooldown_mins}m) -> ข้ามรอบนี้", flush=True)
        return

    GetterConfig.SYMBOL = symbol
    GetterConfig.INTERVAL = interval
    df = get_candles(interval=interval, limit=220)
    if df is None or len(df) < 60:
        print("⚠️ [MACRO BOOM] ข้อมูลกราฟไม่พอ", flush=True)
        return

    regime = compute_market_regime(df)
    candle_time = str(regime.get("candle_time", ""))
    htf_tf, htf_dir = get_htf_trend_state(symbol, interval)
    gold_pro = analyze_gold_pro(df, symbol=symbol, interval=interval, strategy="ALL_PRO")

    if not force and gold_pro.get("rollover_blocked"):
        print(f"🚫 [MACRO BOOM] บล็อกช่วง Rollover สเปรดถ่าง ({gold_pro.get('th_time')})", flush=True)
        return

    macro_eval = score_macro_boom(world, gold_pro)
    side = macro_eval["side"]
    score = macro_eval["score"]
    factors = macro_eval["factor_count"]
    smc_sigs = list(gold_pro.get("smc_signals", [])) + list(gold_pro.get("pro_triggers", []))

    print(
        f"🌍 [MACRO BOOM] แท่ง: {candle_time} | ราคา: {regime['price']} | 4H: {htf_dir} | ADX: {regime['adx']} | "
        f"MacroScore: {score} ({side}, {factors} ปัจจัย) | Triggers: {smc_sigs or ['NONE']}",
        flush=True,
    )

    if not force:
        if side == "NONE" or factors < 2 or score < 2.5:
            print("😴 [MACRO BOOM] ตลาดโลกยังสงบ (ปัจจัยมหภาคไม่ครบ 2 ตัว) -> ซุ่มรอต่อไป", flush=True)
            return
        if (side == "UP" and htf_dir == "DOWN") or (side == "DOWN" and htf_dir == "UP"):
            print(f"🚫 [MACRO BOOM] ทิศ Macro ({side}) ขัดกับเทรนด์ใหญ่ {htf_tf} ({htf_dir}) -> ข้าม", flush=True)
            return

        up_struct = any(s in smc_sigs for s in ("BOS_UP", "NY_ORB_UP", "FVG_BULL", "JUDAS_SWEEP_BUY")) or (regime["adx"] >= 22 and regime["ema_20_50_dir"] == "UP")
        dn_struct = any(s in smc_sigs for s in ("BOS_DOWN", "NY_ORB_DOWN", "FVG_BEAR", "JUDAS_SWEEP_SELL")) or (regime["adx"] >= 22 and regime["ema_20_50_dir"] == "DOWN")
        if (side == "UP" and not up_struct) or (side == "DOWN" and not dn_struct):
            print("🚫 [MACRO BOOM] มหภาคมาแล้ว แต่โครงสร้างกราฟ 1H ยังไม่คอนเฟิร์ม -> รอแท่งถัดไป", flush=True)
            return

        if candle_time and (state.get("last_analyzed") or {}).get(symbol) == candle_time:
            print(f"⏭️ [MACRO BOOM] แท่ง {candle_time} ให้ Oracle วิเคราะห์ไปแล้ว -> ข้ามเพื่อไม่เปลืองคีย์", flush=True)
            return
    else:
        if side == "NONE":
            side = "UP" if htf_dir == "UP" else "DOWN"
            macro_eval["reasons"] = macro_eval["reasons"] or [f"FORCED_TEST (HTF:{htf_dir})"]

    _save_oracle_meta(symbol, world, gold_pro, mode="macro_boom")
    memory_txt = recall_relevant_lessons(symbol, limit=5)
    prompt = (
        "You are the Chief Macro Boom Risk Judge for XAUUSD (1H Trailing Stop Trend-Following).\n"
        f"Proposed Boom Direction: {side} | Macro Score: {score} | Reasons: {macro_eval['reasons']}\n"
        "Verify if this is a genuine macro breakout worth riding with a 1.8 ATR Stop-Loss and 1.5R->5R Trailing Stop.\n"
        "Return ONLY valid JSON:\n"
        '{"approve": true, "macro_bias": "BULLISH|BEARISH|NEUTRAL", "avoid_side": "UP|DOWN|NONE", '
        '"confidence": 0.78, "cause_effect_chain": "เหตุ -> ผล สั้นๆ 1 บรรทัด", "oracle_summary_th": "สรุปแผนรันเทรนด์ 2 บรรทัด"}\n\n'
        f"Cross-Assets: {json.dumps(world.get('assets', {}), ensure_ascii=False)}\n"
        f"Headlines: {json.dumps(world.get('headlines', [])[:6], ensure_ascii=False)}\n"
        f"Gold Pro: {json.dumps(gold_pro, ensure_ascii=False)}\n"
        f"{memory_txt}"
    )
    verdict, winner_mdl = _parallel_oracle_json(prompt, wait_cap=12.0)
    verdict = verdict or {}
    avoid_side = str(verdict.get("avoid_side", "NONE")).upper()
    approved = bool(verdict.get("approve", True))
    conf = round(float(verdict.get("confidence", 0.75) or 0.75), 2)

    if not dry_run and candle_time:
        state.setdefault("last_analyzed", {})[symbol] = candle_time
        save_state(state)

    if not force and (not approved or avoid_side == side):
        print(f"🛡️ [MACRO BOOM] Oracle Judge สั่งเบรก (approve={approved}, avoid={avoid_side}) -> ยกเลิกไม้", flush=True)
        return

    entry = round(float(regime["price"]), 2)
    atr = float(regime["atr"])
    sl_dist = max(atr * 1.8, entry * 0.0050)
    if side == "UP":
        sl = round(entry - sl_dist, 2)
        trail_start = round(entry + sl_dist * 1.5, 2)
        tp = round(entry + sl_dist * 5.0, 2)
    else:
        sl = round(entry + sl_dist, 2)
        trail_start = round(entry - sl_dist * 1.5, 2)
        tp = round(entry - sl_dist * 5.0, 2)

    sl_pct = round((sl_dist / entry) * 100.0, 2)
    sizing_line = format_vip_position_sizing(entry, sl)
    now_str = datetime.now(TH_TZ).strftime("%Y%m%d_%H%M%S")
    ref_id = f"REF-BOOM-1H-{now_str}"
    chart_path = BASE_DIR / "charts" / "macro_boom" / interval / symbol / f"{ref_id}_{symbol}_{side}.png"
    draw_boom_chart(df, chart_path, ref_id, symbol, side, entry, sl, trail_start, tp)

    chain = verdict.get("cause_effect_chain") or " + ".join(macro_eval["reasons"])
    summary_th = verdict.get("oracle_summary_th") or "ปัจจัยมหภาคสอดคล้องกับโครงสร้าง 1H/4H พร้อมรันเทรนด์คำใหญ่"
    dir_icon = "🚀 BUY (ขาขึ้น)" if side == "UP" else "🩸 SELL (ขาลง)"

    caption = (
        f"💥 MACRO BOOM HUNTER (V15.6) — รอบใหญ่มาแล้ว!\n"
        f"🔖 รหัส: {ref_id}\n"
        f"🥇 สินทรัพย์: {symbol} ({interval}) | {dir_icon}\n"
        f"🌍 ปัจจัยโลก ({factors} ข้อ | คะแนน {score}):\n"
        + "\n".join(f"  • {r}" for r in macro_eval["reasons"][:4]) + "\n"
        f"🧠 เหตุ→ผล: {chain}\n"
        f"🎯 แผน Trailing Stop (รันคำใหญ่):\n"
        f"  • Entry: {entry}\n"
        f"  • SL เริ่มต้น: {sl} (-{sl_pct}% | 1.8 ATR)\n"
        f"  • ล็อกทุน + เริ่มลาก SL: {trail_start} (+1.5R)\n"
        f"  • เป้าลากสูงสุด: {tp} (+5.0R)\n"
        f"{sizing_line}\n"
        f"📌 มุมมอง Oracle ({winner_mdl or 'MacroRule'} | Conf {conf}): {summary_th}"
    )

    print("\n" + caption + "\n", flush=True)

    if dry_run:
        print("🧪 [DRY RUN] ไม่ส่ง Telegram, ไม่บันทึก State และไม่บันทึกลง chart_index.csv", flush=True)
        return

    append_boom_csv(
        ref_id=ref_id,
        symbol=symbol,
        interval=interval,
        side=side,
        entry=entry,
        tp=tp,
        sl=sl,
        conf=conf,
        rr=5.0,
        model_name=winner_mdl or "macro_boom_v156",
        chart_rel=str(chart_path.relative_to(BASE_DIR)),
    )
    send_boom_telegram(caption, chart_path)

    state.setdefault("last_sent_ts", {})[symbol] = time.time()
    save_state(state)
    print(f"✅ [MACRO BOOM] เปิดไม้ {ref_id} สำเร็จ! ระบบ Trailing Stop พร้อมติดตามผล", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="V15.6 Macro Boom Hunter")
    p.add_argument("-s", "--symbol", default="XAUUSD")
    p.add_argument("--interval", default="1h")
    p.add_argument("--cooldown", type=int, default=360)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_boom_hunter(
        symbol=args.symbol.upper().strip(),
        interval=args.interval.lower().strip(),
        cooldown_mins=args.cooldown,
        force=args.force,
        dry_run=args.dry_run,
    )
