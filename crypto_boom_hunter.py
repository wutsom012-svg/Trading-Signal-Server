# -*- coding: utf-8 -*-
"""V15.2 Crypto Squeeze & Sweep Hunter (BTCUSDT / SOLUSDT 15m):
Formula 1: LIQUIDITY_SWEEP (ช้อนไส้ RR สูง 1:8 Cap + Trailing Stop @ 1.5R)
Formula 2: SQUEEZE_IGNITION (เกาะจรวด Vol >= 2.8x ระเบิด 1:6 Cap + Trailing Stop @ 1.5R)
Sends directly to BOOM_CHAT_ID (with fallback to TELEGRAM_CHAT_ID).
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "cache" / "crypto_boom_state.json"
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
TH_TZ = timezone(timedelta(hours=7))

CSV_HEADERS = [
    "ref_id", "record_id", "timestamp", "mode", "interval", "symbol",
    "scenario", "entry_price", "target_price", "stop_loss", "confidence",
    "rr", "model_name", "status", "pnl_pct", "closed_at", "chart_path",
]


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"last_sent_ts": {}}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def has_open_crypto_boom(symbol: str) -> bool:
    if not INDEX_CSV.exists():
        return False
    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "mode" not in df.columns or "status" not in df.columns:
            return False
        m = (
            (df["mode"].astype(str).str.lower() == "crypto_boom")
            & (df["symbol"].astype(str).str.upper() == symbol.upper())
            & (df["status"].astype(str).str.upper() == "PENDING")
        )
        return bool(m.any())
    except Exception:
        return False


def fetch_crypto_candles(symbol: str, interval: str = "15m", limit: int = 150) -> pd.DataFrame:
    try:
        from crypto_data.getter import Config as GetterConfig, get_candles
        GetterConfig.SYMBOL = symbol
        GetterConfig.INTERVAL = interval
        df = get_candles(interval=interval, limit=limit)
        if df is not None and len(df) >= 50:
            return df
    except Exception:
        pass

    # Fallback directly to OKX Spot Candles (zero US geo-block)
    bar_map = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H"}
    inst = f"{symbol[:-4]}-USDT" if symbol.endswith("USDT") else symbol
    r = requests.get(
        "https://www.okx.com/api/v5/market/candles",
        params={"instId": inst, "bar": bar_map.get(interval, "15m"), "limit": str(min(limit, 300))},
        timeout=12,
    )
    payload = r.json()
    if payload.get("code") != "0" or not payload.get("data"):
        return pd.DataFrame()
    rows = []
    for c in reversed(payload["data"]):
        dt_th = datetime.fromtimestamp(int(c[0]) / 1000, tz=timezone.utc).astimezone(TH_TZ).strftime("%Y-%m-%d %H:%M:%S")
        rows.append({
            "time": dt_th,
            "open": float(c[1]),
            "high": float(c[2]),
            "low": float(c[3]),
            "close": float(c[4]),
            "volume": float(c[5]),
        })
    return pd.DataFrame(rows)


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def detect_crypto_boom_setup(df: pd.DataFrame, futures: dict, strategy: str = "BOTH") -> dict:
    """Detect Formula 1 (LIQUIDITY_SWEEP) or Formula 2 (SQUEEZE_IGNITION)."""
    d = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)
    if len(d) < 60:
        return {"matched": False, "reason": "ข้อมูลไม่พอ"}

    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["rsi14"] = _calc_rsi(d["close"], 14)
    d["atr"] = _calc_atr(d, 14)

    closed = d.iloc[-2]
    live = d.iloc[-1]
    win20 = d.iloc[-22:-2]
    avg_vol = max(float(win20["volume"].mean()), 1e-9)

    c_o, c_h, c_l, c_c, c_v = float(closed["open"]), float(closed["high"]), float(closed["low"]), float(closed["close"]), float(closed["volume"])
    c_ema20, c_ema50 = float(closed["ema20"]), float(closed["ema50"])
    c_rsi, c_atr = float(closed["rsi14"]), float(closed["atr"])
    vol_x = round(c_v / avg_vol, 2)

    live_v_x = round(float(live["volume"]) / avg_vol, 2)
    live_body_pct = ((float(live["close"]) - float(live["open"])) / max(float(live["open"]), 1e-9)) * 100.0

    prev20_low = float(win20["low"].min())
    prev20_high = float(win20["high"].max())

    body = abs(c_c - c_o)
    bar_rng = max(c_h - c_l, 1e-9)
    lower_wick = min(c_o, c_c) - c_l
    upper_wick = c_h - max(c_o, c_c)

    fr = float(futures.get("funding_rate") or 0.0)
    oi_chg = futures.get("oi_chg_1h_pct")

    meta = {
        "price": round(float(live["close"]), 2),
        "closed_price": round(c_c, 2),
        "vol_x": vol_x,
        "live_vol_x": live_v_x,
        "rsi": round(c_rsi, 1),
        "atr": round(c_atr, 4),
        "ema20": round(c_ema20, 2),
        "ema50": round(c_ema50, 2),
        "prev20_low": round(prev20_low, 2),
        "prev20_high": round(prev20_high, 2),
    }

    # ==========================================================
    # FORMULA 2: SQUEEZE_IGNITION (เกาะจรวด Vol ระเบิด >= 2.8x)
    # ตรวจก่อนเพราะถ้าแท่งระเบิดมาแล้วคือโมเมนตัมแรงสุด
    # ==========================================================
    if strategy in ("BOTH", "SQUEEZE_IGNITION"):
        # 2A) Closed-bar explosion
        body_pct = ((c_c - c_o) / max(c_o, 1e-9)) * 100.0
        close_pos = (c_c - c_l) / bar_rng

        if vol_x >= 2.8 and body_pct >= 0.45 and close_pos >= 0.65 and c_c > c_ema20 and fr < 0.00030:
            reasons = [f"Vol ระเบิด {vol_x}x (แท่งเขียว +{body_pct:.2f}% ทะลุ EMA20)"]
            if fr <= 0.00005:
                reasons.append(f"Funding ต่ำ/ติดลบ ({fr*100:+.4f}%) -> Short โดนบีบ")
            if oi_chg is not None and oi_chg <= -0.8:
                reasons.append(f"OI ยุบ {oi_chg:+.2f}% 1h -> ล้างพอร์ตฝั่ง Short จริง")
            sl_dist = min(max(c_atr * 1.25, c_c * 0.0055), c_c * 0.0135)
            return {
                "matched": True,
                "formula": "SQUEEZE_IGNITION",
                "trigger": f"SQUEEZE_ROCKET_UP_VOL{vol_x}X",
                "side": "UP",
                "entry": round(float(live["close"]), 2),
                "sl_dist": sl_dist,
                "cap_rr": 6.0,
                "reasons": reasons,
                "meta": meta,
            }

        if vol_x >= 2.8 and body_pct <= -0.45 and close_pos <= 0.35 and c_c < c_ema20 and fr > -0.00025:
            reasons = [f"Vol ระเบิดขาลง {vol_x}x (แท่งแดง {body_pct:.2f}% หลุด EMA20)"]
            if fr >= 0.00008:
                reasons.append(f"Funding สูง ({fr*100:+.4f}%) -> Long โดนเท")
            if oi_chg is not None and oi_chg <= -0.8:
                reasons.append(f"OI ยุบ {oi_chg:+.2f}% 1h -> ล้างพอร์ตฝั่ง Long จริง")
            sl_dist = min(max(c_atr * 1.25, c_c * 0.0055), c_c * 0.0135)
            return {
                "matched": True,
                "formula": "SQUEEZE_IGNITION",
                "trigger": f"SQUEEZE_FLUSH_DOWN_VOL{vol_x}X",
                "side": "DOWN",
                "entry": round(float(live["close"]), 2),
                "sl_dist": sl_dist,
                "cap_rr": 6.0,
                "reasons": reasons,
                "meta": meta,
            }

        # 2B) Extreme Live-bar early catch (กันพลาดจรวดกลางแท่งที่พุ่งแรงมาก)
        l_c = float(live["close"])
        if live_v_x >= 3.8 and abs(live_body_pct) >= 0.85:
            l_side = "UP" if live_body_pct > 0 else "DOWN"
            if (l_side == "UP" and l_c > c_ema20) or (l_side == "DOWN" and l_c < c_ema20):
                sl_dist = min(max(c_atr * 1.35, l_c * 0.0065), l_c * 0.0145)
                return {
                    "matched": True,
                    "formula": "SQUEEZE_IGNITION",
                    "trigger": f"LIVE_ROCKET_{l_side}_VOL{live_v_x}X",
                    "side": l_side,
                    "entry": round(l_c, 2),
                    "sl_dist": sl_dist,
                    "cap_rr": 6.0,
                    "reasons": [
                        f"จรวดกลางแท่ง! Live Vol {live_v_x}x | แท่งพุ่ง {live_body_pct:+.2f}%",
                        f"Funding: {fr*100:+.4f}% ({futures.get('crowding', 'N/A')})",
                    ],
                    "meta": meta,
                }

    # ==========================================================
    # FORMULA 1: LIQUIDITY_SWEEP (ช้อนไส้กวาดสภาพคล่อง RR 1:8)
    # ==========================================================
    if strategy in ("BOTH", "LIQUIDITY_SWEEP"):
        # Bullish Sweep: แทงหลุด Low รอบ 20 แท่งแล้วดึงไส้กลับขึ้นมายืนเหนือ Low (วาง SL พ้นปลายไส้จริง ไม่วางลอยกลางไส้)
        if (
            c_l < prev20_low
            and c_c > prev20_low
            and lower_wick >= max(body * 1.4, c_c * 0.0018)
            and (fr <= 0.00005 or c_rsi <= 42.0 or vol_x >= 1.5)
        ):
            entry_p = round(float(live["close"]), 2)
            raw_sl = c_l * (1.0 - 0.0008)
            raw_dist = entry_p - raw_sl
            if raw_dist <= entry_p * 0.0120:
                sl_dist = max(raw_dist, entry_p * 0.0035)
                reasons = [
                    f"Liquidity Sweep กวาด Low 20 แท่ง ({prev20_low}) แล้วดึงไส้กลับ (ไส้ล่าง {lower_wick/c_c*100:.2f}%)",
                    f"Funding: {fr*100:+.4f}% | RSI: {c_rsi:.1f} | Vol: {vol_x}x",
                ]
                return {
                    "matched": True,
                    "formula": "LIQUIDITY_SWEEP",
                    "trigger": "SWEEP_RECLAIM_UP",
                    "side": "UP",
                    "entry": entry_p,
                    "sl_dist": sl_dist,
                    "cap_rr": 8.0,
                    "reasons": reasons,
                    "meta": meta,
                }

        # Bearish Sweep: แทงทะลุ High รอบ 20 แท่งแล้วตบไส้กลับลงมาใต้ High (วาง SL พ้นปลายไส้จริง ไม่วางลอยกลางไส้)
        if (
            c_h > prev20_high
            and c_c < prev20_high
            and upper_wick >= max(body * 1.4, c_c * 0.0018)
            and (fr >= 0.00010 or c_rsi >= 62.0 or vol_x >= 1.5)
        ):
            entry_p = round(float(live["close"]), 2)
            raw_sl = c_h * (1.0 + 0.0008)
            raw_dist = raw_sl - entry_p
            if raw_dist <= entry_p * 0.0120:
                sl_dist = max(raw_dist, entry_p * 0.0035)
                reasons = [
                    f"Liquidity Sweep กวาด High 20 แท่ง ({prev20_high}) แล้วตบไส้กลับ (ไส้บน {upper_wick/c_c*100:.2f}%)",
                    f"Funding: {fr*100:+.4f}% | RSI: {c_rsi:.1f} | Vol: {vol_x}x",
                ]
                return {
                    "matched": True,
                    "formula": "LIQUIDITY_SWEEP",
                    "trigger": "SWEEP_REJECT_DOWN",
                    "side": "DOWN",
                    "entry": entry_p,
                    "sl_dist": sl_dist,
                    "cap_rr": 8.0,
                    "reasons": reasons,
                    "meta": meta,
                }

    return {"matched": False, "meta": meta}


def draw_crypto_boom_chart(df: pd.DataFrame, out_path: Path, ref_id: str, symbol: str, formula: str, side: str, entry: float, sl: float, trail_start: float, tp: float):
    import matplotlib
    matplotlib.use("Agg")
    import mplfinance as mpf

    plot_df = df.tail(68).copy()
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
        volume=True,
        figsize=(10, 6.5),
        title=f"{formula} | {symbol} 15m ({side})",
        savefig=dict(fname=str(out_path), dpi=130, bbox_inches="tight"),
    )

    try:
        img = Image.open(out_path).convert("RGB")
        w, h = img.size
        banner_h = 36
        canvas = Image.new("RGB", (w, h + banner_h), color=(15, 23, 42))
        canvas.paste(img, (0, banner_h))
        draw = ImageDraw.Draw(canvas)
        txt = f"[{ref_id}] {formula} | {symbol} ({side}) | Entry:{entry} | SL:{sl} | Trail@1.5R:{trail_start} | Cap:{tp}"
        draw.text((12, 10), txt, fill=(56, 189, 248))
        canvas.save(out_path)
    except Exception:
        pass


def append_crypto_boom_csv(ref_id: str, symbol: str, interval: str, side: str, entry: float, tp: float, sl: float, conf: float, rr: float, model_name: str, chart_rel: str):
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = INDEX_CSV.exists() and INDEX_CSV.stat().st_size > 0
    existing_cols = list(pd.read_csv(INDEX_CSV, nrows=0).columns) if file_exists else CSV_HEADERS

    row = {
        "ref_id": ref_id,
        "record_id": f"CBOOM-{int(time.time())}",
        "timestamp": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "crypto_boom",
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


def run_crypto_boom_hunter(symbols: list[str], interval: str = "15m", strategy: str = "BOTH", cooldown_mins: int = 90, force: bool = False, dry_run: bool = False):
    from boom_hunter import send_boom_telegram
    from engine.cause_effect_memory import recall_relevant_lessons
    from engine.crypto_squeeze_radar import get_crypto_breaking_news, get_futures_metrics
    from engine.oracle_debate import _parallel_oracle_json, _save_oracle_meta

    print("=" * 68, flush=True)
    print(f"⚡ [V15.2 CRYPTO SQUEEZE & SWEEP HUNTER] {symbols} ({interval}) | สูตร: {strategy} | Cooldown: {cooldown_mins}m", flush=True)
    print("=" * 68, flush=True)

    state = load_state()
    news_cache = None

    for raw_sym in symbols:
        symbol = raw_sym.upper().strip()
        if not symbol:
            continue

        if not force and has_open_crypto_boom(symbol):
            print(f"⏸️ [{symbol}] มีไม้ crypto_boom ค้าง PENDING อยู่ -> รอ Trailing Stop ปิดไม้ก่อน", flush=True)
            continue

        last_ts = float((state.get("last_sent_ts") or {}).get(symbol, 0.0))
        elapsed_m = (time.time() - last_ts) / 60.0
        if not force and elapsed_m < cooldown_mins:
            print(f"⏳ [{symbol}] ติด Cooldown ({elapsed_m:.0f}/{cooldown_mins}m) -> ข้าม", flush=True)
            continue

        df = fetch_crypto_candles(symbol, interval=interval, limit=150)
        if df is None or len(df) < 60:
            print(f"⚠️ [{symbol}] โหลดกราฟ 15m ไม่สำเร็จ", flush=True)
            continue

        futures = get_futures_metrics(symbol)
        setup = detect_crypto_boom_setup(df, futures, strategy=strategy)
        meta = setup.get("meta", {})

        print(
            f"🔎 [{symbol} {interval}] ราคา: {meta.get('price')} | Vol: {meta.get('vol_x')}x (Live:{meta.get('live_vol_x')}x) | "
            f"RSI: {meta.get('rsi')} | Funding({futures.get('source')}): {futures.get('funding_pct', 0):+.4f}% | "
            f"OI_1h: {(str(futures.get('oi_chg_1h_pct')) + '%') if futures.get('oi_chg_1h_pct') is not None else 'N/A'} | Signal: {setup.get('trigger', 'NONE')}",
            flush=True,
        )

        if not setup.get("matched"):
            if not force:
                print(f"😴 [{symbol}] ยังไม่มีไส้ Sweep หรือ Vol ระเบิด (>=2.8x) -> ซุ่มรอต่อ", flush=True)
                continue
            # Force-test synthetic setup
            c_price = float(meta.get("price") or 0.0)
            c_atr = float(meta.get("atr") or (c_price * 0.005))
            side = "UP" if c_price >= float(meta.get("ema20") or c_price) else "DOWN"
            setup = {
                "matched": True,
                "formula": "SQUEEZE_IGNITION" if strategy == "SQUEEZE_IGNITION" else "LIQUIDITY_SWEEP",
                "trigger": f"FORCED_TEST_{side}",
                "side": side,
                "entry": round(c_price, 2),
                "sl_dist": max(c_atr * 1.25, c_price * 0.0050),
                "cap_rr": 6.0,
                "reasons": [f"FORCED_TEST | Funding: {futures.get('funding_pct', 0):+.4f}% | Vol: {meta.get('vol_x')}x"],
                "meta": meta,
            }

        # โหลดข่าวคริปโต/เทคสดเฉพาะตอนเจอหน้าเทรด (ประหยัดเวลาตอนตลาดนิ่ง)
        if news_cache is None:
            news_cache = get_crypto_breaking_news(use_cache=True, limit=10)

        side = setup["side"]
        formula = setup["formula"]
        trigger = setup["trigger"]
        entry = float(setup["entry"])
        sl_dist = float(setup["sl_dist"])
        cap_rr = float(setup["cap_rr"])

        _save_oracle_meta(
            symbol,
            {"timestamp_th": datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH"), "shocks": setup["reasons"]},
            {"session": formula, "pro_triggers": [trigger], "usd_red_news": news_cache[:2]},
        )

        memory_txt = recall_relevant_lessons(symbol, limit=5)
        prompt = (
            "You are a Crypto Derivatives & Short-Squeeze Risk Judge (Binance/OKX Futures + Tech/Crypto Catalyst Specialist).\n"
            f"Asset: {symbol} ({interval}) | Formula: {formula} ({trigger}) | Proposed Side: {side}\n"
            f"Setup Reasons: {json.dumps(setup['reasons'], ensure_ascii=False)}\n"
            f"Futures Metrics: {json.dumps(futures, ensure_ascii=False)}\n"
            f"Breaking Crypto/Tech Headlines (last 24h): {json.dumps(news_cache[:8], ensure_ascii=False)}\n"
            f"{memory_txt}\n\n"
            "Verify if this liquidity sweep or volume squeeze has genuine squeeze/news/structure edge worth riding with a Trailing Stop (1.5R -> 6R/8R).\n"
            "Return ONLY valid JSON:\n"
            '{"approve": true, "macro_bias": "BULLISH|BEARISH|NEUTRAL", "avoid_side": "UP|DOWN|NONE", '
            '"confidence": 0.76, "catalyst_th": "ปัจจัยข่าวหรือแรง Squeeze สั้นๆ 1 บรรทัด", "oracle_summary_th": "สรุปแผนลากคำใหญ่ 1-2 บรรทัด"}'
        )
        verdict, winner_mdl = _parallel_oracle_json(prompt, wait_cap=12.0)
        verdict = verdict or {}
        approved = bool(verdict.get("approve", True))
        avoid_side = str(verdict.get("avoid_side", "NONE")).upper()
        conf = round(float(verdict.get("confidence", 0.72) or 0.72), 2)

        if not force and (not approved or avoid_side == side):
            print(f"🛡️ [{symbol}] Oracle Judge สั่งเบรก (approve={approved}, avoid={avoid_side}) -> ยกเลิกไม้", flush=True)
            continue

        if side == "UP":
            sl = round(entry - sl_dist, 2)
            trail_start = round(entry + sl_dist * 1.5, 2)
            tp = round(entry + sl_dist * cap_rr, 2)
        else:
            sl = round(entry + sl_dist, 2)
            trail_start = round(entry - sl_dist * 1.5, 2)
            tp = round(entry - sl_dist * cap_rr, 2)

        sl_pct = round((sl_dist / entry) * 100.0, 2)
        now_str = datetime.now(TH_TZ).strftime("%Y%m%d_%H%M%S")
        tag_short = "SWEEP" if formula == "LIQUIDITY_SWEEP" else "SQZ"
        ref_id = f"REF-{tag_short}-{symbol[:3]}-{now_str}"
        chart_path = BASE_DIR / "charts" / "crypto_boom" / interval / symbol / f"{ref_id}_{symbol}_{side}.png"
        draw_crypto_boom_chart(df, chart_path, ref_id, symbol, formula, side, entry, sl, trail_start, tp)

        formula_th = "🎯 ช้อนไส้ Liquidity Sweep (RR สูง)" if formula == "LIQUIDITY_SWEEP" else "🚀 เกาะจรวด Squeeze Ignition (Vol ระเบิด)"
        dir_icon = "🟢 LONG / BUY" if side == "UP" else "🔴 SHORT / SELL"
        catalyst_th = verdict.get("catalyst_th") or setup["reasons"][0]
        summary_th = verdict.get("oracle_summary_th") or "แรงบีบ Futures + วอลุ่มสอดคล้อง รัน Trailing Stop ลากคำใหญ่"

        caption = (
            f"⚡ CRYPTO SQUEEZE & SWEEP HUNTER (V15.2)\n"
            f"🔖 รหัส: {ref_id}\n"
            f"🪙 คู่เทรด: {symbol} ({interval}) | {dir_icon}\n"
            f"🧪 สูตร: {formula_th}\n"
            f"📊 ข้อมูล Futures ({futures.get('source')}): Funding {futures.get('funding_pct', 0):+.4f}% | OI 1h: {(str(futures.get('oi_chg_1h_pct')) + '%') if futures.get('oi_chg_1h_pct') is not None else 'N/A'} | L/S: {futures.get('ls_ratio') if futures.get('ls_ratio') is not None else 'N/A'}\n"
            f"🔥 ตัวจุดชนวน: {catalyst_th}\n"
            f"🎯 แผน Trailing Stop (รันคำใหญ่):\n"
            f"  • Entry: {entry}\n"
            f"  • SL แคบ: {sl} (-{sl_pct}%)\n"
            f"  • ล็อกทุน + เริ่มลาก SL: {trail_start} (+1.5R)\n"
            f"  • เป้าลากสูงสุด: {tp} (+{cap_rr:.0f}R)\n"
            f"🧠 Oracle ({winner_mdl or 'SqueezeRule'} | Conf {conf}): {summary_th}"
        )

        print("\n" + caption + "\n", flush=True)

        if dry_run:
            print(f"🧪 [DRY RUN] ไม่ส่ง Telegram และไม่บันทึกลง chart_index.csv ({symbol})", flush=True)
            continue

        append_crypto_boom_csv(
            ref_id=ref_id,
            symbol=symbol,
            interval=interval,
            side=side,
            entry=entry,
            tp=tp,
            sl=sl,
            conf=conf,
            rr=cap_rr,
            model_name=winner_mdl or f"{formula.lower()}_v152",
            chart_rel=str(chart_path.relative_to(BASE_DIR)),
        )
        send_boom_telegram(caption, chart_path)

        state.setdefault("last_sent_ts", {})[symbol] = time.time()
        save_state(state)
        print(f"✅ [{symbol}] เปิดไม้ {ref_id} สำเร็จ! ส่งเข้าห้อง VIP + ติดตามด้วย Trailing Stop", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="V15.2 Crypto Squeeze & Sweep Hunter")
    p.add_argument("-s", "--symbols", nargs="+", default=["BTCUSDT", "SOLUSDT"])
    p.add_argument("--interval", default="15m")
    p.add_argument("--strategy", default="BOTH", choices=["BOTH", "LIQUIDITY_SWEEP", "SQUEEZE_IGNITION"])
    p.add_argument("--cooldown", type=int, default=90)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_crypto_boom_hunter(
        symbols=args.symbols,
        interval=args.interval.lower().strip(),
        strategy=args.strategy,
        cooldown_mins=args.cooldown,
        force=args.force,
        dry_run=args.dry_run,
    )
