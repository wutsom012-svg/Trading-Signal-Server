import os
import json
import requests
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
LESSONS_FILE = BASE_DIR / "cache" / "trade_lessons.json"
TH_TZ = timezone(timedelta(hours=7))


def _load_env_vars() -> dict:
    env_vars = dict(os.environ)
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if v and not env_vars.get(k):
                env_vars[k] = v
    return env_vars


def send_feedback_telegram(message: str, chart_path: Path | None = None, override_token: str = "", override_chat_id: str = ""):
    env = _load_env_vars()
    token = (
        override_token
        or env.get("FEEDBACK_BOT_TOKEN")
        or env.get("FEEDBACK_TELEGRAM_BOT_TOKEN")
        or env.get("TELEGRAM_BOT_TOKEN")
        or ""
    ).strip()
    chat_id = (
        override_chat_id
        or env.get("FEEDBACK_CHAT_ID")
        or env.get("FEEDBACK_TELEGRAM_CHAT_ID")
        or env.get("TELEGRAM_CHAT_ID")
        or ""
    ).strip()

    if not token or not chat_id:
        print("⚠️ ไม่พบ FEEDBACK_BOT_TOKEN หรือ FEEDBACK_CHAT_ID ใน .env")
        return False

    try:
        if chart_path and chart_path.exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with chart_path.open("rb") as img_f:
                res = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": message[:1000]},
                    files={"photo": img_f},
                    timeout=15,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            res = requests.post(url, data={"chat_id": chat_id, "text": message}, timeout=15)
        return res.status_code == 200
    except Exception as e:
        print(f"⚠️ ส่ง Telegram Feedback ไม่สำเร็จ: {e}")
        return False


def _stamp_outcome_on_chart(chart_path: Path, outcome: str, pnl_pct: float, hit_time: str):
    if not chart_path.exists():
        return
    try:
        img = Image.open(chart_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, _ = img.size
        badge_bg = (22, 163, 74) if outcome == "WIN" else (220, 38, 38)
        label = f" {outcome} ({pnl_pct:+.2f}%) @ {hit_time} "
        box_w = min(w - 16, max(250, len(label) * 7))
        draw.rectangle([w - box_w - 8, 6, w - 8, 30], fill=badge_bg)
        draw.text((w - box_w - 2, 11), label, fill=(255, 255, 255))
        img.save(chart_path)
    except Exception:
        pass


def _fetch_okx_df(symbol: str, tf: str, limit: int = 300) -> pd.DataFrame | None:
    sym = symbol.upper().strip()
    if sym in {"XAUUSD", "GOLD", "GC=F"} or not sym.endswith("USDT"):
        return None
    bar_map = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "2h": "2H", "4h": "4H", "1d": "1D"}
    bar = bar_map.get(tf.lower())
    if not bar:
        return None
    inst = f"{sym[:-4]}-USDT"
    try:
        r = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": inst, "bar": bar, "limit": str(min(limit, 300))},
            timeout=12,
        )
        payload = r.json()
        if payload.get("code") != "0" or not payload.get("data"):
            return None
        rows = []
        for c in reversed(payload["data"]):
            dt_th = datetime.fromtimestamp(int(c[0]) / 1000, tz=timezone.utc).astimezone(TH_TZ).replace(tzinfo=None)
            rows.append({"time": dt_th, "high": float(c[2]), "low": float(c[3]), "close": float(c[4])})
        return pd.DataFrame(rows)
    except Exception:
        return None


def _get_eval_candles(symbol: str, tf: str) -> pd.DataFrame:
    okx_df = _fetch_okx_df(symbol, tf)
    if okx_df is not None and not okx_df.empty:
        return okx_df
    from crypto_data.getter import Config as GetterConfig, get_candles
    GetterConfig.SYMBOL = symbol
    GetterConfig.INTERVAL = tf
    c_df = get_candles(interval=tf, limit=500)
    c_df["time"] = pd.to_datetime(c_df["time"])
    return c_df


def _record_sl_lesson(
    ref_id: str,
    symbol: str,
    tf: str,
    side: str,
    entry: float,
    sl: float,
    pnl_pct: float,
    sig_time: pd.Timestamp,
    hit_time: str,
    c_df: pd.DataFrame,
):
    """Save a structured SL post-mortem case into cache/trade_lessons.json."""
    try:
        lessons = []
        if LESSONS_FILE.exists():
            lessons = json.loads(LESSONS_FILE.read_text(encoding="utf-8"))
        if any(item.get("ref_id") == ref_id for item in lessons):
            return

        sl_dist_pct = round(abs(entry - sl) / entry * 100.0, 2) if entry else 0.0
        try:
            dur_mins = max(0, int((pd.to_datetime(hit_time) - sig_time).total_seconds() // 60))
        except Exception:
            dur_mins = -1

        trend_tag = "unknown"
        rsi_val = None
        rsi_zone = "neutral"

        past = c_df[c_df["time"] <= sig_time].copy()
        if len(past) >= 20:
            ema20 = float(past["close"].ewm(span=20, adjust=False).mean().iloc[-1])
            trend_tag = "above_ema20" if entry >= ema20 else "below_ema20"

            delta = past["close"].diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rsi_series = (100 - (100 / (1 + gain / loss.replace(0, np.nan)))).fillna(50.0)
            rsi_val = round(float(rsi_series.iloc[-1]), 1)
            if rsi_val >= 65:
                rsi_zone = "overbought"
            elif rsi_val <= 35:
                rsi_zone = "oversold"

        reasons = []
        if side == "up" and trend_tag == "below_ema20":
            reasons.append("counter-trend UP below EMA20 (catching falling knife)")
        elif side == "down" and trend_tag == "above_ema20":
            reasons.append("counter-trend DOWN above EMA20")
        if sl_dist_pct < 0.60:
            reasons.append(f"tight SL ({sl_dist_pct}%) easily swept by noise")
        if 0 <= dur_mins <= 15:
            reasons.append(f"stopped out rapidly in {dur_mins}m (bad timing/momentum against entry)")
        if side == "up" and rsi_zone == "overbought":
            reasons.append(f"chased UP at high RSI ({rsi_val})")
        elif side == "down" and rsi_zone == "oversold":
            reasons.append(f"chased DOWN at low RSI ({rsi_val})")
        if not reasons:
            reasons.append("setup failed structure and hit SL")

        lessons.append({
            "ref_id": ref_id,
            "closed_at": hit_time,
            "symbol": symbol,
            "interval": tf,
            "side": side,
            "pnl_pct": round(pnl_pct, 2),
            "sl_dist_pct": sl_dist_pct,
            "duration_mins": dur_mins,
            "trend_tag": trend_tag,
            "rsi_at_entry": rsi_val,
            "rsi_zone": rsi_zone,
            "lesson": "; ".join(reasons),
        })

        LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LESSONS_FILE.write_text(
            json.dumps(lessons[-100:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"🧠 บันทึกบทเรียน SL ({ref_id}) ลง cache/trade_lessons.json เรียบร้อย")
    except Exception as e:
        print(f"⚠️ บันทึกบทเรียน SL ไม่สำเร็จ: {e}")


def check_and_feedback(notify_telegram: bool = True, override_token: str = "", override_chat_id: str = "") -> dict:
    if not INDEX_CSV.exists():
        return {"checked": 0, "new_closed": 0, "wins": 0, "losses": 0, "pending": 0}

    df = pd.read_csv(INDEX_CSV)
    if df.empty:
        return {"checked": 0, "new_closed": 0, "wins": 0, "losses": 0, "pending": 0}

    for col, default_val in [("status", "PENDING"), ("pnl_pct", 0.0), ("closed_at", "-")]:
        if col not in df.columns:
            df[col] = default_val

    df["status"] = df["status"].fillna("PENDING").astype(str)
    candle_cache = {}
    new_closed_count = 0

    for idx, row in df.iterrows():
        status = str(row["status"]).upper()
        if status != "PENDING":
            continue

        sym = str(row.get("symbol", "BTCUSDT")).upper()
        tf = str(row.get("interval", "5m")).lower()
        entry = float(row.get("entry_price", 0) or 0)
        tp = float(row.get("target_price", 0) or 0)
        sl = float(row.get("stop_loss", 0) or 0)
        ref_id = str(row.get("ref_id", "-"))
        sig_time = pd.to_datetime(row.get("timestamp"))

        if entry <= 0 or tp <= 0 or sl <= 0:
            continue

        side = str(row.get("scenario", "")).lower().strip()
        if side in ("buy", "long"):
            side = "up"
        elif side in ("sell", "short"):
            side = "down"
        elif side not in ("up", "down"):
            if tp > entry and sl < entry:
                side = "up"
            elif tp < entry and sl > entry:
                side = "down"
            else:
                continue
            df.at[idx, "scenario"] = side

        key = (sym, tf)
        if key not in candle_cache:
            try:
                candle_cache[key] = _get_eval_candles(sym, tf)
            except Exception:
                continue

        c_df = candle_cache[key]
        future_bars = c_df[c_df["time"] >= sig_time]

        outcome, hit_time, pnl_pct = None, "-", 0.0
        for _, bar in future_bars.iterrows():
            high_p, low_p, b_time = float(bar["high"]), float(bar["low"]), str(bar["time"])
            if side == "up":
                if low_p <= sl:
                    outcome, pnl_pct, hit_time = "LOSS", ((sl - entry) / entry) * 100.0, b_time
                    break
                if high_p >= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((tp - entry) / entry) * 100.0, b_time
                    break
            elif side == "down":
                if high_p >= sl:
                    outcome, pnl_pct, hit_time = "LOSS", ((entry - sl) / entry) * 100.0, b_time
                    break
                if low_p <= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((entry - tp) / entry) * 100.0, b_time
                    break

        if outcome:
            df.at[idx, "status"] = outcome
            df.at[idx, "pnl_pct"] = round(pnl_pct, 2)
            df.at[idx, "closed_at"] = hit_time
            new_closed_count += 1

            if outcome == "LOSS":
                _record_sl_lesson(ref_id, sym, tf, side, entry, sl, pnl_pct, sig_time, hit_time, c_df)

            chart_rel = str(row.get("chart_path", ""))
            chart_full = BASE_DIR / chart_rel if chart_rel else None
            if chart_full:
                _stamp_outcome_on_chart(chart_full, outcome, pnl_pct, hit_time)

            wins_now = int((df["status"] == "WIN").sum())
            losses_now = int((df["status"] == "LOSS").sum())
            total_done = wins_now + losses_now
            wr = (wins_now / total_done * 100.0) if total_done > 0 else 0.0

            icon = "✅" if outcome == "WIN" else "❌"
            result_th = "ชนะถึงเป้า TP" if outcome == "WIN" else "พลาดโดน SL"
            msg = (
                f"{icon} FEEDBACK ผลลัพธ์สัญญาณ\n"
                f"🔖 รหัสอ้างอิง: {ref_id}\n"
                f"🪙 คู่เทรด: {sym} ({tf}) | ฝั่ง {side.upper()}\n"
                f"📌 ผลลัพธ์: {result_th} ({pnl_pct:+.2f}%)\n"
                f"• Entry: {entry} | TP: {tp} | SL: {sl}\n"
                f"⏰ เวลาปิดไม้ (ไทย): {hit_time}\n"
                f"📊 สถิติสะสม: ชนะ {wins_now} / แพ้ {losses_now} (Win Rate: {wr:.1f}%)"
            )
            print("\n" + msg + "\n")
            if notify_telegram:
                send_feedback_telegram(msg, chart_full, override_token, override_chat_id)

    if new_closed_count > 0:
        df.to_csv(INDEX_CSV, index=False)

    return {
        "checked": len(df),
        "new_closed": new_closed_count,
        "wins": int((df["status"] == "WIN").sum()),
        "losses": int((df["status"] == "LOSS").sum()),
        "pending": int((df["status"] == "PENDING").sum()),
    }
