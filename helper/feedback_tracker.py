import os
import json
import requests
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
LESSONS_FILE = BASE_DIR / "cache" / "trade_lessons.json"
SCALP_STATE_FILE = BASE_DIR / "cache" / "scalp_state.json"
LESSONS_DIR = BASE_DIR / "lessons"
WINS_FILE = LESSONS_DIR / "wins.json"
LOSSES_FILE = LESSONS_DIR / "losses.json"
REPORT_FILE = LESSONS_DIR / "ai_review_report.txt"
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


def _safe_load_json_list(path: Path) -> list:
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _reset_scalp_cooldown(symbol: str):
    """Clear cooldown in cache/scalp_state.json for a symbol after a WIN so the bot can catch the next setup immediately."""
    if not SCALP_STATE_FILE.exists():
        return
    try:
        raw = SCALP_STATE_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return
        state = json.loads(raw)
        if not isinstance(state, dict):
            return

        sym_upper = symbol.upper().strip()
        changed = False

        # Remove top-level keys matching the symbol (e.g. "BTCUSDT", "BTCUSDT_5m")
        for k in list(state.keys()):
            if sym_upper in str(k).upper():
                del state[k]
                changed = True

        # Also check common nested dicts (e.g. "cooldowns", "last_signals", "symbols")
        for container_key in ("cooldowns", "last_signals", "symbols", "last_sent", "state"):
            sub = state.get(container_key)
            if isinstance(sub, dict):
                for k in list(sub.keys()):
                    if sym_upper in str(k).upper():
                        del sub[k]
                        changed = True

        if changed:
            SCALP_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"⚡ ปลดล็อก Cooldown ของ {sym_upper} เรียบร้อย (ไม้ล่าสุดชน TP)")
    except Exception as e:
        print(f"⚠️ ปลดล็อก Cooldown ไม่สำเร็จ: {e}")


def _get_paper_config() -> tuple[float, float, float, float]:
    """Return (start_balance, risk_pct, leverage, round_trip_fee_pct)."""
    env = _load_env_vars()
    try:
        start_balance = float(env.get("PORTFOLIO_USDT", 100.0))
    except (TypeError, ValueError):
        start_balance = 100.0
    try:
        risk_pct = float(env.get("RISK_PCT", 2.0))
    except (TypeError, ValueError):
        risk_pct = 2.0
    try:
        leverage = float(env.get("TRADE_LEVERAGE", 5.0))
    except (TypeError, ValueError):
        leverage = 5.0
    try:
        round_trip_fee_pct = float(env.get("PAPER_FEE_PCT", 0.10))  # 0.05% open + 0.05% close
    except (TypeError, ValueError):
        round_trip_fee_pct = 0.10
    return start_balance, risk_pct, leverage, round_trip_fee_pct


def _simulate_trade_usd(
    current_balance: float,
    entry: float,
    sl: float,
    pnl_pct: float,
    risk_pct: float,
    leverage: float,
    round_trip_fee_pct: float,
) -> tuple[float, float, float, float]:
    """Calculate (notional_usd, fee_usd, net_pnl_usd, new_balance) for a closed paper trade."""
    if current_balance <= 0 or entry <= 0:
        return 0.0, 0.0, 0.0, max(0.0, current_balance)

    sl_dist_ratio = abs(entry - sl) / entry
    if sl_dist_ratio <= 1e-6:
        sl_dist_ratio = 0.005

    risk_usd = current_balance * (risk_pct / 100.0)
    raw_notional = risk_usd / sl_dist_ratio
    max_notional = current_balance * leverage
    notional_usd = min(raw_notional, max_notional)

    gross_pnl_usd = notional_usd * (pnl_pct / 100.0)
    fee_usd = notional_usd * (round_trip_fee_pct / 100.0)
    net_pnl_usd = gross_pnl_usd - fee_usd
    new_balance = max(0.0, current_balance + net_pnl_usd)
    return notional_usd, fee_usd, net_pnl_usd, new_balance


def _get_telegram_creds(override_token: str = "", override_chat_id: str = "") -> tuple[str, str]:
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
    return token, chat_id


def send_feedback_telegram(message: str, chart_path: Path | None = None, override_token: str = "", override_chat_id: str = ""):
    token, chat_id = _get_telegram_creds(override_token, override_chat_id)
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


def send_feedback_document(doc_path: Path, caption: str = "", override_token: str = "", override_chat_id: str = ""):
    token, chat_id = _get_telegram_creds(override_token, override_chat_id)
    if not token or not chat_id or not doc_path.exists():
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendDocument"
        with doc_path.open("rb") as f:
            res = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption[:1000]},
                files={"document": (doc_path.name, f, "text/plain")},
                timeout=20,
            )
        return res.status_code == 200
    except Exception as e:
        print(f"⚠️ ส่งไฟล์รายงาน .txt เข้า Telegram ไม่สำเร็จ: {e}")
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
    try:
        from crypto_data.getter import Config as GetterConfig, get_candles
        GetterConfig.SYMBOL = symbol
        GetterConfig.INTERVAL = tf
        c_df = get_candles(interval=tf, limit=500)
        c_df["time"] = pd.to_datetime(c_df["time"])
        return c_df
    except Exception:
        fallback_df = _fetch_okx_df(symbol, "5m")
        if fallback_df is not None and not fallback_df.empty:
            return fallback_df
        raise


def _pick_precision_tf(symbol: str, tf: str, sig_time: pd.Timestamp) -> str:
    """Use 1m/5m candles for crypto outcome tracking so mid-candle TP/SL hits are never skipped."""
    sym = symbol.upper().strip()
    if sym in {"XAUUSD", "GOLD", "GC=F"} or not sym.endswith("USDT"):
        return tf
    now_th = datetime.now(TH_TZ).replace(tzinfo=None)
    age_mins = max(0.0, (now_th - sig_time.to_pydatetime()).total_seconds() / 60.0)
    if age_mins <= 270:
        return "1m"
    if age_mins <= 1400:
        return "5m"
    return "15m" if tf == "10m" else tf


def _record_trade_case(
    outcome: str,
    ref_id: str,
    symbol: str,
    tf: str,
    side: str,
    entry: float,
    tp: float,
    sl: float,
    pnl_pct: float,
    net_pnl_usd: float,
    sig_time: pd.Timestamp,
    hit_time: str,
    c_df: pd.DataFrame,
):
    """Save WIN strengths into lessons/wins.json and LOSS lessons into lessons/losses.json + cache/trade_lessons.json."""
    try:
        sl_dist_pct = round(abs(entry - sl) / entry * 100.0, 2) if entry else 0.0
        tp_dist_pct = round(abs(tp - entry) / entry * 100.0, 2) if entry else 0.0
        rr = round(tp_dist_pct / sl_dist_pct, 2) if sl_dist_pct > 0 else 0.0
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

        tf_key = tf.lower()
        tight_sl_limit = {"5m": 0.25, "10m": 0.35, "15m": 0.45, "30m": 0.60, "1h": 0.80, "2h": 1.00, "4h": 1.20}.get(tf_key, 0.45)
        rapid_stop_mins = {"5m": 5, "10m": 10, "15m": 15, "30m": 20, "1h": 30, "2h": 45, "4h": 60}.get(tf_key, 15)

        notes = []
        if outcome == "WIN":
            if (side == "up" and trend_tag == "above_ema20") or (side == "down" and trend_tag == "below_ema20"):
                notes.append("trend-aligned with EMA20")
            else:
                notes.append("clean counter-EMA bounce/fade")
            if rr >= 1.5:
                notes.append(f"strong RR ({rr})")
            if 0 <= dur_mins <= 30:
                notes.append(f"fast TP hit in {dur_mins}m")
            if not notes:
                notes.append("clean structure hit TP")
        else:
            if side == "up" and trend_tag == "below_ema20":
                notes.append("UP below EMA20 (counter-trend)")
            elif side == "down" and trend_tag == "above_ema20":
                notes.append("DOWN above EMA20 (counter-trend)")
            if sl_dist_pct < tight_sl_limit:
                notes.append(f"tight SL ({sl_dist_pct}% < {tight_sl_limit}%) swept by noise")
            if 0 <= dur_mins <= rapid_stop_mins:
                notes.append(f"stopped out rapidly in {dur_mins}m")
            if side == "up" and rsi_zone == "overbought":
                notes.append(f"entered UP at overbought RSI ({rsi_val})")
            elif side == "down" and rsi_zone == "oversold":
                notes.append(f"entered DOWN at oversold RSI ({rsi_val})")
            if not notes:
                notes.append("setup failed structure and hit SL")

        case_obj = {
            "ref_id": ref_id,
            "outcome": outcome,
            "closed_at": hit_time,
            "symbol": symbol,
            "interval": tf,
            "side": side,
            "entry": entry,
            "tp": tp,
            "sl": sl,
            "pnl_pct": round(pnl_pct, 2),
            "pnl_usd": round(net_pnl_usd, 2),
            "tp_dist_pct": tp_dist_pct,
            "sl_dist_pct": sl_dist_pct,
            "rr": rr,
            "duration_mins": dur_mins,
            "trend_tag": trend_tag,
            "rsi_at_entry": rsi_val,
            "rsi_zone": rsi_zone,
            "lesson": "; ".join(notes),
        }

        LESSONS_DIR.mkdir(parents=True, exist_ok=True)
        target_file = WINS_FILE if outcome == "WIN" else LOSSES_FILE
        existing = _safe_load_json_list(target_file)
        if not any(item.get("ref_id") == ref_id for item in existing):
            existing.append(case_obj)
            target_file.write_text(json.dumps(existing[-150:], ensure_ascii=False, indent=2), encoding="utf-8")

        if outcome == "LOSS":
            old_lessons = _safe_load_json_list(LESSONS_FILE)
            if not any(item.get("ref_id") == ref_id for item in old_lessons):
                old_lessons.append(case_obj)
                LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
                LESSONS_FILE.write_text(json.dumps(old_lessons[-100:], ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"🧠 บันทึกบทเรียน LOSS ({ref_id}) ลง lessons/losses.json และ cache/trade_lessons.json เรียบร้อย")
        else:
            print(f"🌟 บันทึกจุดแข็ง WIN ({ref_id}) ลง lessons/wins.json เรียบร้อย")
    except Exception as e:
        print(f"⚠️ บันทึกเคส {outcome} ไม่สำเร็จ: {e}")


def _generate_ai_review_report(df: pd.DataFrame, start_balance: float, current_balance: float) -> Path | None:
    """Build a structured .txt report combining stats, wins.json, and losses.json for high-level AI prompt tuning."""
    try:
        LESSONS_DIR.mkdir(parents=True, exist_ok=True)
        wins_list = _safe_load_json_list(WINS_FILE)
        losses_list = _safe_load_json_list(LOSSES_FILE)

        closed_df = df[df["status"].isin(["WIN", "LOSS"])].copy()
        wins_n = int((closed_df["status"] == "WIN").sum())
        losses_n = int((closed_df["status"] == "LOSS").sum())
        total_n = wins_n + losses_n
        wr = (wins_n / total_n * 100.0) if total_n > 0 else 0.0
        total_fee = float(pd.to_numeric(closed_df["fee_usd"], errors="coerce").fillna(0).sum())
        net_usd = current_balance - start_balance
        net_pct = (net_usd / start_balance * 100.0) if start_balance > 0 else 0.0

        now_str = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")
        lines = [
            "============================================================",
            f"TRADING BOT AI REVIEW REPORT (Updated: {now_str})",
            "============================================================",
            f"Total Closed Trades : {total_n} (WIN: {wins_n} | LOSS: {losses_n} | Win Rate: {wr:.1f}%)",
            f"Paper Portfolio     : ${start_balance:.2f} -> ${current_balance:.2f} ({net_usd:+.2f}$ / {net_pct:+.2f}%)",
            f"Total Fees Paid     : -${total_fee:.2f}",
            "",
        ]

        lines.append("--- PERFORMANCE BY SIDE ---")
        for s in ["UP", "DOWN"]:
            sub = closed_df[closed_df["scenario"].astype(str).str.upper() == s]
            sw = int((sub["status"] == "WIN").sum())
            sl = int((sub["status"] == "LOSS").sum())
            st = sw + sl
            swr = (sw / st * 100.0) if st > 0 else 0.0
            spnl = float(pd.to_numeric(sub["pnl_usd"], errors="coerce").fillna(0).sum())
            lines.append(f"  {s:4s}: {sw}W / {sl}L (WR: {swr:.1f}%) | Net PnL: {spnl:+.2f}$")

        lines.append("")
        lines.append(f"--- WIN STRENGTHS / PATTERNS TO REPEAT (Recorded: {len(wins_list)}) ---")
        if wins_list:
            win_reasons = Counter(r.strip() for item in wins_list for r in item.get("lesson", "").split(";") if r.strip())
            for reason, cnt in win_reasons.most_common(5):
                lines.append(f"  + [{cnt}x] {reason}")
            lines.append("  Recent 8 WIN Cases:")
            for item in wins_list[-8:]:
                lines.append(
                    f"    • {item.get('ref_id')} | {item.get('side','').upper()} | {item.get('pnl_pct'):+.2f}% "
                    f"({item.get('pnl_usd'):+.2f}$) | RR {item.get('rr')} | {item.get('duration_mins')}m | "
                    f"{item.get('trend_tag')} | RSI:{item.get('rsi_at_entry')} | {item.get('lesson')}"
                )
        else:
            lines.append("  (No WIN cases recorded yet)")

        lines.append("")
        lines.append(f"--- LOSS WEAKNESSES / MISTAKES TO FIX (Recorded: {len(losses_list)}) ---")
        if losses_list:
            loss_reasons = Counter(r.strip() for item in losses_list for r in item.get("lesson", "").split(";") if r.strip())
            for reason, cnt in loss_reasons.most_common(6):
                lines.append(f"  - [{cnt}x] {reason}")
            lines.append("  Recent 10 LOSS Cases:")
            for item in losses_list[-10:]:
                lines.append(
                    f"    • {item.get('ref_id')} | {item.get('side','').upper()} | {item.get('pnl_pct'):+.2f}% "
                    f"({item.get('pnl_usd'):+.2f}$) | SL:{item.get('sl_dist_pct')}% | {item.get('duration_mins')}m | "
                    f"{item.get('trend_tag')} | RSI:{item.get('rsi_at_entry')} | {item.get('lesson')}"
                )
        else:
            lines.append("  (No LOSS cases recorded yet)")

        lines.extend([
            "",
            "============================================================",
            "PROMPT FOR GEMINI:",
            "ช่วยวิเคราะห์รายงานผลการเทรดด้านบน (ทั้งจุดแข็งที่ควรทำซ้ำ และจุดพลาดที่โดน SL บ่อย)",
            "แล้วเสนอวิธีปรับปรุงไฟล์ skills/sniper_momentum/instructions.txt และค่าพารามิเตอร์ใน .yml ให้ Win Rate และกำไรสุทธิหลังหัก Fee ดีขึ้น",
            "============================================================",
        ])

        REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
        return REPORT_FILE
    except Exception as e:
        print(f"⚠️ สร้างไฟล์รายงาน ai_review_report.txt ไม่สำเร็จ: {e}")
        return None


def check_and_feedback(notify_telegram: bool = True, override_token: str = "", override_chat_id: str = "") -> dict:
    start_balance, risk_pct, leverage, round_trip_fee_pct = _get_paper_config()

    if not INDEX_CSV.exists():
        return {"checked": 0, "new_closed": 0, "wins": 0, "losses": 0, "pending": 0, "balance": round(start_balance, 2)}

    df = pd.read_csv(INDEX_CSV)
    if df.empty:
        return {"checked": 0, "new_closed": 0, "wins": 0, "losses": 0, "pending": 0, "balance": round(start_balance, 2)}

    for col, default_val in [
        ("status", "PENDING"),
        ("pnl_pct", 0.0),
        ("closed_at", "-"),
        ("pnl_usd", np.nan),
        ("fee_usd", np.nan),
        ("balance_after", np.nan),
    ]:
        if col not in df.columns:
            df[col] = default_val

    df["status"] = df["status"].fillna("PENDING").astype(str)

    valid_balances = pd.to_numeric(df["balance_after"], errors="coerce").dropna()
    current_balance = float(valid_balances.iloc[-1]) if not valid_balances.empty else start_balance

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

        eval_tf = _pick_precision_tf(sym, tf, sig_time)
        eval_key = (sym, eval_tf)
        if eval_key not in candle_cache:
            try:
                candle_cache[eval_key] = _get_eval_candles(sym, eval_tf)
            except Exception:
                continue

        eval_df = candle_cache[eval_key]
        start_time = sig_time.ceil("min") if eval_tf == "1m" else sig_time
        future_bars = eval_df[eval_df["time"] >= start_time]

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
            prev_balance = current_balance
            notional_usd, fee_usd, net_pnl_usd, new_balance = _simulate_trade_usd(
                prev_balance, entry, sl, pnl_pct, risk_pct, leverage, round_trip_fee_pct
            )
            current_balance = new_balance
            total_pnl_usd = current_balance - start_balance
            total_pnl_pct = (total_pnl_usd / start_balance * 100.0) if start_balance > 0 else 0.0

            df.at[idx, "status"] = outcome
            df.at[idx, "pnl_pct"] = round(pnl_pct, 2)
            df.at[idx, "closed_at"] = hit_time
            df.at[idx, "pnl_usd"] = round(net_pnl_usd, 2)
            df.at[idx, "fee_usd"] = round(fee_usd, 2)
            df.at[idx, "balance_after"] = round(current_balance, 2)
            new_closed_count += 1

            # Smart Cooldown: unlock immediately on WIN, keep cooldown on LOSS
            if outcome == "WIN":
                _reset_scalp_cooldown(sym)

            tf_key = (sym, tf)
            if tf_key not in candle_cache:
                try:
                    candle_cache[tf_key] = _get_eval_candles(sym, tf)
                except Exception:
                    candle_cache[tf_key] = eval_df
            _record_trade_case(
                outcome, ref_id, sym, tf, side, entry, tp, sl,
                pnl_pct, net_pnl_usd, sig_time, hit_time, candle_cache[tf_key]
            )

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
                f"💰 พอร์ตจำลอง: ${prev_balance:.2f} → ${current_balance:.2f} "
                f"({net_pnl_usd:+.2f}$ | Fee -${fee_usd:.2f})\n"
                f"📈 กำไร/ขาดทุนสะสม: {total_pnl_usd:+.2f}$ ({total_pnl_pct:+.2f}%)\n"
                f"📊 สถิติสะสม: ชนะ {wins_now} / แพ้ {losses_now} (Win Rate: {wr:.1f}%)"
            )
            print("\n" + msg + "\n")
            if notify_telegram:
                send_feedback_telegram(msg, chart_full, override_token, override_chat_id)

    if new_closed_count > 0:
        df.to_csv(INDEX_CSV, index=False)
        _generate_ai_review_report(df, start_balance, current_balance)

    env = _load_env_vars()
    send_report_flag = str(env.get("SEND_REPORT_TXT", "false")).strip().lower() == "true"
    if notify_telegram and send_report_flag:
        report_path = _generate_ai_review_report(df, start_balance, current_balance)
        if report_path:
            send_feedback_document(
                report_path,
                caption=f"📄 รายงาน AI Review ล่าสุด (พอร์ตจำลอง ${current_balance:.2f}) โยนไฟล์นี้เข้า Gemini เพื่อจูน Prompt ได้เลยครับ",
                override_token=override_token,
                override_chat_id=override_chat_id,
            )

    return {
        "checked": len(df),
        "new_closed": new_closed_count,
        "wins": int((df["status"] == "WIN").sum()),
        "losses": int((df["status"] == "LOSS").sum()),
        "pending": int((df["status"] == "PENDING").sum()),
        "balance": round(current_balance, 2),
    }
