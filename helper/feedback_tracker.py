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
HYBRID_STATE_FILE = BASE_DIR / "cache" / "hybrid_state.json"
BOOM_STATE_FILE = BASE_DIR / "cache" / "boom_state.json"
CRYPTO_BOOM_STATE_FILE = BASE_DIR / "cache" / "crypto_boom_state.json"
HTF_SNIPER_STATE_FILE = BASE_DIR / "cache" / "htf_sniper_state.json"
TRAILING_STATE_FILE = BASE_DIR / "cache" / "trailing_state.json"
HEARTBEAT_STATE_FILE = BASE_DIR / "cache" / "heartbeat_state.json"
CAUSE_EFFECT_DB_FILE = BASE_DIR / "cache" / "cause_effect_db.jsonl"
TELEMETRY_FILE = BASE_DIR / "lessons" / "trade_telemetry.jsonl"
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


def _load_trailing_state() -> dict:
    if not TRAILING_STATE_FILE.exists():
        return {}
    try:
        data = json.loads(TRAILING_STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_trailing_state(state: dict):
    try:
        TRAILING_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        TRAILING_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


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


def _reset_symbol_cooldown(symbol: str, mode: str = ""):
    """Mode-aware Smart Cooldown reset after a WIN (does not cross-reset other modes)."""
    sym_upper = symbol.upper().strip()
    m = str(mode or "").lower().strip()
    if m == "macro_boom":
        targets = (BOOM_STATE_FILE,)
    elif m == "crypto_boom":
        targets = (CRYPTO_BOOM_STATE_FILE,)
    elif m == "hybrid":
        targets = (HYBRID_STATE_FILE,)
    elif m == "scalp":
        targets = (SCALP_STATE_FILE,)
    elif m == "htf_sniper":
        targets = (HTF_SNIPER_STATE_FILE,)
    else:
        targets = (SCALP_STATE_FILE, HYBRID_STATE_FILE)
    for state_file in targets:
        if not state_file.exists():
            continue
        try:
            raw = state_file.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            state = json.loads(raw)
            if not isinstance(state, dict):
                continue

            changed = False
            for k in list(state.keys()):
                if sym_upper in str(k).upper():
                    del state[k]
                    changed = True

            for container_key in ("last_sent_ts", "cooldowns", "last_signals", "symbols", "last_sent", "state"):
                sub = state.get(container_key)
                if isinstance(sub, dict):
                    for k in list(sub.keys()):
                        if sym_upper in str(k).upper():
                            del sub[k]
                            changed = True

            if changed:
                state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"⚡ ปลดล็อก Cooldown ({state_file.name}) ของ {sym_upper} เรียบร้อย (ไม้ล่าสุดชน TP)")
        except Exception as e:
            print(f"⚠️ ปลดล็อก Cooldown ({state_file.name}) ไม่สำเร็จ: {e}")


def _get_paper_config(symbol: str = "") -> tuple[float, float, float, float]:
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

    is_gold = str(symbol).upper().strip() in {"XAUUSD", "GOLD", "GC=F", "PAXGUSDT"}
    try:
        if is_gold:
            round_trip_fee_pct = float(env.get("GOLD_FEE_PCT", 0.04))
        else:
            round_trip_fee_pct = float(env.get("PAPER_FEE_PCT", 0.10))
    except (TypeError, ValueError):
        round_trip_fee_pct = 0.04 if is_gold else 0.10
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
        if res.status_code != 200:
            print(f"⚠️ Telegram Feedback API error ({res.status_code}): {res.text[:300]}")
            return False
        return True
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
        badge_bg = (22, 163, 74) if outcome == "WIN" else ((37, 99, 235) if outcome == "BE" else ((100, 116, 139) if outcome == "TIMEOUT" else (220, 38, 38)))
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
    inst = "PAXG-USDT" if sym == "PAXGUSDT" else (f"{sym[:-4]}-USDT-SWAP" if sym in {"BTCUSDT", "ETHUSDT", "SOLUSDT"} else f"{sym[:-4]}-USDT")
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
        if c_df is None or c_df.empty:
            raise ValueError("empty candles")
        c_df["time"] = pd.to_datetime(c_df["time"])
        return c_df
    except Exception:
        if tf == "1m":
            try:
                from crypto_data.getter import Config as GetterConfig, get_candles
                GetterConfig.SYMBOL = symbol
                GetterConfig.INTERVAL = "5m"
                c_df = get_candles(interval="5m", limit=500)
                c_df["time"] = pd.to_datetime(c_df["time"])
                return c_df
            except Exception:
                pass
        fallback_df = _fetch_okx_df(symbol, "5m")
        if fallback_df is not None and not fallback_df.empty:
            return fallback_df
        raise


def _pick_precision_tf(symbol: str, tf: str, sig_time: pd.Timestamp) -> str:
    """Use higher-resolution candles so mid-candle TP/SL hits are evaluated accurately."""
    sym = symbol.upper().strip()
    now_th = datetime.now(TH_TZ).replace(tzinfo=None)
    age_mins = max(0.0, (now_th - sig_time.to_pydatetime()).total_seconds() / 60.0)
    if sym in {"XAUUSD", "GOLD", "GC=F"}:
        if age_mins <= 300:
            return "1m"
        if tf.lower() == "15m":
            return "5m" if age_mins <= 7200 else "15m"
        return "15m" if (tf.lower() in {"1h", "4h"} and age_mins <= 36000) else tf
    if not sym.endswith("USDT"):
        return tf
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
    be_would_save: bool = False,
    mode: str = "",
):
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
        is_gold_case = str(symbol).upper().strip() in {"XAUUSD", "GOLD", "GC=F", "PAXGUSDT"}
        tight_sl_limit = ({"5m": 0.18, "15m": 0.22, "1h": 0.50} if is_gold_case else {"5m": 0.35, "15m": 0.70, "1h": 0.85}).get(tf_key, 0.50)
        rapid_stop_mins = {"5m": 5, "15m": 15, "1h": 30}.get(tf_key, 15)

        notes = []
        if outcome == "WIN":
            if (side == "up" and trend_tag == "above_ema20") or (side == "down" and trend_tag == "below_ema20"):
                notes.append("trend-aligned with EMA20")
            else:
                notes.append("clean counter-EMA bounce/fade")
            if rr >= 1.6:
                notes.append(f"strong RR ({rr})")
            if 0 <= dur_mins <= 60:
                notes.append(f"clean TP hit in {dur_mins}m")
            if not notes:
                notes.append("clean structure hit TP")
        else:
            is_sweep_case = (str(mode).lower() == "crypto_boom") and ("SWEEP" in str(ref_id).upper())
            if is_sweep_case:
                notes.append("liquidity sweep failed (price broke wick extremity)")
            else:
                if side == "up" and trend_tag == "below_ema20":
                    notes.append("UP below EMA20 (counter-trend)")
                elif side == "down" and trend_tag == "above_ema20":
                    notes.append("DOWN above EMA20 (counter-trend)")
                if sl_dist_pct < tight_sl_limit:
                    notes.append(f"tight SL ({sl_dist_pct}% < {tight_sl_limit}%)")
            if 0 <= dur_mins <= rapid_stop_mins:
                notes.append(f"stopped out rapidly in {dur_mins}m")
            if side == "up" and rsi_zone == "overbought":
                notes.append(f"entered UP at overbought RSI ({rsi_val})")
            elif side == "down" and rsi_zone == "oversold":
                notes.append(f"entered DOWN at oversold RSI ({rsi_val})")
            if be_would_save:
                notes.append("reached >=55% TP before reversing (Breakeven would save)")
            if not notes:
                notes.append("setup failed structure and hit SL")

        case_obj = {
            "ref_id": ref_id,
            "outcome": outcome,
            "closed_at": hit_time,
            "mode": mode or "std",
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
            "be_would_save": be_would_save,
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
            print(f"🧠 บันทึกบทเรียน LOSS ({ref_id}) เรียบร้อย")
        else:
            print(f"🌟 บันทึกจุดแข็ง WIN ({ref_id}) เรียบร้อย")
    except Exception as e:
        print(f"⚠️ บันทึกเคส {outcome} ไม่สำเร็จ: {e}")


def _duckdb_analytics_lines(closed_df: pd.DataFrame) -> list[str]:
    """Run DuckDB in-memory SQL over closed trades + Shadow Veto telemetry (zero Git binary bloat)."""
    lines = []
    try:
        import duckdb
        con = duckdb.connect(":memory:")

        if not closed_df.empty:
            num_df = pd.DataFrame({
                "hour_th": pd.to_datetime(closed_df["timestamp"], errors="coerce").dt.hour.fillna(-1).astype("int64"),
                "pnl_usd": pd.to_numeric(closed_df["pnl_usd"], errors="coerce").fillna(0.0).astype("float64"),
                "is_win": (closed_df["status"].astype(str).str.upper() == "WIN").astype("int64"),
            })
            con.register("t", num_df)
            bad_h = con.execute("""
                SELECT hour_th, COUNT(*) AS n, ROUND(AVG(is_win)*100, 1) AS wr, ROUND(SUM(pnl_usd), 2) AS net_usd
                FROM t
                WHERE hour_th >= 0
                GROUP BY hour_th
                HAVING COUNT(*) >= 2 AND SUM(pnl_usd) < 0
                ORDER BY net_usd ASC
                LIMIT 5
            """).df()
            lines.append("--- DUCKDB HOURLY LEAKAGE (TH TIME) ---")
            if not bad_h.empty:
                for _, r in bad_h.iterrows():
                    lines.append(f"  • {int(r.hour_th):02d}:00 TH | {int(r.n)} trades | WR: {r.wr}% | Net: {r.net_usd:+.2f}$")
            else:
                lines.append("  (No recurring bleeding hours detected yet)")

        # Shadow Veto audit from JSONL telemetry
        if TELEMETRY_FILE.exists():
            veto_reasons = Counter()
            shadow_cnt = 0
            live_cnt = 0
            for raw_line in TELEMETRY_FILE.read_text(encoding="utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    rec = json.loads(raw_line)
                    et = rec.get("event_type", "")
                    if et == "SHADOW_VETO":
                        shadow_cnt += 1
                        for part in str(rec.get("veto_reasons", "")).split("|"):
                            part = part.strip()
                            if part:
                                veto_reasons[part.split("(")[0].strip()] += 1
                    elif et == "LIVE_TRADE":
                        live_cnt += 1
                except Exception:
                    continue
            lines.append("")
            lines.append(f"--- VETO-FIRST SHADOW AUDIT (Blocked: {shadow_cnt} | Approved Live: {live_cnt}) ---")
            if veto_reasons:
                for k, v in veto_reasons.most_common(6):
                    lines.append(f"  🛡️ [{v}x] {k}")
            else:
                lines.append("  (No vetoed signals recorded yet)")
    except Exception as e:
        lines.append(f"--- DUCKDB ANALYTICS: skipped ({e}) ---")
    return lines


def _build_cause_effect_equity_summary(
    db_path: Path | None = None,
    start_balance: float | None = None,
    risk_pct: float | None = None,
) -> tuple[list[str], list[float], str | None]:
    """Compute Cumulative R from cache/cause_effect_db.jsonl and build QuickChart URL (fail-open)."""
    try:
        target_db = db_path or CAUSE_EFFECT_DB_FILE
        if not target_db.exists():
            return [], [], None

        cfg_bal, cfg_risk, _, _ = _get_paper_config("")
        eff_start = float(start_balance) if (start_balance is not None and start_balance > 0) else cfg_bal
        eff_risk_pct = float(risk_pct) if (risk_pct is not None and risk_pct > 0) else cfg_risk
        base_risk_usd = max(eff_start * (eff_risk_pct / 100.0), 1e-6)

        labels: list[str] = []
        cum_r: list[float] = []
        running_balance = eff_start
        running_r = 0.0

        for raw_line in target_db.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue

            rec_type = str(rec.get("type") or "").upper().strip()
            if rec_type and rec_type != "TRADE_OUTCOME":
                continue

            trade_r: float | None = None
            for r_key in ("r_multiple", "pnl_r", "r"):
                if rec.get(r_key) is not None:
                    try:
                        trade_r = float(rec[r_key])
                        break
                    except (TypeError, ValueError):
                        pass

            pnl_usd_val: float | None = None
            if rec.get("pnl_usd") is not None:
                try:
                    pnl_usd_val = float(rec["pnl_usd"])
                except (TypeError, ValueError):
                    pnl_usd_val = None

            if trade_r is None:
                if pnl_usd_val is None:
                    continue
                risk_usd = max(running_balance * (eff_risk_pct / 100.0), base_risk_usd * 0.1, 1e-6)
                trade_r = pnl_usd_val / risk_usd

            if pnl_usd_val is not None:
                running_balance = max(0.0, running_balance + pnl_usd_val)

            running_r = round(running_r + trade_r, 2)
            logged_at = str(rec.get("logged_at") or "").strip()
            lbl = logged_at[5:10] if len(logged_at) >= 10 and logged_at[4] == "-" and logged_at[7] == "-" else f"#{len(cum_r) + 1}"
            labels.append(lbl)
            cum_r.append(running_r)

        if not cum_r:
            return [], [], None

        from helper.public_market_context import build_quickchart_equity_url
        chart_url = build_quickchart_equity_url(labels, cum_r)
        return labels, cum_r, chart_url
    except Exception:
        return [], [], None


def _generate_ai_review_report(df: pd.DataFrame, start_balance: float, current_balance: float) -> Path | None:
    """Build structured .txt report with QuantStats metrics, DuckDB SQL, Breakeven audit, and wins/losses."""
    try:
        LESSONS_DIR.mkdir(parents=True, exist_ok=True)
        wins_list = _safe_load_json_list(WINS_FILE)
        losses_list = _safe_load_json_list(LOSSES_FILE)

        all_done_df = df[df["status"].astype(str).str.upper().isin(["WIN", "LOSS", "BE", "TIMEOUT"])].copy()
        closed_df = df[df["status"].astype(str).str.upper().isin(["WIN", "LOSS"])].copy()
        wins_n = int((closed_df["status"].astype(str).str.upper() == "WIN").sum())
        losses_n = int((closed_df["status"].astype(str).str.upper() == "LOSS").sum())
        be_n = int((all_done_df["status"].astype(str).str.upper() == "BE").sum())
        to_n = int((all_done_df["status"].astype(str).str.upper() == "TIMEOUT").sum())
        total_n = wins_n + losses_n
        wr = (wins_n / total_n * 100.0) if total_n > 0 else 0.0
        total_fee = float(pd.to_numeric(all_done_df["fee_usd"], errors="coerce").fillna(0).sum())
        net_usd = current_balance - start_balance
        net_pct = (net_usd / start_balance * 100.0) if start_balance > 0 else 0.0

        # QuantStats-style Metrics (Profit Factor, Payoff Ratio, Max DD, Half-Kelly)
        pnl_series = pd.to_numeric(closed_df["pnl_usd"], errors="coerce").fillna(0.0)
        gross_win = float(pnl_series[pnl_series > 0].sum())
        gross_loss = float(pnl_series[pnl_series < 0].abs().sum())
        profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
        avg_win = float(pnl_series[pnl_series > 0].mean()) if (pnl_series > 0).any() else 0.0
        avg_loss = float(pnl_series[pnl_series < 0].abs().mean()) if (pnl_series < 0).any() else 0.0
        payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0
        wr_dec = (wins_n / total_n) if total_n > 0 else 0.0
        kelly = max(0.0, wr_dec - ((1.0 - wr_dec) / payoff_ratio)) if payoff_ratio > 0 else 0.0
        half_kelly_pct = round(kelly * 50.0, 2)

        chrono_df = all_done_df.sort_values("closed_at") if "closed_at" in all_done_df.columns else all_done_df
        bal_series = start_balance + pd.to_numeric(chrono_df["pnl_usd"], errors="coerce").fillna(0.0).cumsum()
        if not bal_series.empty:
            eq = pd.concat([pd.Series([start_balance]), bal_series], ignore_index=True)
            peak = eq.cummax()
            max_dd_pct = round(float(((peak - eq) / peak * 100.0).max()), 2)
        else:
            max_dd_pct = 0.0

        be_saved_cnt = sum(1 for item in losses_list if item.get("be_would_save"))

        equity_curve_line = None
        try:
            _, ce_cum_r, ce_chart_url = _build_cause_effect_equity_summary(start_balance=start_balance)
            if ce_chart_url and ce_cum_r:
                equity_curve_line = f"Equity Curve (Cum R): {ce_cum_r[-1]:+.2f}R ({len(ce_cum_r)} trades) | {ce_chart_url}"
        except Exception:
            equity_curve_line = None

        now_str = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH")
        lines = [
            "============================================================",
            f"TRADING BOT V2 AI REVIEW REPORT (Updated: {now_str})",
            "============================================================",
            f"Total Closed Trades : {total_n + be_n + to_n} (WIN: {wins_n} | LOSS: {losses_n} | BE: {be_n} | TO: {to_n} | Win Rate: {wr:.1f}%)",
            f"Paper Portfolio     : ${start_balance:.2f} -> ${current_balance:.2f} ({net_usd:+.2f}$ / {net_pct:+.2f}%)",
            f"Total Fees Paid     : -${total_fee:.2f}",
            f"QuantStats Metrics  : Profit Factor {profit_factor} | Payoff {payoff_ratio} | MaxDD {max_dd_pct}% | Half-Kelly {half_kelly_pct}%",
            f"Breakeven Audit     : {be_saved_cnt} LOSS trade(s) reached >=55% TP before reversing",
        ]
        if equity_curve_line:
            lines.append(equity_curve_line)
        lines.extend([
            "",
            "--- PERFORMANCE BY SYMBOL & TIMEFRAME ---",
        ])

        if not closed_df.empty:
            for (sym, tf), sub in closed_df.groupby(["symbol", "interval"]):
                sw = int((sub["status"] == "WIN").sum())
                sl = int((sub["status"] == "LOSS").sum())
                st = sw + sl
                swr = (sw / st * 100.0) if st > 0 else 0.0
                spnl = float(pd.to_numeric(sub["pnl_usd"], errors="coerce").fillna(0).sum())
                sfee = float(pd.to_numeric(sub["fee_usd"], errors="coerce").fillna(0).sum())
                lines.append(f"  {str(sym):8s} ({str(tf):3s}): {sw}W / {sl}L (WR: {swr:.1f}%) | Net: {spnl:+.2f}$ | Fee: -${sfee:.2f}")

        lines.append("")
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
        lines.append("--- PERFORMANCE BY MODE (แยกขาหลัก vs VIP Boom) ---")
        if "mode" in all_done_df.columns and not all_done_df.empty:
            for m_name, sub in all_done_df.groupby(all_done_df["mode"].fillna("std").astype(str).str.lower()):
                mw = int((sub["status"].astype(str).str.upper() == "WIN").sum())
                ml = int((sub["status"].astype(str).str.upper() == "LOSS").sum())
                mb = int((sub["status"].astype(str).str.upper() == "BE").sum())
                mto = int((sub["status"].astype(str).str.upper() == "TIMEOUT").sum())
                mwl = mw + ml
                mwr = (mw / mwl * 100.0) if mwl > 0 else 0.0
                mpnl = float(pd.to_numeric(sub["pnl_usd"], errors="coerce").fillna(0).sum())
                lines.append(f"  {str(m_name):12s}: {mw}W / {ml}L / {mb}BE / {mto}TO (WR: {mwr:.1f}%) | Net PnL: {mpnl:+.2f}$")
        else:
            lines.append("  (No closed trades yet)")

        lines.append("")
        lines.extend(_duckdb_analytics_lines(closed_df))

        lines.append("")
        lines.append(f"--- WIN STRENGTHS / PATTERNS TO REPEAT (Recorded: {len(wins_list)}) ---")
        if wins_list:
            win_reasons = Counter(r.strip() for item in wins_list for r in item.get("lesson", "").split(";") if r.strip())
            for reason, cnt in win_reasons.most_common(5):
                lines.append(f"  + [{cnt}x] {reason}")
            lines.append("  Recent 8 WIN Cases:")
            for item in wins_list[-8:]:
                lines.append(
                    f"    • {item.get('ref_id')} | {item.get('symbol')} {item.get('interval')} {item.get('side','').upper()} | "
                    f"{item.get('pnl_pct'):+.2f}% ({item.get('pnl_usd'):+.2f}$) | RR {item.get('rr')} | {item.get('duration_mins')}m | {item.get('lesson')}"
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
                    f"    • {item.get('ref_id')} | {item.get('symbol')} {item.get('interval')} {item.get('side','').upper()} | "
                    f"{item.get('pnl_pct'):+.2f}% ({item.get('pnl_usd'):+.2f}$) | SL:{item.get('sl_dist_pct')}% | {item.get('duration_mins')}m | {item.get('lesson')}"
                )
        else:
            lines.append("  (No LOSS cases recorded yet)")

        lines.extend([
            "",
            "============================================================",
            "PROMPT FOR GEMINI:",
            "ช่วยวิเคราะห์รายงาน V2 ด้านบน (QuantStats, DuckDB ชั่วโมงเลือดไหล, Shadow Veto Audit, และ Breakeven Audit)",
            "แล้วเสนอวิธีปรับปรุง helper/risk_guard.py, instructions.txt และค่าใน .yml ให้ Profit Factor > 1.5 และ MaxDD ต่ำลง",
            "============================================================",
        ])

        REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
        return REPORT_FILE
    except Exception as e:
        print(f"⚠️ สร้างไฟล์รายงาน ai_review_report.txt ไม่สำเร็จ: {e}")
        return None


def _maybe_send_daily_heartbeat(
    df: pd.DataFrame,
    start_balance: float,
    current_balance: float,
    notify_telegram: bool = True,
    override_token: str = "",
    override_chat_id: str = "",
    now_th: datetime | None = None,
) -> bool:
    """Send once-daily status heartbeat to FEEDBACK_CHAT_ID between 21:00 and 22:59 UTC+7."""
    if not notify_telegram:
        return False
    now_dt = now_th or datetime.now(TH_TZ)
    if not (21 <= now_dt.hour <= 22):
        return False
    today_str = now_dt.strftime("%Y-%m-%d")
    hb_state = {}
    if HEARTBEAT_STATE_FILE.exists():
        try:
            hb_state = json.loads(HEARTBEAT_STATE_FILE.read_text(encoding="utf-8"))
            if not isinstance(hb_state, dict):
                hb_state = {}
        except Exception:
            hb_state = {}
    if hb_state.get("last_date") == today_str:
        return False

    st_col = df["status"].astype(str).str.upper() if (not df.empty and "status" in df.columns) else pd.Series([], dtype=str)
    pending_df = df[st_col == "PENDING"] if not df.empty else df
    done_df = df[st_col.isin(["WIN", "LOSS", "BE", "TIMEOUT"])] if not df.empty else df
    today_closed = done_df[done_df["closed_at"].astype(str).str.startswith(today_str)] if (not done_df.empty and "closed_at" in done_df.columns) else done_df.iloc[0:0]
    today_pnl = float(pd.to_numeric(today_closed["pnl_usd"], errors="coerce").fillna(0.0).sum()) if (not today_closed.empty and "pnl_usd" in today_closed.columns) else 0.0
    wins_n = int((st_col == "WIN").sum())
    losses_n = int((st_col == "LOSS").sum())
    be_n = int((st_col == "BE").sum())
    to_n = int((st_col == "TIMEOUT").sum())
    net_usd = current_balance - start_balance
    pend_list = ", ".join(f"{r.symbol}({r.mode})" for _, r in pending_df.head(3).iterrows()) if not pending_df.empty else "ไม่มี"

    msg = (
        f"💓 DAILY HEARTBEAT (V16.0 | {now_dt.strftime('%Y-%m-%d %H:%M TH')})\n"
        f"🟢 ระบบบอททำงานปกติครบ 3 ขา (Gold Mode A | Gold Macro Boom | BTC Squeeze V3.2)\n"
        f"📌 ไม้ค้าง PENDING: {len(pending_df)} ไม้ [{pend_list}]\n"
        f"📅 ปิดวันนี้: {len(today_closed)} ไม้ (PnL วันนี้: {today_pnl:+.2f}$)\n"
        f"💰 พอร์ตจำลอง: ${current_balance:.2f} ({net_usd:+.2f}$ จาก ${start_balance:.0f})\n"
        f"📊 สะสมทั้งหมด: {wins_n}W / {losses_n}L / {be_n}BE / {to_n}TO"
    )
    try:
        _, ce_cum_r, ce_chart_url = _build_cause_effect_equity_summary(start_balance=start_balance)
        if ce_chart_url and ce_cum_r:
            msg += f"\n📈 Equity Curve ({len(ce_cum_r)} ไม้ | {ce_cum_r[-1]:+.2f}R): {ce_chart_url}"
    except Exception:
        pass
    sent = send_feedback_telegram(msg, None, override_token, override_chat_id)
    if sent:
        HEARTBEAT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        HEARTBEAT_STATE_FILE.write_text(json.dumps({"last_date": today_str, "sent_at_th": now_dt.strftime("%Y-%m-%d %H:%M:%S TH"), "balance": round(current_balance, 2), "pending": int(len(pending_df))}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"💓 ส่ง Daily Heartbeat ประจำวันที่ {today_str} เรียบร้อย")
    return sent


def _find_htf_btc_be_arm_time(
    df_1h: pd.DataFrame | None,
    sig_time: pd.Timestamp,
    side: str,
    entry: float,
    sl: float,
) -> pd.Timestamp | None:
    """Return earliest 1H close timestamp (bar_open + 1h) after entry where a closed 1H bar closes >= +1.0R."""
    if df_1h is None or len(df_1h) < 2 or "close" not in df_1h.columns:
        return None
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return None
    d1h = df_1h.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    # Strictly closed 1H bars only (exclude currently forming last candle)
    closed_1h = d1h.iloc[:-1]
    be_target = (entry + sl_dist) if side == "up" else (entry - sl_dist)
    for _, b in closed_1h.iterrows():
        bar_open = pd.to_datetime(b["time"])
        bar_close_ts = bar_open + pd.Timedelta(hours=1)
        if bar_close_ts <= sig_time:
            continue
        c_val = float(b["close"])
        if (side == "up" and c_val >= be_target) or (side == "down" and c_val <= be_target):
            return bar_close_ts
    return None


def check_and_feedback(notify_telegram: bool = True, override_token: str = "", override_chat_id: str = "") -> dict:
    start_balance, risk_pct, leverage, _ = _get_paper_config("")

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

    closed_mask = df["status"].astype(str).str.upper().isin(["WIN", "LOSS", "BE", "TIMEOUT"])
    realized_pnl = float(pd.to_numeric(df.loc[closed_mask, "pnl_usd"], errors="coerce").fillna(0.0).sum())
    current_balance = max(0.0, start_balance + realized_pnl)

    candle_cache = {}
    trailing_state = _load_trailing_state()
    trailing_dirty = False
    new_closed_count = 0

    for idx, row in df.iterrows():
        status = str(row["status"]).upper()
        if status != "PENDING":
            continue

        sym = str(row.get("symbol", "BTCUSDT")).upper()
        tf = str(row.get("interval", "15m")).lower()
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
            df.at[idx, "scenario"] = side.upper()

        eval_tf = _pick_precision_tf(sym, tf, sig_time)
        eval_key = (sym, eval_tf)
        if eval_key not in candle_cache:
            try:
                candle_cache[eval_key] = _get_eval_candles(sym, eval_tf)
            except Exception:
                continue

        eval_df = candle_cache[eval_key].sort_values("time").drop_duplicates("time").reset_index(drop=True)
        start_time = sig_time.ceil("min") if eval_tf == "1m" else sig_time
        row_mode = str(row.get("mode", "")).lower().strip()
        is_macro_boom = row_mode == "macro_boom"
        is_crypto_boom = row_mode == "crypto_boom"
        is_htf_sniper = row_mode == "htf_sniper"
        is_boom_mode = is_macro_boom or is_crypto_boom
        is_gold_sym = sym in {"XAUUSD", "GOLD", "GC=F", "PAXGUSDT"}
        is_btc_sym = sym.startswith("BTC")
        # V20.1: htf_sniper BTCUSDT uses causal R_WIDE_BE (closed 1H bar >= +1.0R -> SL to entry);
        # htf_sniper XAUUSD uses pure R_BASE (no BE); crypto_boom uses Fixed 3.0R; Gold 15m uses BE 80%.
        is_htf_btc_be = is_htf_sniper and is_btc_sym
        use_be = (not is_macro_boom) and (not is_crypto_boom) and (not is_htf_sniper)
        be_ratio = 0.80 if use_be else 0.0
        be_trigger_price = (entry + (tp - entry) * be_ratio) if use_be else None
        be_buf = 0.0006 if is_gold_sym else 0.0012
        be_sl_price = entry * (1.0 + be_buf) if side == "up" else entry * (1.0 - be_buf)

        saved_tr = trailing_state.get(ref_id, {}) if isinstance(trailing_state, dict) else {}
        active_sl = float(saved_tr.get("active_sl", sl))
        reached_be_zone = bool(saved_tr.get("reached_be_zone", False))
        hit_55_zone = bool(saved_tr.get("hit_55_zone", False))
        trail_armed = bool(saved_tr.get("trail_armed", False))
        peak_p = float(saved_tr.get("peak_p", entry))
        last_bar_str = saved_tr.get("last_bar_time")
        prev_eval_tf = str(saved_tr.get("eval_tf", "")).lower().strip()
        sl_moved_at = str(saved_tr.get("sl_moved_at", "") or "")

        htf_btc_be_arm_ts: pd.Timestamp | None = None
        if is_htf_btc_be and eval_tf != "1h" and not reached_be_zone:
            h1_key = (sym, "1h")
            if h1_key not in candle_cache:
                try:
                    candle_cache[h1_key] = _get_eval_candles(sym, "1h")
                except Exception:
                    candle_cache[h1_key] = None
            htf_btc_be_arm_ts = _find_htf_btc_be_arm_time(candle_cache.get(h1_key), sig_time, side, entry, sl)

        if last_bar_str:
            try:
                last_bar_dt = pd.to_datetime(last_bar_str)
                if prev_eval_tf and prev_eval_tf != eval_tf:
                    tf_freq = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h"}.get(eval_tf)
                    cutoff_dt = max(start_time, last_bar_dt.floor(tf_freq)) if tf_freq else last_bar_dt
                    sl_moved_in_bucket = bool(sl_moved_at and pd.to_datetime(sl_moved_at) >= cutoff_dt)
                    if sl_moved_in_bucket:
                        future_bars = eval_df[eval_df["time"] > last_bar_dt]
                    else:
                        future_bars = eval_df[eval_df["time"] >= cutoff_dt]
                else:
                    future_bars = eval_df[eval_df["time"] > last_bar_dt]
            except Exception:
                future_bars = eval_df[eval_df["time"] >= start_time]
        else:
            future_bars = eval_df[eval_df["time"] >= start_time]

        # Separate fully closed bars (persisted to last_bar_time) vs currently forming live bar (read-only hit check)
        closed_bars = future_bars.iloc[:-1] if len(future_bars) >= 2 else future_bars.iloc[0:0]
        forming_bar = future_bars.iloc[-1] if len(future_bars) >= 1 else None
        tp_55_price = entry + (tp - entry) * 0.55
        risk_dist = max(abs(entry - sl), entry * 0.003)
        htf_sl_dist = abs(entry - sl)
        outcome, hit_time, pnl_pct = None, "-", 0.0

        for _, bar in closed_bars.iterrows():
            high_p, low_p, b_time = float(bar["high"]), float(bar["low"]), str(bar["time"])
            close_p = float(bar["close"]) if ("close" in bar and pd.notna(bar["close"])) else None
            _prev_active_sl = active_sl

            # Causal 1H-close BE arming for precision (sub-1H) evaluation on BTC htf_sniper
            if is_htf_btc_be and eval_tf != "1h" and not reached_be_zone and htf_btc_be_arm_ts is not None:
                if pd.to_datetime(bar["time"]) >= htf_btc_be_arm_ts:
                    reached_be_zone = True
                    active_sl = entry
                    sl_moved_at = str(htf_btc_be_arm_ts)

            if side == "up":
                if high_p >= tp_55_price:
                    hit_55_zone = True
                if low_p <= active_sl:
                    pnl_pct = ((active_sl - entry) / entry) * 100.0
                    if is_macro_boom:
                        outcome = "WIN" if (trail_armed and pnl_pct >= 0.25) else ("BE" if trail_armed else "LOSS")
                    else:
                        outcome = "BE" if reached_be_zone else "LOSS"
                    hit_time = b_time
                    break
                if high_p >= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((tp - entry) / entry) * 100.0, b_time
                    break
                if is_macro_boom:
                    if high_p > peak_p:
                        peak_p = high_p
                    if not trail_armed and high_p >= entry + risk_dist * 1.5:
                        trail_armed = True
                        reached_be_zone = True
                        active_sl = max(active_sl, entry + risk_dist * 0.15)
                    if trail_armed:
                        trailed = peak_p - risk_dist * 1.2
                        if trailed > active_sl:
                            active_sl = trailed
                elif is_htf_btc_be and eval_tf == "1h":
                    # Strictly causal: BE activates for subsequent bars only after this 1H bar closes >= +1.0R
                    if not reached_be_zone and close_p is not None and htf_sl_dist > 0 and close_p >= (entry + htf_sl_dist):
                        reached_be_zone = True
                        active_sl = entry
                elif use_be and be_trigger_price is not None and not reached_be_zone and high_p >= be_trigger_price:
                    reached_be_zone = True
                    active_sl = be_sl_price
            elif side == "down":
                if low_p <= tp_55_price:
                    hit_55_zone = True
                if high_p >= active_sl:
                    pnl_pct = ((entry - active_sl) / entry) * 100.0
                    if is_macro_boom:
                        outcome = "WIN" if (trail_armed and pnl_pct >= 0.25) else ("BE" if trail_armed else "LOSS")
                    else:
                        outcome = "BE" if reached_be_zone else "LOSS"
                    hit_time = b_time
                    break
                if low_p <= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((entry - tp) / entry) * 100.0, b_time
                    break
                if is_macro_boom:
                    if low_p < peak_p:
                        peak_p = low_p
                    if not trail_armed and low_p <= entry - risk_dist * 1.5:
                        trail_armed = True
                        reached_be_zone = True
                        active_sl = min(active_sl, entry - risk_dist * 0.15)
                    if trail_armed:
                        trailed = peak_p + risk_dist * 1.2
                        if trailed < active_sl:
                            active_sl = trailed
                elif is_htf_btc_be and eval_tf == "1h":
                    # Strictly causal: BE activates for subsequent bars only after this 1H bar closes >= +1.0R
                    if not reached_be_zone and close_p is not None and htf_sl_dist > 0 and close_p <= (entry - htf_sl_dist):
                        reached_be_zone = True
                        active_sl = entry
                elif use_be and be_trigger_price is not None and not reached_be_zone and low_p <= be_trigger_price:
                    reached_be_zone = True
                    active_sl = be_sl_price

            if active_sl != _prev_active_sl and not sl_moved_at:
                sl_moved_at = b_time
            elif active_sl != _prev_active_sl and eval_tf == "1h":
                sl_moved_at = b_time
            elif active_sl != _prev_active_sl and not is_htf_btc_be:
                sl_moved_at = b_time

        # Check live forming bar for immediate SL/TP hit without advancing last_bar_time
        if outcome is None and forming_bar is not None:
            if is_htf_btc_be and eval_tf != "1h" and not reached_be_zone and htf_btc_be_arm_ts is not None:
                if pd.to_datetime(forming_bar["time"]) >= htf_btc_be_arm_ts:
                    reached_be_zone = True
                    active_sl = entry
                    sl_moved_at = str(htf_btc_be_arm_ts)
            fh, fl, ft = float(forming_bar["high"]), float(forming_bar["low"]), str(forming_bar["time"])
            if side == "up":
                if fl <= active_sl:
                    pnl_pct = ((active_sl - entry) / entry) * 100.0
                    outcome = ("WIN" if (trail_armed and pnl_pct >= 0.25) else ("BE" if trail_armed else "LOSS")) if is_macro_boom else ("BE" if reached_be_zone else "LOSS")
                    hit_time = ft
                elif fh >= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((tp - entry) / entry) * 100.0, ft
            elif side == "down":
                if fh >= active_sl:
                    pnl_pct = ((entry - active_sl) / entry) * 100.0
                    outcome = ("WIN" if (trail_armed and pnl_pct >= 0.25) else ("BE" if trail_armed else "LOSS")) if is_macro_boom else ("BE" if reached_be_zone else "LOSS")
                    hit_time = ft
                elif fl <= tp:
                    outcome, pnl_pct, hit_time = "WIN", ((entry - tp) / entry) * 100.0, ft

        # Zombie Trade Timeout: close stale PENDING trades cleanly to free portfolio cap
        if outcome is None and not eval_df.empty:
            now_th_naive = datetime.now(TH_TZ).replace(tzinfo=None)
            age_hours = max(0.0, (now_th_naive - sig_time.to_pydatetime()).total_seconds() / 3600.0)
            max_hold_h = 120.0 if (is_macro_boom or tf in {"1h", "4h"}) else 48.0
            if age_hours >= max_hold_h:
                last_c = float(eval_df.iloc[-1]["close"])
                pnl_pct = ((last_c - entry) / entry * 100.0) if side == "up" else ((entry - last_c) / entry * 100.0)
                outcome = "TIMEOUT"
                hit_time = str(eval_df.iloc[-1]["time"])

        if outcome:
            if ref_id in trailing_state:
                del trailing_state[ref_id]
                trailing_dirty = True
        elif not closed_bars.empty:
            new_tr = {
                "last_bar_time": str(closed_bars.iloc[-1]["time"]),
                "eval_tf": eval_tf,
                "sl_moved_at": sl_moved_at,
                "trail_armed": trail_armed,
                "peak_p": round(peak_p, 6),
                "active_sl": round(active_sl, 6),
                "reached_be_zone": reached_be_zone,
                "hit_55_zone": hit_55_zone,
            }
            if trailing_state.get(ref_id) != new_tr:
                trailing_state[ref_id] = new_tr
                trailing_dirty = True

        if outcome:
            _, sym_risk_pct, sym_leverage, sym_fee_pct = _get_paper_config(sym)
            prev_balance = current_balance
            notional_usd, fee_usd, net_pnl_usd, new_balance = _simulate_trade_usd(
                prev_balance, entry, sl, pnl_pct, sym_risk_pct, sym_leverage, sym_fee_pct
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
            try:
                from engine.cause_effect_memory import record_trade_outcome
                _oracle_shocks = []
                _om_path = BASE_DIR / 'cache' / 'last_oracle_meta.json'
                if _om_path.exists():
                    _om_map = json.loads(_om_path.read_text(encoding='utf-8'))
                    _om_e = (_om_map.get(f'{row_mode}:{sym}') or _om_map.get(sym, {})) if isinstance(_om_map, dict) else {}
                    _oracle_shocks = list(_om_e.get('shocks', [])) + list(_om_e.get('gold_triggers', []))
                if is_crypto_boom:
                    _be_tag = "Fixed3R"
                elif is_htf_btc_be:
                    _be_tag = "BE:1.0R(1H)"
                elif is_htf_sniper:
                    _be_tag = "Fixed2.5R"
                else:
                    _be_tag = f"BE:{int(be_ratio*100)}%"
                record_trade_outcome(ref_id=ref_id, symbol=sym, side=side, status=outcome, pnl_usd=net_pnl_usd, macro_shocks=_oracle_shocks, note=f'{row_mode or "std"} TF:{tf} {_be_tag} {pnl_pct:+.2f}%')
            except Exception:
                pass
            new_closed_count += 1

            # Fixed Smart Cooldown: unlock immediately on WIN in both scalp & hybrid states
            if outcome == "WIN":
                _reset_symbol_cooldown(sym, mode=row_mode)

            tf_key = (sym, tf)
            if tf_key not in candle_cache:
                try:
                    candle_cache[tf_key] = _get_eval_candles(sym, tf)
                except Exception:
                    candle_cache[tf_key] = eval_df
            if outcome in ("WIN", "LOSS"):
                _record_trade_case(
                    outcome, ref_id, sym, tf, side, entry, tp, sl,
                    pnl_pct, net_pnl_usd, sig_time, hit_time, candle_cache[tf_key],
                    be_would_save=bool(outcome == "LOSS" and hit_55_zone),
                    mode=row_mode,
                )

            chart_rel = str(row.get("chart_path", ""))
            chart_full = BASE_DIR / chart_rel if chart_rel else None
            if chart_full:
                _stamp_outcome_on_chart(chart_full, outcome, pnl_pct, hit_time)

            wins_now = int((df["status"] == "WIN").sum())
            losses_now = int((df["status"] == "LOSS").sum())
            total_done = wins_now + losses_now
            wr = (wins_now / total_done * 100.0) if total_done > 0 else 0.0

            icon = "✅" if outcome == "WIN" else ("🛡️" if outcome == "BE" else ("⏱️" if outcome == "TIMEOUT" else "❌"))
            result_th = "ชนะถึงเป้า TP" if outcome == "WIN" else ("บังทุนเสมอตัว (Breakeven)" if outcome == "BE" else ("หมดอายุไม้ (Timeout)" if outcome == "TIMEOUT" else "พลาดโดน SL"))
            be_note = f"\n🛡️ (หมายเหตุ: วิ่งเกิน {int(be_ratio*100)}% TP แล้วกลับตัว)" if (outcome == "LOSS" and reached_be_zone) else ""
            msg = (
                f"{icon} FEEDBACK ผลลัพธ์สัญญาณ\n"
                f"🔖 รหัสอ้างอิง: {ref_id}\n"
                f"🪙 คู่เทรด: {sym} ({tf}) | ฝั่ง {side.upper()}\n"
                f"📌 ผลลัพธ์: {result_th} ({pnl_pct:+.2f}%){be_note}\n"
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
                if is_boom_mode:
                    _env_b = _load_env_vars()
                    _boom_cid = (_env_b.get('BOOM_CHAT_ID') or '').strip()
                    _boom_tok = (_env_b.get('BOOM_BOT_TOKEN') or _env_b.get('TELEGRAM_BOT_TOKEN') or '').strip()
                    if _boom_cid and _boom_tok:
                        _b_tag = '⚡ [CRYPTO SQUEEZE/SWEEP CLOSED]' if row_mode == 'crypto_boom' else '💥 [MACRO BOOM CLOSED]'
                        send_feedback_telegram(_b_tag + '\n' + msg, chart_full, _boom_tok, _boom_cid)

    if trailing_dirty:
        _save_trailing_state(trailing_state)

    if new_closed_count > 0:
        df.to_csv(INDEX_CSV, index=False)
        print(f"💾 บันทึก charts/chart_index.csv เรียบร้อย ({new_closed_count} ไม้ปิดใหม่ | พอร์ต ${current_balance:.2f})")
        _generate_ai_review_report(df, start_balance, current_balance)
    elif not REPORT_FILE.exists() and closed_mask.any():
        _generate_ai_review_report(df, start_balance, current_balance)

    env = _load_env_vars()
    send_report_flag = str(env.get("SEND_REPORT_TXT", "false")).strip().lower() == "true"
    if notify_telegram and send_report_flag:
        report_path = _generate_ai_review_report(df, start_balance, current_balance)
        if report_path:
            send_feedback_document(
                report_path,
                caption=f"📄 รายงาน V2 AI Review ล่าสุด (พอร์ตจำลอง ${current_balance:.2f})",
                override_token=override_token,
                override_chat_id=override_chat_id,
            )

    _maybe_send_daily_heartbeat(
        df, start_balance, current_balance,
        notify_telegram=notify_telegram,
        override_token=override_token,
        override_chat_id=override_chat_id,
    )

    return {
        "checked": len(df),
        "new_closed": new_closed_count,
        "wins": int((df["status"] == "WIN").sum()),
        "losses": int((df["status"] == "LOSS").sum()),
        "be": int((df["status"] == "BE").sum()),
        "pending": int((df["status"] == "PENDING").sum()),
        "balance": round(current_balance, 2),
    }
