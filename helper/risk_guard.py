import math
import os
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from ta.trend import EMAIndicator, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange, BollingerBands

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_CSV = BASE_DIR / "charts" / "chart_index.csv"
GUARD_STATE_FILE = BASE_DIR / "cache" / "risk_guard_state.json"
TELEMETRY_FILE = BASE_DIR / "lessons" / "trade_telemetry.jsonl"
LAST_APPROVED_FILE = BASE_DIR / "cache" / "last_approved_telemetry.json"
TH_TZ = timezone(timedelta(hours=7))


def _load_env() -> dict:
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


def _env_float(key: str, default: float) -> float:
    try:
        return float(_load_env().get(key, default))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(float(_load_env().get(key, default)))
    except (TypeError, ValueError):
        return default


def _round_outward(price: float, away_up: bool, decimals: int = 2) -> float:
    """Round SL/TP outward from entry so post-round distance never dips below floor (fixes 0.2499% < 0.25%)."""
    scale = 10 ** decimals
    return (math.ceil(price * scale) / scale) if away_up else (math.floor(price * scale) / scale)


def is_gold_symbol(symbol: str) -> bool:
    s = str(symbol or "").upper().strip()
    return s in {"XAUUSD", "GOLD", "GC=F", "PAXGUSDT"} or s.startswith("XAU")


def get_asset_rules(symbol: str, interval: str) -> dict:
    """Return lab-verified Green-Zone guardrails by asset & timeframe."""
    tf = str(interval or "15m").lower().strip()
    gold = is_gold_symbol(symbol)
    adx_min = _env_float("VETO_ADX_MIN", 24.0)
    rsi_low = _env_float("VETO_RSI_LOW", 34.0)
    rsi_high = _env_float("VETO_RSI_HIGH", 66.0)

    sl_atr_mult = 1.2
    tp_atr_mult = 0.0
    if gold and tf == "15m":
        adx_min = _env_float("VETO_ADX_MIN_GOLD_15M", 12.0)
        sl_min_pct = _env_float("VETO_SL_MIN_GOLD_15M", 0.25)
        rr_min = _env_float("VETO_RR_MIN_GOLD_15M", 0.95)
        sl_atr_mult = _env_float("VETO_SL_ATR_GOLD_15M", 2.0)
        tp_atr_mult = _env_float("VETO_TP_ATR_GOLD_15M", 2.0)
        fee_rt = _env_float("GOLD_FEE_PCT", 0.04)
    elif gold:
        sl_min_pct = _env_float("VETO_SL_MIN_GOLD", 0.55)
        rr_min = _env_float("VETO_RR_MIN_GOLD", 1.75 if tf == "1h" else 1.6)
        fee_rt = _env_float("GOLD_FEE_PCT", 0.04)
    elif tf == "15m":
        sl_min_pct = _env_float("VETO_SL_MIN_CRYPTO_15M", 0.75)
        rr_min = _env_float("VETO_RR_MIN_CRYPTO_15M", 1.6)
        fee_rt = _env_float("PAPER_FEE_PCT", 0.10)
    elif tf == "1h":
        sl_min_pct = _env_float("VETO_SL_MIN_CRYPTO_1H", 0.95)
        rr_min = _env_float("VETO_RR_MIN_CRYPTO_1H", 1.8)
        fee_rt = _env_float("PAPER_FEE_PCT", 0.10)
    else:
        sl_min_pct = _env_float("VETO_SL_MIN_CRYPTO_5M", 0.35)
        rr_min = _env_float("VETO_RR_MIN_CRYPTO_5M", 1.5)
        fee_rt = _env_float("PAPER_FEE_PCT", 0.10)

    blocked_raw = str(_load_env().get("VETO_BLOCKED_HOURS", "2,15,17")).strip()
    blocked_hours = set()
    for part in blocked_raw.split(","):
        part = part.strip()
        if part.isdigit():
            blocked_hours.add(int(part))

    if gold and tf == "15m":
        # ทองโหมด A ใช้ Rollover Guard (04:00-06:00 TH) ใน gold_pro_signals แทนชั่วโมงต้องห้ามคริปโต (15:00 TH คือ London Killzone)
        blocked_hours = set()

    return {
        "adx_min": adx_min,
        "rsi_low": rsi_low,
        "rsi_high": rsi_high,
        "sl_min_pct": sl_min_pct,
        "rr_min": rr_min,
        "fee_rt_pct": fee_rt,
        "blocked_hours": blocked_hours,
        "is_gold": gold,
        "sl_atr_mult": sl_atr_mult,
        "tp_atr_mult": tp_atr_mult,
        "is_gold_mode_a": bool(gold and tf == "15m"),
    }


def compute_market_regime(df: pd.DataFrame) -> dict:
    """Compute EMA Stack, ADX, RSI, ATR, BB, and Candlestick/Pullback patterns."""
    d = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)

    d["ema20"] = EMAIndicator(d["close"], window=20).ema_indicator()
    d["ema50"] = EMAIndicator(d["close"], window=50).ema_indicator()
    d["ema100"] = EMAIndicator(d["close"], window=100).ema_indicator()
    d["rsi"] = RSIIndicator(d["close"], window=14).rsi().fillna(50.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        adx_obj = ADXIndicator(d["high"], d["low"], d["close"], window=14)
        d["adx"] = adx_obj.adx().fillna(0.0)
        d["plus_di"] = adx_obj.adx_pos().fillna(0.0)
        d["minus_di"] = adx_obj.adx_neg().fillna(0.0)

    d["atr"] = AverageTrueRange(d["high"], d["low"], d["close"], window=14).average_true_range().bfill()
    bb = BollingerBands(d["close"], window=20, window_dev=2)
    d["bb_upper"] = bb.bollinger_hband().bfill()
    d["bb_lower"] = bb.bollinger_lband().bfill()

    vol_sma = d["volume"].rolling(20).mean().replace(0, np.nan)
    d["vol_ratio"] = (d["volume"] / vol_sma).fillna(1.0)

    live = d.iloc[-1]
    closed = d.iloc[-2] if len(d) >= 2 else live
    prev = d.iloc[-3] if len(d) >= 3 else closed

    price = float(live["close"])
    ema20 = float(closed["ema20"]) if pd.notna(closed["ema20"]) else price
    ema50 = float(closed["ema50"]) if pd.notna(closed["ema50"]) else price
    ema100 = float(closed["ema100"]) if pd.notna(closed["ema100"]) else price
    adx = float(closed["adx"]) if pd.notna(closed["adx"]) else 0.0
    rsi = float(live["rsi"]) if pd.notna(live["rsi"]) else 50.0
    atr = max(float(closed["atr"]) if pd.notna(closed["atr"]) else price * 0.002, price * 0.0005, 1e-6)
    atr_pct = (atr / price) * 100.0 if price > 0 else 0.0
    bb_upper = float(closed["bb_upper"]) if pd.notna(closed["bb_upper"]) else price * 1.02
    bb_lower = float(closed["bb_lower"]) if pd.notna(closed["bb_lower"]) else price * 0.98
    vol_x = float(closed["vol_ratio"]) if pd.notna(closed["vol_ratio"]) else 1.0

    if ema20 > ema50 > ema100:
        trend_state = "STRONG_UP"
    elif ema20 < ema50 < ema100:
        trend_state = "STRONG_DOWN"
    else:
        trend_state = "SIDEWAYS"

    # Candlestick & Pullback patterns on closed bar (TA-Lib CDL* equivalent in pure pandas)
    patterns = []
    c_open, c_close, c_high, c_low = float(closed["open"]), float(closed["close"]), float(closed["high"]), float(closed["low"])
    p_open, p_close = float(prev["open"]), float(prev["close"])
    c_body = abs(c_close - c_open)
    safe_body = max(c_body, atr * 0.2, 1e-6)
    upper_wick = c_high - max(c_open, c_close)
    lower_wick = min(c_open, c_close) - c_low

    # [V12.2 TREND-ALIGNED PATTERNS] กรองแท่งเทียนให้ตรงฝั่งเทรนด์และยืนฝั่งเดียวกับ EMA20
    if trend_state == "STRONG_UP" and c_close >= ema20:
        if (p_close < p_open) and (c_close > c_open) and (c_close >= p_open) and (c_open <= p_close) and c_body >= atr * 0.35:
            patterns.append("BULL_ENGULFING")
        if (lower_wick / safe_body) >= 2.0 and lower_wick > upper_wick * 1.5:
            patterns.append("BULL_PINBAR")
        if c_low <= ema20 * 1.0030 and c_close > c_open:
            patterns.append("PULLBACK_UP")
    elif trend_state == "STRONG_DOWN" and c_close <= ema20:
        if (p_close > p_open) and (c_close < c_open) and (c_close <= p_open) and (c_open >= p_close) and c_body >= atr * 0.35:
            patterns.append("BEAR_ENGULFING")
        if (upper_wick / safe_body) >= 2.0 and upper_wick > lower_wick * 1.5:
            patterns.append("BEAR_PINBAR")
        if c_high >= ema20 * 0.9970 and c_close < c_open:
            patterns.append("PULLBACK_DOWN")

    # [V14.4 MODE A — S6_EMA20_DIP_BOTH] ดักรับตอนย่อแตะ EMA20 ไม่หลุด EMA50 (แชมป์ Backtest +8.44R)
    ema_20_50_dir = "UP" if ema20 > ema50 else ("DOWN" if ema20 < ema50 else "FLAT")
    if ema20 > ema50 and c_close < c_open and c_low <= ema20 and c_close > ema50:
        patterns.append("S6_DIP_UP")
    if ema20 < ema50 and c_close > c_open and c_high >= ema20 and c_close < ema50:
        patterns.append("S6_DIP_DOWN")

    now_th = datetime.now(TH_TZ)
    return {
        "candle_time": str(closed.get("time", "")),
        "live_time": str(live.get("time", "")),
        "hour_th": now_th.hour,
        "price": round(price, 4),
        "ema20": round(ema20, 4),
        "ema50": round(ema50, 4),
        "ema100": round(ema100, 4),
        "trend_state": trend_state,
        "ema_20_50_dir": ema_20_50_dir,
        "adx": round(adx, 2),
        "plus_di": round(float(closed["plus_di"]), 2),
        "minus_di": round(float(closed["minus_di"]), 2),
        "rsi": round(rsi, 2),
        "atr": round(atr, 4),
        "atr_pct": round(atr_pct, 3),
        "bb_upper": round(bb_upper, 4),
        "bb_lower": round(bb_lower, 4),
        "vol_x": round(vol_x, 2),
        "upper_wick_ratio": round(upper_wick / safe_body, 2),
        "lower_wick_ratio": round(lower_wick / safe_body, 2),
        "patterns": patterns,
    }


def _load_guard_state() -> dict:
    if GUARD_STATE_FILE.exists():
        try:
            data = json.loads(GUARD_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_guard_state(state: dict):
    GUARD_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    GUARD_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")



def check_open_position(symbol: str, exclude_modes: tuple[str, ...] = ("macro_boom", "crypto_boom")) -> tuple[bool, str]:
    """Max 1 PENDING order per symbol for standard modes (isolated from VIP macro_boom/crypto_boom legs)."""
    if not INDEX_CSV.exists():
        return True, "OK"
    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "status" not in df.columns or "symbol" not in df.columns:
            return True, "OK"
        sym_u = str(symbol or "").upper().strip()
        max_open = _env_int("MAX_OPEN_PER_SYMBOL", 1)
        mask = (
            (df["symbol"].astype(str).str.upper().str.strip() == sym_u)
            & (df["status"].astype(str).str.upper().str.strip() == "PENDING")
        )
        if "mode" in df.columns and exclude_modes:
            ex = {m.lower() for m in exclude_modes}
            mask = mask & (~df["mode"].astype(str).str.lower().str.strip().isin(ex))
        pending_df = df[mask]
        if len(pending_df) >= max_open:
            last_ref = str(pending_df.iloc[-1].get("ref_id", "-"))
            return False, f"VETO_OPEN_POSITION_EXISTS (มีไม้ {sym_u} ค้างอยู่แล้ว {len(pending_df)} ไม้ | {last_ref})"
    except Exception:
        pass
    return True, "OK"


def check_portfolio_cap(max_total_open: int | None = None) -> tuple[bool, str]:
    """Portfolio-wide open trade cap across ALL modes to prevent margin overflow on $100 account."""
    if not INDEX_CSV.exists():
        return True, "OK"
    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "status" not in df.columns:
            return True, "OK"
        cap = int(max_total_open) if max_total_open is not None else _env_int("MAX_PORTFOLIO_OPEN", 2)
        pending_all = df[df["status"].astype(str).str.upper().str.strip() == "PENDING"]
        if len(pending_all) >= cap:
            refs = ", ".join(pending_all["ref_id"].astype(str).tail(3).tolist())
            return False, f"VETO_PORTFOLIO_CAP (เปิดค้างรวมทุกโหมดเต็ม {len(pending_all)}/{cap} ไม้ | {refs})"
    except Exception:
        pass
    return True, "OK"


def check_daily_loss_only() -> tuple[bool, str]:
    """Global Daily MaxDrawdown guard (-5%/day across ALL modes) for VIP & Standard legs."""
    if not INDEX_CSV.exists():
        return True, "OK"
    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "status" not in df.columns or "pnl_usd" not in df.columns or "closed_at" not in df.columns:
            return True, "OK"
        now_th = datetime.now(TH_TZ).replace(tzinfo=None)
        today_prefix = now_th.strftime("%Y-%m-%d")
        done = df[df["status"].astype(str).str.upper().isin(["WIN", "LOSS", "BE", "TIMEOUT"])]
        today_df = done[done["closed_at"].astype(str).str.startswith(today_prefix)]
        if not today_df.empty:
            daily_pnl = float(pd.to_numeric(today_df["pnl_usd"], errors="coerce").fillna(0.0).sum())
            start_bal = _env_float("PORTFOLIO_USDT", 100.0)
            max_daily_loss_pct = _env_float("MAX_DAILY_LOSS_PCT", 5.0)
            loss_limit_usd = -(start_bal * (max_daily_loss_pct / 100.0))
            if daily_pnl <= loss_limit_usd:
                return False, f"🛑 Daily MaxDrawdown รวมทุกโหมด: วันนี้ติดลบ {daily_pnl:.2f}$ (เกิน -{max_daily_loss_pct:g}%) -> พักถึงเที่ยงคืน"
    except Exception:
        pass
    return True, "OK"


def get_htf_trend_state(symbol: str, interval: str) -> tuple[str, str]:
    """Enforce Higher-Timeframe EMA20 vs EMA50 lock (15m->1h, 1h->4h)."""
    tf_norm = str(interval or "15m").lower().strip()
    if is_gold_symbol(symbol) and tf_norm == "15m":
        htf = "4h"
    else:
        tf_map = {"5m": "15m", "10m": "1h", "15m": "1h", "1h": "4h", "4h": "1d"}
        htf = tf_map.get(tf_norm, "4h")
    try:
        from crypto_data.getter import Config as GetterConfig, get_candles
        prev_sym, prev_tf = GetterConfig.SYMBOL, GetterConfig.INTERVAL
        try:
            GetterConfig.SYMBOL = symbol
            GetterConfig.INTERVAL = htf
            hdf = get_candles(interval=htf, limit=120)
        finally:
            GetterConfig.SYMBOL = prev_sym
            GetterConfig.INTERVAL = prev_tf
        if hdf is None or len(hdf) < 55:
            return htf, "UNKNOWN"
        closes = pd.to_numeric(hdf["close"], errors="coerce").dropna()
        ema20 = float(EMAIndicator(closes, window=20).ema_indicator().iloc[-2])
        ema50 = float(EMAIndicator(closes, window=50).ema_indicator().iloc[-2])
        if ema20 > ema50:
            return htf, "UP"
        if ema20 < ema50:
            return htf, "DOWN"
        return htf, "FLAT"
    except Exception:
        return htf, "UNKNOWN"


def check_circuit_breaker(symbol: str = "") -> tuple[bool, str]:
    """Freqtrade-style Protections: StoplossGuard + Daily MaxDrawdown + pause_until timestamp."""
    now_th = datetime.now(TH_TZ).replace(tzinfo=None)
    state = _load_guard_state()

    # 1. Explicit pause_until check (DateTrigger pattern)
    pause_until_str = state.get("pause_until")
    if pause_until_str:
        try:
            pause_dt = datetime.fromisoformat(pause_until_str)
            if now_th < pause_dt:
                mins_left = int((pause_dt - now_th).total_seconds() // 60)
                return False, f"Circuit Breaker ล็อกพักพอร์ต (เหลือ {mins_left} นาที ถึง {pause_dt.strftime('%H:%M')} TH | เหตุผล: {state.get('reason', '-')})"
        except Exception:
            pass

    if not INDEX_CSV.exists():
        return True, "OK"

    try:
        df = pd.read_csv(INDEX_CSV)
        if df.empty or "status" not in df.columns:
            return True, "OK"
        std_mask = ~df["mode"].astype(str).str.lower().str.strip().isin(["macro_boom", "crypto_boom"]) if "mode" in df.columns else True
        closed = df[std_mask & df["status"].astype(str).str.upper().isin(["WIN", "LOSS"])].copy()
        if closed.empty:
            return True, "OK"

        max_consec_losses = _env_int("BREAKER_MAX_LOSSES", 3)
        pause_hours = _env_float("BREAKER_PAUSE_HOURS", 6.0)
        max_daily_loss_pct = _env_float("MAX_DAILY_LOSS_PCT", 5.0)
        start_bal = _env_float("PORTFOLIO_USDT", 100.0)

        # 2. StoplossGuard: Consecutive losses across portfolio
        if "closed_at" in closed.columns:
            closed = closed.sort_values("closed_at")
        if len(closed) >= max_consec_losses:
            tail = closed.tail(max_consec_losses)
            if all(str(s).upper() == "LOSS" for s in tail["status"]):
                last_closed_raw = str(tail.iloc[-1].get("closed_at", ""))
                try:
                    last_closed_dt = pd.to_datetime(last_closed_raw).to_pydatetime()
                    unlock_dt = last_closed_dt + timedelta(hours=pause_hours)
                    if now_th < unlock_dt:
                        reason = f"StoplossGuard: แพ้ติดกัน {max_consec_losses} ไม้ พัก {pause_hours:g} ชม."
                        state["pause_until"] = unlock_dt.isoformat()
                        state["reason"] = reason
                        _save_guard_state(state)
                        mins_left = int((unlock_dt - now_th).total_seconds() // 60)
                        return False, f"🛑 {reason} (เหลือ {mins_left} นาที)"
                except Exception:
                    pass

        # 3. Daily MaxDrawdown Guard
        if "pnl_usd" in closed.columns and "closed_at" in closed.columns:
            today_prefix = now_th.strftime("%Y-%m-%d")
            today_df = closed[closed["closed_at"].astype(str).str.startswith(today_prefix)]
            if not today_df.empty:
                daily_pnl = float(pd.to_numeric(today_df["pnl_usd"], errors="coerce").fillna(0.0).sum())
                loss_limit_usd = -(start_bal * (max_daily_loss_pct / 100.0))
                if daily_pnl <= loss_limit_usd:
                    tomorrow_dt = (now_th + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
                    reason = f"Daily MaxDrawdown: วันนี้ติดลบ {daily_pnl:.2f}$ (เกินเพดาน -{max_daily_loss_pct:g}%)"
                    state["pause_until"] = tomorrow_dt.isoformat()
                    state["reason"] = reason
                    _save_guard_state(state)
                    return False, f"🛑 {reason} -> หยุดเทรดจนถึงเที่ยงคืน"
    except Exception:
        pass

    return True, "OK"


def log_telemetry(record: dict):
    """Append pure-text JSONL record for DuckDB analysis (Zero Git bloat)."""
    try:
        TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
        record.setdefault("logged_at_th", datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S"))
        with TELEMETRY_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠️ บันทึก telemetry ไม่สำเร็จ: {e}")


def pre_ai_gate(symbol: str, interval: str, df: pd.DataFrame, force: bool = False) -> tuple[bool, str, dict]:
    """Pre-AI Veto Gate: Save AI API keys by rejecting sideways/exhausted markets in Python first."""
    regime = compute_market_regime(df)
    rules = get_asset_rules(symbol, interval)
    htf_tf, htf_dir = get_htf_trend_state(symbol, interval)
    regime["htf_tf"] = htf_tf
    regime["htf_trend"] = htf_dir

    if force:
        return True, "FORCED", regime

    cb_ok, cb_msg = check_circuit_breaker(symbol)
    if not cb_ok:
        return False, cb_msg, regime

    dl_ok, dl_msg = check_daily_loss_only()
    if not dl_ok:
        return False, dl_msg, regime

    cap_ok, cap_msg = check_portfolio_cap()
    if not cap_ok:
        return False, cap_msg, regime

    pos_ok, pos_msg = check_open_position(symbol)
    if not pos_ok:
        return False, pos_msg, regime

    if regime["hour_th"] in rules["blocked_hours"]:
        return False, f"VETO_BLOCKED_HOUR ({regime['hour_th']:02d}:00 TH)", regime

    if regime["adx"] < rules["adx_min"]:
        return False, f"VETO_LOW_ADX ({regime['adx']} < {rules['adx_min']} Sideways)", regime

    if rules.get("is_gold_mode_a"):
        eff_dir = regime.get("ema_20_50_dir", "FLAT")
        if eff_dir == "FLAT":
            return False, "VETO_EMA_FLAT (EMA20/50 ทับกัน)", regime
        if eff_dir == "UP" and htf_dir == "DOWN":
            return False, f"VETO_HTF_CONFLICT (Gold 15m UP สวนเทรนด์ใหญ่ {htf_tf} DOWN)", regime
        if eff_dir == "DOWN" and htf_dir == "UP":
            return False, f"VETO_HTF_CONFLICT (Gold 15m DOWN สวนเทรนด์ใหญ่ {htf_tf} UP)", regime
    else:
        if regime["trend_state"] == "SIDEWAYS":
            return False, "VETO_EMA_TANGLED (EMA20/50/100 ไม่เรียงตัวเป็นเทรนด์)", regime

        if regime["trend_state"] == "STRONG_UP" and regime["rsi"] >= rules["rsi_high"]:
            return False, f"VETO_RSI_OVERBOUGHT (UP @ RSI {regime['rsi']} >= {rules['rsi_high']})", regime

        if regime["trend_state"] == "STRONG_DOWN" and regime["rsi"] <= rules["rsi_low"]:
            return False, f"VETO_RSI_OVERSOLD (DOWN @ RSI {regime['rsi']} <= {rules['rsi_low']})", regime

        if regime["trend_state"] == "STRONG_UP" and htf_dir == "DOWN":
            return False, f"VETO_HTF_CONFLICT (UP สวนเทรนด์ใหญ่ {htf_tf} DOWN)", regime
        if regime["trend_state"] == "STRONG_DOWN" and htf_dir == "UP":
            return False, f"VETO_HTF_CONFLICT (DOWN สวนเทรนด์ใหญ่ {htf_tf} UP)", regime

    return True, "PASS", regime


def post_ai_veto(
    symbol: str,
    interval: str,
    res: dict,
    df: pd.DataFrame,
    snapshot: dict | None = None,
    payload: dict | None = None,
    dry_run: bool = False,
) -> tuple[bool, list[str], dict]:
    """4-Layer Hard Veto in Python before chart plotting or Telegram dispatch."""
    regime = compute_market_regime(df)
    rules = get_asset_rules(symbol, interval)
    reasons = []

    side = str(res.get("scenario", "")).lower().strip()
    if side in ("buy", "long"):
        side = "up"
    elif side in ("sell", "short"):
        side = "down"

    entry = float(res.get("entry_price", 0) or 0)
    tp = float(res.get("target_price", 0) or 0)
    sl = float(res.get("stop_loss", 0) or 0)
    conf = float(res.get("confidence", 0) or 0)

    if side not in ("up", "down") or entry <= 0 or tp <= 0 or sl <= 0:
        reasons.append("INVALID_PRICE_OR_SIDE")
    else:
        sl_dist_pct = abs(entry - sl) / entry * 100.0
        tp_dist_pct = abs(tp - entry) / entry * 100.0
        rr = (tp_dist_pct / sl_dist_pct) if sl_dist_pct > 0 else 0.0

        is_news_event = str(_load_env().get("TSS_NEWS_EVENT_MODE", "0")).strip() == "1"

        # Veto 1: Strict Numerical EMA Trend Lock + ADX Regime (ข้ามเฉพาะโหมดข่าวช็อกโลก)
        if not is_news_event:
            if regime["adx"] < rules["adx_min"]:
                reasons.append(f"VETO1_LOW_ADX ({regime['adx']} < {rules['adx_min']})")
            if rules.get("is_gold_mode_a"):
                eff_dir = regime.get("ema_20_50_dir", "FLAT")
                if eff_dir == "UP" and side == "down":
                    reasons.append("VETO1_COUNTER_EMA20_50_UP (ห้ามชอร์ตสวนขาขึ้น)")
                elif eff_dir == "DOWN" and side == "up":
                    reasons.append("VETO1_COUNTER_EMA20_50_DOWN (ห้ามบายสวนขาลง)")
                elif eff_dir == "FLAT":
                    reasons.append("VETO1_EMA_FLAT")
            else:
                if regime["trend_state"] == "STRONG_UP" and side == "down":
                    reasons.append("VETO1_COUNTER_EMA_UPTREND (ห้ามชอร์ตสวนขาขึ้น)")
                elif regime["trend_state"] == "STRONG_DOWN" and side == "up":
                    reasons.append("VETO1_COUNTER_EMA_DOWNTREND (ห้ามบายสวนขาลง)")
                elif regime["trend_state"] == "SIDEWAYS":
                    reasons.append("VETO1_EMA_SIDEWAYS")

            htf_tf, htf_dir = get_htf_trend_state(symbol, interval)
            if side == "up" and htf_dir == "DOWN":
                reasons.append(f"VETO1_HTF_CONFLICT (UP สวน {htf_tf} DOWN)")
            elif side == "down" and htf_dir == "UP":
                reasons.append(f"VETO1_HTF_CONFLICT (DOWN สวน {htf_tf} UP)")

        # Veto 2: RSI Exhaustion & Bollinger Boundary (ข้ามสำหรับ Gold Mode A 15m และโหมดข่าวช็อกโลก)
        if not is_news_event and not rules.get("is_gold_mode_a"):
            if side == "up" and regime["rsi"] >= rules["rsi_high"]:
                reasons.append(f"VETO2_RSI_OVERBOUGHT ({regime['rsi']} >= {rules['rsi_high']})")
            if side == "down" and regime["rsi"] <= rules["rsi_low"]:
                reasons.append(f"VETO2_RSI_OVERSOLD ({regime['rsi']} <= {rules['rsi_low']})")
            if side == "up" and entry >= regime["bb_upper"] * 1.001:
                reasons.append("VETO2_STRETCHED_ABOVE_BB_UPPER")
            if side == "down" and entry <= regime["bb_lower"] * 0.999:
                reasons.append("VETO2_STRETCHED_BELOW_BB_LOWER")

        # [V15.6 MODE A AUTO-CALIBRATE] ทอง 15m ล็อก SL/TP = 2.0 ATR และปัดเศษออกด้านนอกไม่ให้หลุด 0.25%
        if rules.get("is_gold_mode_a") and not reasons:
            mode_a_sl_pct = max(rules["sl_min_pct"], round(regime["atr_pct"] * rules["sl_atr_mult"], 3))
            mode_a_tp_pct = max(rules["sl_min_pct"], round(regime["atr_pct"] * rules["tp_atr_mult"], 3))
            sl = _round_outward(entry * (1.0 - mode_a_sl_pct / 100.0), away_up=False) if side == "up" else _round_outward(entry * (1.0 + mode_a_sl_pct / 100.0), away_up=True)
            tp = _round_outward(entry * (1.0 + mode_a_tp_pct / 100.0), away_up=True) if side == "up" else _round_outward(entry * (1.0 - mode_a_tp_pct / 100.0), away_up=False)
            res["stop_loss"] = sl
            res["target_price"] = tp
            sl_dist_pct = abs(entry - sl) / entry * 100.0
            tp_dist_pct = abs(tp - entry) / entry * 100.0
            rr = (tp_dist_pct / sl_dist_pct) if sl_dist_pct > 0 else 1.0
            res["rr"] = round(rr, 2)

        # Veto 3: Anti-Noise SL Floor (Lab Green Zone + sl_atr_mult * ATR) + Outward Auto-Snap
        min_sl_required = max(rules["sl_min_pct"], round(regime["atr_pct"] * rules.get("sl_atr_mult", 1.2), 3))
        if 0 < sl_dist_pct < (min_sl_required - 1e-4) and sl_dist_pct >= (min_sl_required * 0.80):
            sl = _round_outward(entry * (1.0 - min_sl_required / 100.0), away_up=False) if side == "up" else _round_outward(entry * (1.0 + min_sl_required / 100.0), away_up=True)
            res["stop_loss"] = sl
            sl_dist_pct = abs(entry - sl) / entry * 100.0
            rr = (tp_dist_pct / sl_dist_pct) if sl_dist_pct > 0 else 0.0
        if sl_dist_pct < (min_sl_required - 1e-4):
            reasons.append(f"VETO3_TIGHT_SL ({sl_dist_pct:.2f}% < floor {min_sl_required:.2f}%)")

        # Veto 4: Economics (RR & Fee Coverage) + Auto-Snap TP
        if 0 < rr < rules["rr_min"] and rr >= (rules["rr_min"] * 0.85) and sl_dist_pct >= (min_sl_required - 1e-4):
            target_pct = sl_dist_pct * (rules["rr_min"] + 0.05)
            tp = _round_outward(entry * (1.0 + target_pct / 100.0), away_up=True) if side == "up" else _round_outward(entry * (1.0 - target_pct / 100.0), away_up=False)
            res["target_price"] = tp
            tp_dist_pct = abs(tp - entry) / entry * 100.0
            rr = (tp_dist_pct / sl_dist_pct) if sl_dist_pct > 0 else 0.0
            res["rr"] = round(rr, 2)
        if rr < rules["rr_min"]:
            reasons.append(f"VETO4_LOW_RR ({rr:.2f} < {rules['rr_min']})")
        min_tp_fee = rules["fee_rt_pct"] * 4.0
        if tp_dist_pct < min_tp_fee:
            reasons.append(f"VETO4_FEE_EATS_PROFIT (TP {tp_dist_pct:.2f}% < 4xFee {min_tp_fee:.2f}%)")

    # Extract macro/orderbook context if available
    ob_imb = float((snapshot or {}).get("orderbook_imbalance", 0.0) or 0.0)
    bs_ratio = float((snapshot or {}).get("buy_sell_ratio", 1.0) or 1.0)
    mc = (payload or {}).get("derived_features", {}).get("market_context", {}) if isinstance(payload, dict) else {}
    funding = mc.get("derivatives", {}).get("funding_rate_pct") if isinstance(mc, dict) else None

    telemetry_obj = {
        "event_type": "SHADOW_VETO" if reasons else "APPROVED_PENDING_ARCHIVE",
        "symbol": str(symbol).upper(),
        "interval": str(interval).lower(),
        "side": side.upper(),
        "entry_price": entry,
        "target_price": tp,
        "stop_loss": sl,
        "confidence": conf,
        "model_name": str(res.get("model_name", "-")),
        "adx": regime["adx"],
        "rsi": regime["rsi"],
        "atr_pct": regime["atr_pct"],
        "trend_state": regime["trend_state"],
        "hour_th": regime["hour_th"],
        "ob_imbalance": round(ob_imb, 4),
        "buy_sell_ratio": round(bs_ratio, 3),
        "funding_rate_pct": funding,
        "patterns": ",".join(regime["patterns"]),
        "veto_reasons": " | ".join(reasons) if reasons else "",
    }

    if reasons:
        if not dry_run:
            log_telemetry(telemetry_obj)
        return False, reasons, telemetry_obj

    # Save approved telemetry so chart_archiver.py can bind ref_id (skip on dry_run)
    if not dry_run:
        try:
            LAST_APPROVED_FILE.parent.mkdir(parents=True, exist_ok=True)
            LAST_APPROVED_FILE.write_text(json.dumps(telemetry_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return True, [], telemetry_obj
