import csv
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path
from PIL import Image, ImageDraw

TH_TZ = timezone(timedelta(hours=7))
BASE_DIR = Path(__file__).resolve().parent.parent
CHARTS_ROOT = BASE_DIR / "charts"
INDEX_CSV = CHARTS_ROOT / "chart_index.csv"
LAST_APPROVED_FILE = BASE_DIR / "cache" / "last_approved_telemetry.json"
HEADERS = [
    "ref_id", "record_id", "timestamp", "mode", "interval", "symbol",
    "scenario", "entry_price", "target_price", "stop_loss", "confidence",
    "rr", "model_name", "status", "pnl_pct", "closed_at", "chart_path",
    "pnl_usd", "fee_usd", "balance_after",
]


def now_th():
    return datetime.now(TH_TZ)


def _normalize_side(val: str) -> str:
    s = str(val or "").lower().strip()
    if s in ("up", "buy", "long"):
        return "UP"
    if s in ("down", "sell", "short"):
        return "DOWN"
    return "UNKNOWN"


def _get_latest_analysis_meta(symbol: str) -> dict:
    meta = {
        "record_id": "-",
        "scenario": "UNKNOWN",
        "entry_price": 0.0,
        "target_price": 0.0,
        "stop_loss": 0.0,
        "confidence": 0.0,
        "rr": 0.0,
        "model_name": "-",
        "signal_time": now_th().strftime("%Y-%m-%d %H:%M:%S"),
    }

    sig_meta_file = BASE_DIR / "cache" / "last_signal_meta.json"
    if sig_meta_file.exists():
        try:
            sm = json.loads(sig_meta_file.read_text(encoding="utf-8"))
            if isinstance(sm, dict) and str(sm.get("symbol", "")).upper() == symbol.upper():
                for k in ("entry_price", "target_price", "stop_loss", "confidence", "rr", "model_name", "signal_time"):
                    if sm.get(k) not in (None, "", 0, 0.0, "-"):
                        meta[k] = sm[k]
                if sm.get("scenario"):
                    meta["scenario"] = _normalize_side(sm["scenario"])
        except Exception:
            pass

    if LAST_APPROVED_FILE.exists():
        try:
            ap = json.loads(LAST_APPROVED_FILE.read_text(encoding="utf-8"))
            if isinstance(ap, dict) and str(ap.get("symbol", "")).upper() == symbol.upper():
                if float(meta.get("confidence") or 0) <= 0 and ap.get("confidence"):
                    meta["confidence"] = ap["confidence"]
                if meta.get("model_name") in ("-", "", None) and ap.get("model_name"):
                    meta["model_name"] = ap["model_name"]
        except Exception:
            pass

    req_file = BASE_DIR / "cache" / "request.json"
    if req_file.exists():
        try:
            data = json.loads(req_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                data = data[-1]
            if isinstance(data, dict):
                for k in ("record_id", "entry_price", "target_price", "stop_loss", "confidence", "rr", "model_name", "signal_time"):
                    if k in data and data[k] is not None:
                        meta[k] = data[k]
                raw_sc = data.get("scenario") or data.get("predicted_label")
                if raw_sc:
                    meta["scenario"] = _normalize_side(raw_sc)
        except Exception:
            pass

    pending_file = BASE_DIR / "cache" / "pending_live_signals.json"
    if pending_file.exists():
        try:
            plist = json.loads(pending_file.read_text(encoding="utf-8"))
            for item in reversed(plist):
                if str(item.get("symbol", "")).upper() == symbol.upper():
                    if item.get("record_id"):
                        meta["record_id"] = item.get("record_id")
                    side = _normalize_side(item.get("predicted_label") or item.get("scenario") or "")
                    if side != "UNKNOWN":
                        meta["scenario"] = side
                    for k in ("entry_price", "target_price", "stop_loss"):
                        if item.get(k) not in (None, "", 0, 0.0):
                            meta[k] = item[k]
                    break
        except Exception:
            pass

    try:
        e, tp, sl = float(meta["entry_price"]), float(meta["target_price"]), float(meta["stop_loss"])
        sc = _normalize_side(meta["scenario"])
        if sc == "UNKNOWN" and e > 0 and tp > 0 and sl > 0:
            if tp > e and sl < e:
                meta["scenario"] = "UP"
                sc = "UP"
            elif tp < e and sl > e:
                meta["scenario"] = "DOWN"
                sc = "DOWN"
        if e > 0 and tp > 0 and sl > 0 and float(meta["rr"] or 0) <= 0:
            gain = (tp - e) if sc == "UP" else (e - tp)
            risk = (e - sl) if sc == "UP" else (sl - e)
            if gain > 0 and risk > 0:
                meta["rr"] = round(gain / risk, 2)
    except Exception:
        pass

    return meta


def _stamp_reference_banner(img_path: Path, ref_id: str, mode: str, symbol: str, interval: str, meta: dict):
    try:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        banner_h = 36
        canvas = Image.new("RGB", (w, h + banner_h), color=(24, 26, 32))
        canvas.paste(img, (0, banner_h))

        draw = ImageDraw.Draw(canvas)
        side = str(meta.get("scenario", "")).upper()
        banner_text = (
            f"[{ref_id} TH]  {mode.upper()} {interval} | {symbol} ({side})  |  "
            f"Entry: {meta.get('entry_price', 0)} | TP: {meta.get('target_price', 0)} | "
            f"SL: {meta.get('stop_loss', 0)} | Conf: {meta.get('confidence', 0)}"
        )
        draw.text((12, 10), banner_text, fill=(240, 244, 248))
        canvas.save(img_path)
    except Exception as e:
        print(f"⚠️ ไม่สามารถประทับป้ายบนรูปได้: {e}")


def _bind_live_telemetry(ref_id: str, mode: str, symbol: str, interval: str, meta: dict):
    try:
        from helper.risk_guard import log_telemetry
        snap = {}
        if LAST_APPROVED_FILE.exists():
            raw = json.loads(LAST_APPROVED_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and str(raw.get("symbol", "")).upper() == symbol.upper():
                snap = raw
        snap.update({
            "event_type": "LIVE_TRADE",
            "ref_id": ref_id,
            "mode": mode,
            "symbol": symbol,
            "interval": interval,
            "side": _normalize_side(meta.get("scenario", snap.get("side", "UNKNOWN"))),
            "entry_price": float(meta.get("entry_price", snap.get("entry_price", 0)) or 0),
            "target_price": float(meta.get("target_price", snap.get("target_price", 0)) or 0),
            "stop_loss": float(meta.get("stop_loss", snap.get("stop_loss", 0)) or 0),
            "rr": float(meta.get("rr", 0) or 0),
        })
        log_telemetry(snap)
    except Exception:
        pass


def archive_chart(mode: str, symbol: str, interval: str, min_mtime: float = 0.0) -> str | None:
    candidates = list(BASE_DIR.glob("*.png")) + list((BASE_DIR / "cache").glob("*.png"))
    if min_mtime > 0:
        candidates = [p for p in candidates if p.stat().st_mtime >= min_mtime]
    if not candidates:
        return None

    latest_img = max(candidates, key=lambda p: p.stat().st_mtime)
    meta = _get_latest_analysis_meta(symbol)

    now_str = now_th().strftime("%Y%m%d_%H%M%S")
    mode_clean = mode.lower().strip()
    tf_clean = interval.lower().strip()
    sym_clean = symbol.upper().strip()
    side_clean = _normalize_side(meta.get("scenario", "UNKNOWN"))

    ref_id = f"REF-{mode_clean.upper()}-{tf_clean.upper()}-{now_str}"
    target_dir = CHARTS_ROOT / mode_clean / tf_clean / sym_clean
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_file = target_dir / f"{ref_id}_{sym_clean}_{side_clean}.png"
    shutil.copy2(latest_img, dest_file)
    _stamp_reference_banner(dest_file, ref_id, mode_clean, sym_clean, tf_clean, meta)

    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = INDEX_CSV.exists() and INDEX_CSV.stat().st_size > 0
    if file_exists:
        with INDEX_CSV.open("r", encoding="utf-8") as _rf:
            _first = _rf.readline().strip()
        fieldnames = [c.strip() for c in _first.split(",") if c.strip()] or HEADERS
    else:
        fieldnames = HEADERS
    with INDEX_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "ref_id": ref_id,
            "record_id": meta.get("record_id", "-"),
            "timestamp": now_th().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode_clean,
            "interval": tf_clean,
            "symbol": sym_clean,
            "scenario": side_clean,
            "entry_price": meta.get("entry_price", 0),
            "target_price": meta.get("target_price", 0),
            "stop_loss": meta.get("stop_loss", 0),
            "confidence": meta.get("confidence", 0),
            "rr": meta.get("rr", 0),
            "model_name": meta.get("model_name", "-"),
            "status": "PENDING",
            "pnl_pct": 0.0,
            "closed_at": "-",
            "chart_path": str(dest_file.relative_to(BASE_DIR)),
        })

    _bind_live_telemetry(ref_id, mode_clean, sym_clean, tf_clean, meta)
    print(f"🗂️ จัดเก็บชาร์ตเรียบร้อย: {dest_file.relative_to(BASE_DIR)} ({ref_id})")
    return ref_id
