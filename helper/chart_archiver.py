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
HEADERS = [
    "ref_id", "record_id", "timestamp", "mode", "interval", "symbol",
    "scenario", "entry_price", "target_price", "stop_loss", "confidence",
    "rr", "model_name", "status", "pnl_pct", "closed_at", "chart_path",
]


def now_th():
    return datetime.now(TH_TZ)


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

    req_file = BASE_DIR / "cache" / "request.json"
    if req_file.exists():
        try:
            data = json.loads(req_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                data = data[-1]
            if isinstance(data, dict):
                meta.update({k: data[k] for k in meta if k in data and data[k] is not None})
        except Exception:
            pass

    pending_file = BASE_DIR / "cache" / "pending_live_signals.json"
    if pending_file.exists():
        try:
            plist = json.loads(pending_file.read_text(encoding="utf-8"))
            for item in reversed(plist):
                if str(item.get("symbol", "")).upper() == symbol.upper():
                    meta["record_id"] = item.get("record_id", meta["record_id"])
                    for k in ("entry_price", "target_price", "stop_loss"):
                        if item.get(k):
                            meta[k] = item[k]
                    break
        except Exception:
            pass

    try:
        e, tp, sl = float(meta["entry_price"]), float(meta["target_price"]), float(meta["stop_loss"])
        sc = str(meta["scenario"]).lower().strip()
        if e > 0 and tp > 0 and sl > 0 and float(meta["rr"] or 0) <= 0:
            gain = (tp - e) if sc == "up" else (e - tp)
            risk = (e - sl) if sc == "up" else (sl - e)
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
    side_clean = str(meta.get("scenario", "NA")).upper()

    ref_id = f"REF-{mode_clean.upper()}-{tf_clean.upper()}-{now_str}"
    target_dir = CHARTS_ROOT / mode_clean / tf_clean / sym_clean
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_file = target_dir / f"{ref_id}_{sym_clean}_{side_clean}.png"
    shutil.copy2(latest_img, dest_file)
    _stamp_reference_banner(dest_file, ref_id, mode_clean, sym_clean, tf_clean, meta)

    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = INDEX_CSV.exists()
    with INDEX_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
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

    print(f"🗂️ จัดเก็บชาร์ตเรียบร้อย: {dest_file.relative_to(BASE_DIR)} ({ref_id})")
    return ref_id
