# -*- coding: utf-8 -*-
"""Layer 3/4: Cause-Effect & Mistake Memory DB + 2025 (ปี 68) Gold Volatility Playbook."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_FILE = BASE_DIR / "cache" / "cause_effect_db.jsonl"
TH_TZ = timezone(timedelta(hours=7))

GOLD_2025_PLAYBOOK = """
=== 2025 (ปี 68) GOLD VOLATILITY REGIME PLAYBOOK ===
1. Tariff & Geopolitical Whipsaw: ข่าวภาษี/สงครามทำให้ทองพุ่งแรงแล้วตบไส้กิน SL บ่อย ห้ามไล่ราคาเมื่อ RSI > 65 หรือราคาห่าง EMA20 เกิน 0.6%
2. Central Bank & Safe-Haven Floor: ในปี 2025 ทองคำมีแรงซื้อรับจากธนาคารกลางและภาวะกลัวความเสี่ยง การ Short สวนเทรนด์ 4h ที่เป็นขาขึ้นมีโอกาสโดนลากสูงมาก
3. DXY + US10Y Confluence: ทองคำวิ่งแรงและเป็นเทรนด์จริงที่สุดเมื่อ DXY และ US10Y วิ่งไปทางเดียวกัน (เช่น ทั้งคู่ร่วง = ทองพุ่งชัด) แต่ถ้า DXY กับ US10Y ขัดแย้งกัน ตลาดมักสะบัด Sideways
4. High-Impact News Trap: ก่อน/หลังประกาศ CPI, NFP, FOMC 30-60 นาที ไส้เทียนจะยาวผิดปกติ ควรรอแท่ง 1h ปิดยืนยันโครงสร้างก่อนเข้า
"""


def append_cause_effect_record(record: dict):
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec.setdefault("logged_at", datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S TH"))
    with DB_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record_trade_outcome(
    ref_id: str,
    symbol: str,
    side: str,
    status: str,
    pnl_usd: float,
    macro_shocks: list[str] | None = None,
    note: str = "",
):
    """บันทึกผลปิดไม้จริง (WIN / LOSS / BE) ลงคลังความจำเพื่อใช้สอน AI ในรอบถัดไป"""
    lesson = ""
    st = str(status or "").upper()
    if st == "LOSS":
        lesson = f"MISTAKE_WARNING: {symbol} {side.upper()} แพ้ ({pnl_usd:+.2f}$) ภายใต้ปัจจัย {macro_shocks or ['NORMAL']} — ระวังการเข้าซ้ำทรงเดิม"
    elif st == "WIN":
        lesson = f"WIN_PATTERN: {symbol} {side.upper()} ชนะ ({pnl_usd:+.2f}$) ภายใต้ปัจจัย {macro_shocks or ['NORMAL']}"
    elif st == "BE":
        lesson = f"BE_SAVED: {symbol} {side.upper()} รอดด้วยบังทุน 55% ({pnl_usd:+.2f}$)"

    append_cause_effect_record({
        "type": "TRADE_OUTCOME",
        "ref_id": ref_id,
        "symbol": str(symbol).upper(),
        "side": str(side).upper(),
        "status": st,
        "pnl_usd": round(float(pnl_usd or 0.0), 2),
        "macro_shocks": macro_shocks or [],
        "lesson": lesson,
        "note": note,
    })


def recall_relevant_lessons(symbol: str, limit: int = 6) -> str:
    """ดึงบทเรียนไม้ที่เคยชนะ/พลาดล่าสุดของสินทรัพย์นี้มาแนบให้ Debate Agent อ่าน"""
    lines = []
    if "XAU" in symbol.upper() or "GOLD" in symbol.upper():
        lines.append(GOLD_2025_PLAYBOOK.strip())

    if DB_FILE.exists():
        matched = []
        try:
            for raw in DB_FILE.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if row.get("type") == "TRADE_OUTCOME" and str(row.get("symbol", "")).upper() == symbol.upper():
                    matched.append(row)
        except Exception:
            pass
        if matched:
            lines.append("\n=== PAST TRADE MEMORY (WIN / LOSS LESSONS) ===")
            for m in matched[-limit:]:
                lines.append(f"- [{m.get('logged_at')}] {m.get('lesson')}")
    return "\n".join(lines).strip()
