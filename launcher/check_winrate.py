import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from helper.feedback_tracker import _get_eval_candles


def evaluate_signals():
    index_csv = BASE_DIR / "charts" / "chart_index.csv"
    req_csv = BASE_DIR / "cache" / "requests.csv"

    if index_csv.exists():
        df = pd.read_csv(index_csv)
    elif req_csv.exists():
        df = pd.read_csv(req_csv)
    else:
        print("ยังไม่มีข้อมูลสัญญาณให้ตรวจสอบครับ")
        return

    df = df[df["scenario"].astype(str).str.lower().isin(["up", "down"])].copy()
    if df.empty:
        print("ยังไม่พบสัญญาณเข้าเทรด (UP/DOWN) ในระบบ")
        return

    results, candle_cache = [], {}
    net_r = 0.0

    for _, row in df.iterrows():
        sym = str(row.get("symbol", "BTCUSDT")).upper()
        tf = str(row.get("interval", "5m")).lower()
        side = str(row.get("scenario", "")).lower()
        entry = float(row.get("entry_price", 0) or 0)
        tp = float(row.get("target_price", 0) or 0)
        sl = float(row.get("stop_loss", 0) or 0)
        rr = float(row.get("rr", 0) or 0)
        if rr <= 0 and entry > 0 and tp > 0 and sl > 0:
            gain = (tp - entry) if side == "up" else (entry - tp)
            risk = (entry - sl) if side == "up" else (sl - entry)
            rr = round(gain / risk, 2) if risk > 0 else 1.0

        sig_time = pd.to_datetime(row.get("timestamp") or row.get("signal_time"))
        ref_id = str(row.get("ref_id", "-"))
        status = str(row.get("status", "PENDING")).upper()
        hit_time = str(row.get("closed_at", "-"))

        if status in ("WIN", "LOSS"):
            outcome = "✅ WIN (ถึง TP)" if status == "WIN" else "❌ LOSS (โดน SL)"
        else:
            key = (sym, tf)
            if key not in candle_cache:
                try:
                    candle_cache[key] = _get_eval_candles(sym, tf)
                except Exception:
                    candle_cache[key] = pd.DataFrame()
            c_df = candle_cache[key]
            future_bars = c_df[c_df["time"] >= sig_time] if not c_df.empty else pd.DataFrame()
            outcome, hit_time = "PENDING (กำลังวิ่ง)", "-"
            for _, bar in future_bars.iterrows():
                hi, lo, bt = float(bar["high"]), float(bar["low"]), str(bar["time"])
                if side == "up":
                    if lo <= sl:
                        outcome, hit_time = "❌ LOSS (โดน SL)", bt
                        break
                    if hi >= tp:
                        outcome, hit_time = "✅ WIN (ถึง TP)", bt
                        break
                elif side == "down":
                    if hi >= sl:
                        outcome, hit_time = "❌ LOSS (โดน SL)", bt
                        break
                    if lo <= tp:
                        outcome, hit_time = "✅ WIN (ถึง TP)", bt
                        break

        if "WIN" in outcome:
            net_r += (rr if rr > 0 else 1.0)
        elif "LOSS" in outcome:
            net_r -= 1.0

        results.append({
            "Ref_ID": ref_id, "เวลา (ไทย)": str(sig_time), "เหรียญ": sym, "TF": tf,
            "ฝั่ง": side.upper(), "Entry": entry, "TP": tp, "SL": sl, "RR": f"1:{rr:.2f}",
            "ผลลัพธ์จริง": outcome, "เวลาปิดไม้": hit_time,
        })

    res_df = pd.DataFrame(results)
    print("=" * 105)
    print("📊 รายงานตรวจสอบความแม่นยำย้อนหลัง (เทียบกราฟจริง OKX / Yahoo เวลาไทย)")
    print("=" * 105)
    print(res_df.to_string(index=False))

    wins = int(res_df["ผลลัพธ์จริง"].str.contains("WIN").sum())
    losses = int(res_df["ผลลัพธ์จริง"].str.contains("LOSS").sum())
    closed = wins + losses
    print("\n" + "-" * 55)
    print(f"สรุปผล: ชนะ {wins} ไม้ | แพ้ {losses} ไม้ | กำลังวิ่ง {len(res_df) - closed} ไม้")
    if closed > 0:
        print(f"🎯 Win Rate: {(wins / closed) * 100:.2f}% | 💰 Net R: {net_r:+.2f}R")
    print("-" * 55)


if __name__ == "__main__":
    evaluate_signals()
