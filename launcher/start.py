import os
import sys
import time
import signal
import subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta

TH_TZ = timezone(timedelta(hours=7))
BASE_DIR = Path(__file__).resolve().parent.parent


def ask_choice(title: str, options: dict, default_key: str) -> str:
    print(f"\n📌 {title}")
    for k, label in options.items():
        mark = " (ค่าเริ่มต้น)" if k == default_key else ""
        print(f"   [{k}] {label}{mark}")
    ans = input(f"👉 เลือกหมายเลข [กด Enter = {default_key}]: ").strip()
    return ans if ans in options else default_key


def main():
    os.chdir(BASE_DIR)
    now_str = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S (เวลาไทย)")
    print("=" * 72)
    print(f"🚀 ศูนย์ควบคุมระบบเทรดอัตโนมัติ (TRADING LAUNCHER) | {now_str}")
    print("=" * 72)

    mode = ask_choice(
        "ขั้นตอนที่ 1: เลือกรูปแบบการทำงานที่ต้องการรัน",
        {
            "1": "เทรดระยะสั้น (Scalp) — จับจังหวะสวิง/ไส้เทียน/วอลุ่ม (5m / 10m / 15m)",
            "2": "เทรดชนข่าว / มหภาค (News & Macro) — ข่าวด่วน + ForexFactory USD (15m-1d)",
            "3": "รันคู่ขนาน Scalp + News พร้อมกัน",
            "4": "โหมด Hybrid กราฟล้วน (รองรับทองคำ XAUUSD + คริปโต 15m)",
            "5": "บอทตัวที่ 2 (Feedback Bot) — เฝ้าตรวจผล WIN/LOSS ย้อนกลับเข้า Telegram",
            "6": "ดูรายงาน Win Rate & Net R ย้อนหลัง (check_winrate.py)",
        },
        "1",
    )

    if mode == "5":
        subprocess.run([sys.executable, "-u", "feedback_bot.py", "--sleep", "60"])
        return
    if mode == "6":
        subprocess.run([sys.executable, "-u", "launcher/check_winrate.py"])
        return

    sym_choice = ask_choice(
        "ขั้นตอนที่ 2: เลือกคู่เทรดที่ต้องการโฟกัส",
        {
            "1": "BTCUSDT (Bitcoin)",
            "2": "SOLUSDT (Solana)",
            "3": "ETHUSDT (Ethereum)",
            "4": "XAUUSD (ทองคำ Gold)",
            "5": "พิมพ์ชื่อคู่เทรดเอง (เช่น XRPUSDT, BTCUSDT XAUUSD)",
        },
        "4" if mode == "4" else "1",
    )
    if sym_choice in ("1", "2", "3", "4"):
        symbols = [{"1": "BTCUSDT", "2": "SOLUSDT", "3": "ETHUSDT", "4": "XAUUSD"}[sym_choice]]
    else:
        raw = input("👉 พิมพ์ชื่อคู่เทรดคั่นด้วยเว้นวรรค: ").strip().upper() or "BTCUSDT"
        symbols = raw.split()

    scalp_tf = "5m"
    if mode in ("1", "3"):
        tf_choice = ask_choice(
            "ขั้นตอนที่ 3: เลือกไทม์เฟรมฝั่งเทรดสั้น",
            {"1": "5m (แนะนำ)", "2": "10m", "3": "15m"},
            "1",
        )
        scalp_tf = {"1": "5m", "2": "10m", "3": "15m"}[tf_choice]

    news_tf = "1h"
    if mode in ("2", "3"):
        tf_choice = ask_choice(
            "ขั้นตอนที่ 3 (โหมดข่าว): เลือกไทม์เฟรมสำหรับวิเคราะห์ข่าว (ถือหลัก ชม./ข้ามวัน)",
            {"1": "15m", "2": "30m", "3": "1h (แนะนำ)", "4": "2h", "5": "4h", "6": "1d"},
            "3",
        )
        news_tf = {"1": "15m", "2": "30m", "3": "1h", "4": "2h", "5": "4h", "6": "1d"}[tf_choice]

    sig_choice = ask_choice(
        "ขั้นตอนที่ 4: เลือกรูปแบบการส่งสัญญาณและการรัน",
        {
            "1": "รันต่อเนื่อง (Loop) + ส่ง Telegram จริง",
            "2": "รันต่อเนื่อง (Loop) + Dry-Run ดูผลในจออย่างเดียว",
            "3": "ยิงทดสอบวิเคราะห์ทันที 1 รอบเดี๋ยวนี้ (Force Once + ส่ง Telegram)",
        },
        "1",
    )

    scalp_cmd = [
        sys.executable, "-u", "scalp_watcher.py", "-s", *symbols,
        "--provider", "auto", "--interval", scalp_tf, "--higher-tf", "15m", "1h",
        "--conf", "0.55", "--cooldown", "20", "--sleep", "45", "--quant",
    ]
    news_cmd = [
        sys.executable, "-u", "boom_hunter.py", "-s", symbols[0],
        "--interval", news_tf, "--cooldown", "360",
    ]
    hybrid_cmd = [
        sys.executable, "-u", "hybrid_watcher.py", "-s", *symbols,
        "--interval", "15m", "--higher-tf", "1h", "4h",
        "--conf", "0.58", "--gain", "0.40", "--sleep", "60", "--quant",
    ]

    for c in (scalp_cmd, hybrid_cmd):
        if sig_choice == "2":
            c.append("--dry-run")
        elif sig_choice == "3":
            c.extend(["--mode", "once", "--force"])
        else:
            c.extend(["--mode", "loop"])

    if sig_choice == "2":
        news_cmd.append("--dry-run")
    elif sig_choice == "3":
        news_cmd.append("--force")

    if mode == "1":
        subprocess.run(scalp_cmd)
    elif mode == "2":
        subprocess.run(news_cmd)
    elif mode == "4":
        subprocess.run(hybrid_cmd)
    else:
        procs = [subprocess.Popen(scalp_cmd), subprocess.Popen(news_cmd)]
        try:
            while True:
                time.sleep(5)
        except KeyboardInterrupt:
            for p in procs:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 ปิดเมนูควบคุมเรียบร้อย")
