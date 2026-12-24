import sys
import time
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from helper.feedback_tracker import check_and_feedback, send_feedback_telegram

TH_TZ = timezone(timedelta(hours=7))


def main():
    parser = argparse.ArgumentParser(description="Bot 2: Independent Trade Outcome & Win-Rate Feedback Bot")
    parser.add_argument("--token", default="", help="Telegram Bot Token ของบอทตัวที่ 2")
    parser.add_argument("--chat-id", default="", help="Telegram Chat ID สำหรับรับผล Feedback")
    parser.add_argument("--sleep", type=int, default=60, help="ตรวจเช็กผลทุกกี่วินาที")
    parser.add_argument("--mode", choices=["loop", "once"], default="loop")
    parser.add_argument("--summary-now", action="store_true", help="ส่งสรุป Win Rate ปัจจุบันเข้า Telegram ทันที")
    args = parser.parse_args()

    print("=" * 72)
    print(f"🤖 เริ่มระบบ [BOT 2: FEEDBACK & WIN-RATE TRACKER] | รอบตรวจทุก {args.sleep} วินาที")
    print("=" * 72)

    while True:
        try:
            now_th = datetime.now(TH_TZ).strftime("%Y-%m-%d %H:%M:%S")
            stats = check_and_feedback(
                notify_telegram=True,
                override_token=args.token,
                override_chat_id=args.chat_id,
            )
            total_done = stats["wins"] + stats["losses"]
            wr = (stats["wins"] / total_done * 100.0) if total_done > 0 else 0.0

            print(
                f"🔍 [{now_th} TH] ตรวจแล้ว {stats['checked']} ไม้ | "
                f"ปิดใหม่รอบนี้: {stats['new_closed']} | ชนะ: {stats['wins']} | แพ้: {stats['losses']} | "
                f"รอผล (PENDING): {stats['pending']} | Win Rate: {wr:.1f}%"
            )
            try:
                from engine.news_cause_effect import evaluate_pending_news_outcomes
                nce_res = evaluate_pending_news_outcomes()
                if nce_res.get("updated", 0) > 0:
                    print(f"🧠 [NEWS CAUSE-EFFECT] วัดผลหลังข่าว (+1h/+4h/+24h) เพิ่ม {nce_res['updated']} รายการ (สะสม {nce_res['total']} ข่าว)")
            except Exception as _nce_e:
                print(f"⚠️ [NEWS CAUSE-EFFECT] ข้ามรอบวัดผล: {_nce_e}")

            if args.summary_now:
                summary_msg = (
                    f"📊 สรุปสถิติ Win Rate ปัจจุบัน ({now_th} TH)\n"
                    f"• ไม้ที่จบแล้ว: {total_done + stats.get('be', 0)} ไม้ (ชนะ {stats['wins']} / แพ้ {stats['losses']} / บังทุน BE {stats.get('be', 0)})\n"
                    f"• พอร์ตจำลองล่าสุด: ${stats.get('balance', 100.0):.2f}\n"
                    f"• อัตราชนะ (Win Rate): {wr:.1f}%\n"
                    f"• กำลังวิ่งรอผล (PENDING): {stats['pending']} ไม้"
                )
                send_feedback_telegram(summary_msg, None, args.token, args.chat_id)
                args.summary_now = False

        except Exception as e:
            print(f"⚠️ Error ใน Feedback Bot: {e}")

        if args.mode == "once":
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 หยุดระบบ FEEDBACK BOT เรียบร้อย")
