# 🤖 Trading Signal Server (5m Sniper + Paper Portfolio $100)

ระบบบอทสแกนสัญญาณเทรดอัตโนมัติ (BTCUSDT) รันผ่าน GitHub Actions + cron-job.org พร้อมบอทตรวจผล Win-Rate, จำลองพอร์ตทบต้น $100 (หักค่า Fee จริง) และสร้างไฟล์สรุป `.txt` สำหรับให้ AI ช่วยจูน Prompt

## 🎛️ ไฟล์หลักที่ใช้งานบ่อย
- **ตั้งค่าบอทหลัก (TF, Gain, Cooldown, โมเดล AI):** `.github/workflows/trading_signal_bot.yml`
- **กฎและกลยุทธ์ของ AI (EMA Trend Lock + Playbook A/B/C):** `skills/sniper_momentum/instructions.txt`
- **บอทตรวจผล Win-Rate & คำนวณพอร์ตจำลอง $100:** `helper/feedback_tracker.py`
- **สวิตช์สั่งส่งไฟล์สรุป `.txt` เข้า Telegram:** `.github/workflows/feedback_winrate_bot.yml`

## 📂 ไฟล์เก็บข้อมูลและสถิติ
- `charts/chart_index.csv` — ตารางบันทึกทุกไม้เทรด (Entry, TP, SL, WIN/LOSS, Fee, ยอดพอร์ต)
- `lessons/wins.json` — เก็บจุดแข็งของไม้ที่ชนะ (ไว้เป็นเรฟทำซ้ำ)
- `lessons/losses.json` — เก็บจุดพลาดของไม้ที่โดน SL
- `lessons/ai_review_report.txt` — รายงานสรุปรวมพร้อมโยนให้ AI วิเคราะห์ปรับปรุง Prompt

## 🔄 วิธีสั่งงานด้วยมือ (GitHub Actions)
1. **ขอไฟล์รายงาน `.txt` ส่งเข้าห้อง Winrate:**
   เข้า `Actions` → `Feedback Winrate Bot` → `Run workflow` → ติ๊กช่อง **`send_report`** → กดรัน
2. **รีเซ็ตพอร์ตจำลองเริ่มนับ $100 ใหม่:**
   กด **Delete file** (ลบตัวไฟล์ทิ้ง ห้ามลบแค่ข้อความข้างใน) ที่ไฟล์:
   - `charts/chart_index.csv`
   - `cache/trade_lessons.json`
   - โฟลเดอร์ `lessons/` (ถ้ามี)
