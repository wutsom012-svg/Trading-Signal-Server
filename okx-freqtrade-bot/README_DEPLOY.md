# 🤖 OKX Auto-Trading Bot (Freqtrade All-in-One) — คู่มือติดตั้งและใช้งานจริง

ระบบเทรดอัตโนมัติบน **OKX Spot** สร้างบน `freqtradeorg/freqtrade:stable` ครบจบในโฟลเดอร์เดียว:
- **Pair & Sizing**: เทรดเฉพาะ **`PAXG/USDT`** (`max_open_trades: 1`, `tradable_balance_ratio: 0.90` — ใช้ทุน 90% ต่อไม้ และกันเงินสดสำรอง 10%, ตัด `BTC/USDT` ออกตามผล Backtest)
- **Engine 1 (`PaxgWeeklySwingStrategy` — ค่าเริ่มต้นสำหรับใช้งานจริง)**: 4H Long-Only Spot | กรองเทรนด์ 1D + 4H (`EMA20 > EMA50`, `ADX >= 18`) | SL = `max(1.0%, 2xATR14)` | TP = `4.0R` | Trail `+1.5R` ล็อกกำไร `+0.15R` และตามหลังจุดสูงสุด `1.4R`
- **Engine 2 (`PaxgMaker5mStrategy` — Experimental / ปิดใช้งานชั่วคราวรอ Redesign)**: 5m Cashflow (ยังอยู่ในโค้ดเพื่อการวิจัย/Backtest เท่านั้น **ไม่แนะนำให้รันเงินจริง** จนกว่าจะปรับเงื่อนไข BE + Fee buffer ใหม่)
- **Built-in Protections** (ฝังใน Strategy ตามมาตรฐาน Freqtrade 2024.10+):
  - `CooldownPeriod`: พัก 2 แท่งหลังปิดไม้
  - `StoplossGuard`: พัก 12 ชม. หากโดน SL ครบ 3 ครั้งใน 24 ชม.
  - `MaxDrawdown`: พัก 24 ชม. หากพอร์ตลดลง (Equity Drawdown) >= 8%
- **Order Execution**: ซื้อและขายด้วย **Limit (`GTC`) แบบ Passive Bid (`price_side: "same"`, Top-of-Book)** เพื่อให้รองรับ **Freqtrade 2026.11 + OKX** อย่างสมบูรณ์ พร้อมวาง **Stoploss บน Exchange จริง (`stoploss_on_exchange: true`)**
- **FreqUI Web Dashboard** (พอร์ต `8080`) + **Telegram Control** + **SQLite-to-CSV & Google Drive (`_LIVE_SYNC`) Exporter**

---

## ขั้นตอนที่ 1: เตรียมไฟล์ `.env`

```bash
cd okx-freqtrade-bot
cp .env.example .env
chmod 600 .env
nano .env
```

ค่าที่ต้องกรอกใน `.env`:
1. **`FREQUI_USER` / `FREQUI_PASS`**: ตั้งรหัสผ่านให้แข็งแรงสำหรับเข้าเว็บ FreqUI
2. **`JWT_SECRET_KEY` / `WS_TOKEN`**: สร้างคีย์สุ่มด้วยคำสั่ง:
   ```bash
   openssl rand -hex 32
   ```
3. **`TELEGRAM_TOKEN` / `TELEGRAM_CHAT_ID`**:
   - สร้างบอทจาก `@BotFather` ด้วย `/newbot` เพื่อรับ `TELEGRAM_TOKEN`
   - ทัก `@userinfobot` เพื่อดู `TELEGRAM_CHAT_ID` ของคุณ (แล้วอย่าลืมกดปุ่ม **Start** ในห้องบอทตัวเอง)
4. **`ACTIVE_STRATEGY`**: ค่าเริ่มต้นคือ `PaxgWeeklySwingStrategy`
   - `PaxgWeeklySwingStrategy` (**ค่าเริ่มต้นสำหรับใช้งานจริง** — 4H สวิงรายสัปดาห์ เฉพาะ `PAXG/USDT`)
   - `PaxgMaker5mStrategy` (*Experimental / ปิดใช้งานชั่วคราวรอ Redesign — ไม่แนะนำให้เปิดใช้งานจริง*)
5. **`OKX_API_KEY` / `OKX_API_SECRET` / `OKX_API_PASSPHRASE`**: เว้นว่างไว้ก่อนได้ในช่วง Dry-Run
6. **`GAS_SYNC_WEBHOOK_URL`** (ไม่บังคับ): ใส่ URL ของ Google Apps Script Web App หากต้องการซิงก์ `trade_ledger.csv` และ `LIVE_BOT_STATUS.txt` เข้า Google Drive `_LIVE_SYNC` อัตโนมัติทุก 30 นาที

---

## ขั้นตอนที่ 2: วิธีรัน Backtest ย้อนหลัง 180 วัน

รันคำสั่งเดียวเพื่อโหลดแท่งเทียน OKX (`5m`, `15m`, `4h`, `1d`) ย้อนหลัง 180 วัน และทดสอบทั้ง 2 กลยุทธ์ด้วยค่าธรรมเนียม OKX จริง (**Maker `0.04%`** และ **Taker Stress-Test `0.10%`**) พร้อมเปิด `--enable-protections`:

```bash
chmod +x scripts/*.sh
./scripts/run_backtest.sh
```

ต้องการทดสอบเฉพาะเรท Maker หรือเปลี่ยนจำนวนวัน:
```bash
DAYS=180 FEE_MODE=maker ./scripts/run_backtest.sh
```
ผลลัพธ์จะถูกบันทึกไว้ใน `user_data/backtest_results/`

---

## ขั้นตอนที่ 3: เริ่มรัน Dry-Run (เงินจำลอง $100) หรือ Deploy ขึ้น VPS 24/7

### 3.1 รันทดลอง Dry-Run บนเครื่องหรือ VPS (1 คำสั่ง)
```bash
./scripts/start_dryrun.sh
```
ตรวจสอบ Log แบบเรียลไทม์:
```bash
docker compose logs -f freqtrade
```

### 3.2 ติดตั้งบน Ubuntu VPS ใหม่ตั้งแต่ศูนย์แบบ 24/7 (1 คำสั่ง)
```bash
./scripts/deploy_vps.sh
```
สคริปต์นี้จะติดตั้ง Docker + Compose, ตั้งสิทธิ์โฟลเดอร์ให้ Container (`UID 1000`), รันบอทแบบ `restart: unless-stopped`, และตั้ง **Cron Job ทุก 30 นาที** เพื่อรัน `scripts/export_trade_ledger.py` ส่งออกไฟล์:
- `exports/trade_ledger.csv`
- `exports/LIVE_BOT_STATUS.txt`

---

## ขั้นตอนที่ 4: เปิด FreqUI Web Dashboard บน iPad 📱

1. เปิด Safari หรือ Chrome บน iPad
2. พิมพ์ URL:
   - **แบบเข้าตรงผ่าน IP VPS** (เร็วสุด แต่ควรจำกัด IP ด้วย Firewall):
     `http://<IP_VPS_ของคุณ>:8080`
   - **แบบปลอดภัยสูงสุด (แนะนำ — ใช้ Tailscale VPN ฟรี)**:
     ติดตั้งแอป **Tailscale** บนทั้ง Ubuntu VPS และ iPad จากนั้นปิดพอร์ต `8080` บน Public Firewall (`ufw deny 8080`) แล้วเปิดบน iPad ผ่าน:
     `http://<TAILSCALE_IP_VPS>:8080`
   - **แบบ SSH Tunnel** (ผ่านแอป Termius บน iPad หรือคอมพิวเตอร์):
     ```bash
     ssh -L 8080:127.0.0.1:8080 ubuntu@<IP_VPS_ของคุณ>
     ```
     แล้วเปิด `http://localhost:8080`
3. กด **Login** แล้วกรอก:
   - **API Url**: `http://<IP>:8080` (หรือ `http://localhost:8080`)
   - **Username / Password**: ค่า `FREQUI_USER` และ `FREQUI_PASS` ที่ตั้งไว้ใน `.env`
4. แตะปุ่ม **Share → Add to Home Screen** บน iPad เพื่อใช้งานเหมือนแอปเทรดส่วนตัว!

---

## ขั้นตอนที่ 5: ควบคุมบอทผ่าน Telegram 📲

คำสั่งหลักที่ใช้งานบ่อยในห้อง Telegram บอทของคุณ:

| คำสั่ง | หน้าที่ |
| :--- | :--- |
| `/status` หรือ `/status table` | ดูออเดอร์ที่เปิดอยู่ ราคาทุน SL และกำไร/ขาดทุนเรียลไทม์ |
| `/profit` | สรุปกำไรรวม, Win Rate, Profit Factor, Max Drawdown |
| `/daily` | สรุปกำไร/ขาดทุนรายวันย้อนหลัง 7 วัน |
| `/weekly` | สรุปกำไร/ขาดทุนรายสัปดาห์ย้อนหลัง 8 สัปดาห์ |
| `/stats` | สรุปสถิติแยกตามเหตุผลการปิดไม้ (`tp_4_0R`, `tp_1_8R`, `stoploss_on_exchange`) |
| `/balance` | ดูยอดเงิน USDT และเหรียญคงเหลือในพอร์ต |
| `/locks` | ดูว่า Protection (Cooldown / StoplossGuard / MaxDrawdown) ล็อกคู่อยู่หรือไม่ |
| `/stopbuy` | **หยุดเปิดไม้ใหม่ทันที** แต่ยังดูแล TP/SL ของไม้ที่เปิดค้างอยู่จนปิดหมด |
| `/start` | กลับมาเปิดรับสัญญาณเข้าไม้ใหม่ |
| `/forceexit <trade_id>` หรือ `/fx all` | **ปิดไม้ฉุกเฉินทันที** (พิมพ์ `/forceexit` เฉยๆ จะมีปุ่มให้กดเลือก) |

---

## ขั้นตอนที่ 6: ซิงก์ Trade Ledger เข้า Google Drive `_LIVE_SYNC` (ไม่บังคับ)

รันทดสอบส่งออกไฟล์ด้วยตัวเองได้ทันที:
```bash
python3 scripts/export_trade_ledger.py
cat exports/LIVE_BOT_STATUS.txt
```

หากต้องการให้ Webhook ใน Google Apps Script (`doPost(e)`) รับไฟล์ `trade_ledger.csv` และ `LIVE_BOT_STATUS.txt` จาก VPS เข้าโฟลเดอร์ `_LIVE_SYNC` ใน Google Drive โดยตรง ให้เพิ่มเงื่อนไขนี้ใน `doPost(e)` ของ GAS:
```javascript
if (body.files && typeof body.files === "object") {
  const root = _getOrCreateFolder(DriveApp.getRootFolder(), "Trading-Signal-Server");
  const sync = _getOrCreateFolder(root, "_LIVE_SYNC");
  for (const [name, content] of Object.entries(body.files)) {
    _upsertTextFile(sync, name, String(content));
  }
  return ContentService.createTextOutput(JSON.stringify({ ok: true, files: Object.keys(body.files) }))
    .setMimeType(ContentService.MimeType.JSON);
}
```

---

## ขั้นตอนที่ 7: สลับขึ้นเงินจริง (`dry_run: false`) อย่างปลอดภัย 🛡️

> ⚠️ **กฎเหล็กความปลอดภัย OKX API Key**:
> 1. เข้า OKX → **Profile → API → Create V5 API Key** (เลือก Purpose: **API trading**)
> 2. **IP Address Whitelist**: ใส่ IP จริงของ Ubuntu VPS ของคุณเท่านั้น!
> 3. **Permissions**: ติ๊กเฉพาะ **`Read`** และ **`Trade`** เท่านั้น
> 4. ❌ **ห้ามติ๊ก `Withdraw` (ถอนเงิน) เด็ดขาด!**
> 5. เก็บ **API Key**, **Secret Key**, และ **Passphrase** ใส่ในไฟล์ `.env` เท่านั้น (ห้ามวางใน `config.json` และห้าม push `.env` ขึ้น GitHub)

### Checklist ก่อนเปิดเงินจริง:
1. รัน **Dry-Run** อย่างน้อย 3–7 วัน จนเห็นบอทเปิด/ปิดไม้, ส่ง Telegram, และส่งออก `trade_ledger.csv` ได้ปกติ
2. ย้ายเงิน **USDT** เข้า **Trading Account** บน OKX (แนะนำเริ่มก้อนเล็ก เช่น `$50–$100` ก่อน, ระบบจะกันเงินสำรอง 10% อัตโนมัติจาก `tradable_balance_ratio: 0.90`)
3. แก้ไข `.env`:
   - ใส่ `OKX_API_KEY`, `OKX_API_SECRET`, `OKX_API_PASSPHRASE`
   - เปลี่ยน `DB_FILENAME=tradesv3.sqlite` (แยกประวัติเงินจริงออกจากประวัติ Dry-Run)
   - อัปเดต `STARTING_BALANCE=<ยอด USDT จริงที่ใส่>`
4. แก้ไข `user_data/config.json`:
   - เปลี่ยน `"dry_run": true` → `"dry_run": false`
5. รีสตาร์ตบอทและเช็ก Log ทันที:
   ```bash
   docker compose up -d --force-recreate
   docker compose logs -f freqtrade
   ```
6. ส่งคำสั่ง `/balance` และ `/status` ใน Telegram เพื่อยืนยันว่าบอทเชื่อมกับยอด USDT บน OKX เรียบร้อยแล้ว!
