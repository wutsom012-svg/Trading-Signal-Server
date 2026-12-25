/**
 * Trading-Signal-Server | GitHub -> Google Drive Live Sync (V15.9)
 * วิธีตั้งค่าครั้งแรก (ทำครั้งเดียว):
 *   1. ไปที่ Project Settings (รูปเฟืองซ้ายล่าง) -> Script Properties -> เพิ่ม:
 *        - GH_TOKEN       = โทเคน GitHub ของคุณ (สิทธิ์ repo read)
 *        - SYNC_SECRET    = รหัสสุ่มอะไรก็ได้ (ไม่บังคับ ใช้เฉพาะเมื่อเปิด Webhook)
 *   2. เลือกฟังก์ชัน syncGitHubToDrive ด้านบนแล้วกด "เรียกใช้ (Run)" 1 ครั้งเพื่อกดอนุญาตสิทธิ์
 *   3. เลือกฟังก์ชัน setupTrigger6Hours แล้วกด "เรียกใช้ (Run)" 1 ครั้ง (ตั้งซิงก์อัตโนมัติทุก 6 ชม.)
 */
const REPO_OWNER = "wutsom012-svg";
const REPO_NAME = "Trading-Signal-Server";
const BRANCH = "main";
const ROOT_DRIVE_FOLDER = "Trading-Signal-Server";
const SYNC_SUBFOLDER = "_LIVE_SYNC";

const SYNC_FILES = [
  "charts/chart_index.csv",
  "lessons/ai_review_report.txt",
  "cache/trailing_state.json",
  "cache/boom_state.json",
  "cache/crypto_boom_state.json",
  "cache/hybrid_state.json",
  "cache/momentum_session_state.json",
  "cache/risk_guard_state.json",
  "cache/pending_live_signals.json",
  "cache/trade_lessons.json",
  "cache/news_intel.json",
  "cache/heartbeat_state.json",
];

function _getOrCreateFolder(parent, name) {
  const it = parent.getFoldersByName(name);
  return it.hasNext() ? it.next() : parent.createFolder(name);
}

function _upsertTextFile(folder, filename, content) {
  const it = folder.getFilesByName(filename);
  if (it.hasNext()) {
    const f = it.next();
    f.setContent(content);
    return f;
  }
  return folder.createFile(filename, content, MimeType.PLAIN_TEXT);
}

function _fetchGitHubFile(path, token) {
  const url = `https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/contents/${path}?ref=${BRANCH}`;
  const headers = {
    "Accept": "application/vnd.github.raw+json",
    "User-Agent": "GAS-Trading-Sync",
  };
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const res = UrlFetchApp.fetch(url, {
    method: "get",
    headers: headers,
    muteHttpExceptions: true,
  });
  const code = res.getResponseCode();
  if (code === 200) {
    return { ok: true, content: res.getContentText("UTF-8") };
  }
  return { ok: false, code: code, error: res.getContentText("UTF-8").slice(0, 120) };
}

function syncGitHubToDrive() {
  const props = PropertiesService.getScriptProperties();
  const token = (props.getProperty("GH_TOKEN") || "").trim();

  const rootFolder = _getOrCreateFolder(DriveApp.getRootFolder(), ROOT_DRIVE_FOLDER);
  const syncFolder = _getOrCreateFolder(rootFolder, SYNC_SUBFOLDER);
  const nowTh = Utilities.formatDate(new Date(), "Asia/Bangkok", "yyyy-MM-dd HH:mm:ss 'TH'");

  const fetched = {};
  const warnings = [];

  for (const relPath of SYNC_FILES) {
    const flatName = relPath.replace(/\//g, "__");
    const r = _fetchGitHubFile(relPath, token);
    if (r.ok) {
      _upsertTextFile(syncFolder, flatName, r.content);
      fetched[relPath] = r.content;
    } else if (r.code !== 404) {
      warnings.push(`[WARN] ${relPath}: HTTP ${r.code} (${r.error})`);
    }
  }

  // รวมไฟล์สถานะเดียวจบ LIVE_BOT_STATUS.txt ให้ AI และคนอ่านได้ใน 1 วินาที
  const lines = [
    "================================================================",
    `TRADING BOT LIVE STATUS SNAPSHOT (Synced: ${nowTh})`,
    `Source: github.com/${REPO_OWNER}/${REPO_NAME} (${BRANCH})`,
    "================================================================",
    "",
  ];

  if (warnings.length) {
    lines.push("--- SYNC WARNINGS ---", ...warnings, "");
  }

  const csvTxt = (fetched["charts/chart_index.csv"] || "").trim();
  if (csvTxt) {
    const rows = csvTxt.split(/\r?\n/);
    const header = rows[0] || "";
    const dataRows = rows.slice(1).filter(Boolean);
    const pendingRows = dataRows.filter(r => r.toUpperCase().includes(",PENDING,"));
    lines.push(
      `--- CHART INDEX SUMMARY (Total Rows: ${dataRows.length} | PENDING: ${pendingRows.length}) ---`,
      header,
      "• Open PENDING Trades:",
      ...(pendingRows.length ? pendingRows : ["  (ไม่มีไม้ค้าง PENDING)"]),
      "",
      "• Last 12 Trades:",
      ...dataRows.slice(-12),
      ""
    );
  } else {
    lines.push("--- CHART INDEX SUMMARY ---", "(ยังไม่มีข้อมูลใน chart_index.csv)", "");
  }

  const reportTxt = (fetched["lessons/ai_review_report.txt"] || "").trim();
  lines.push(
    "--- AI REVIEW REPORT (lessons/ai_review_report.txt) ---",
    reportTxt ? reportTxt.slice(0, 6000) : "(ยังไม่มีรายงานปิดไม้)",
    ""
  );

  for (const k of [
    "cache/trailing_state.json",
    "cache/heartbeat_state.json",
    "cache/momentum_session_state.json",
    "cache/risk_guard_state.json",
    "cache/boom_state.json",
    "cache/crypto_boom_state.json",
    "cache/news_intel.json",
  ]) {
    const val = (fetched[k] || "").trim();
    lines.push(`--- ${k} ---`, val ? val.slice(0, 2500) : "(empty / not created yet)", "");
  }

  _upsertTextFile(syncFolder, "LIVE_BOT_STATUS.txt", lines.join("\n"));
  Logger.log(`✅ Synced ${Object.keys(fetched).length} files -> ${ROOT_DRIVE_FOLDER}/${SYNC_SUBFOLDER}/LIVE_BOT_STATUS.txt (${nowTh})`);
  return { ok: true, synced: Object.keys(fetched).length, time_th: nowTh, warnings: warnings.length };
}

function setupTrigger6Hours() {
  for (const trig of ScriptApp.getProjectTriggers()) {
    if (trig.getHandlerFunction() === "syncGitHubToDrive") {
      ScriptApp.deleteTrigger(trig);
    }
  }
  ScriptApp.newTrigger("syncGitHubToDrive").timeBased().everyHours(6).create();
  Logger.log("⏰ ตั้งเวลาซิงก์อัตโนมัติทุก 6 ชม. เรียบร้อย!");
}

function doPost(e) {
  try {
    const props = PropertiesService.getScriptProperties();
    const expected = (props.getProperty("SYNC_SECRET") || "").trim();
    const body = e && e.postData && e.postData.contents ? JSON.parse(e.postData.contents) : {};
    if (expected && String(body.secret || "").trim() !== expected) {
      return ContentService.createTextOutput(JSON.stringify({ ok: false, error: "unauthorized" }))
        .setMimeType(ContentService.MimeType.JSON);
    }
    const res = syncGitHubToDrive();
    return ContentService.createTextOutput(JSON.stringify(res))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}
