#!/usr/bin/env bash
set -euo pipefail

COMMIT_MSG="${1:-chore(bot): sync charts and state}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

# Force-add tracked & potentially gitignored state/report artifacts explicitly
[ -d "charts" ] && git add -f charts/ || true
[ -d "lessons" ] && git add -f lessons/ || true
for target in \
  charts/chart_index.csv \
  lessons/ai_review_report.txt \
  lessons/wins.json \
  lessons/losses.json \
  lessons/trade_telemetry.jsonl \
  cache/scalp_state.json \
  cache/hybrid_state.json \
  cache/boom_state.json \
  cache/crypto_boom_state.json \
  cache/htf_sniper_state.json \
  cache/htf_sniper_skipped.jsonl \
  cache/trailing_state.json \
  cache/news_intel.json \
  cache/momentum_session_state.json \
  cache/heartbeat_state.json \
  cache/risk_guard_state.json \
  cache/pending_live_signals.json \
  cache/trade_lessons.json \
  cache/cause_effect_db.jsonl \
  cache/news_cause_effect_db.jsonl \
  cache/last_oracle_meta.json \
  cache/last_signal_meta.json \
  .key_rotation_step
do
  [ -e "$target" ] && git add -f "$target" || true
done

git reset -q HEAD -- .env 2>/dev/null || true

if git diff --cached --quiet; then
  echo "ℹ️ ไม่มีการเปลี่ยนแปลงใหม่ ข้ามการ commit/push"
  exit 0
fi

echo "📦 ไฟล์ที่จะ Commit ขึ้น $BRANCH:"
git diff --cached --name-status

git commit -m "$COMMIT_MSG"

for attempt in 1 2 3 4 5; do
  if git pull --rebase --autostash origin "$BRANCH" && git push origin "HEAD:$BRANCH"; then
    echo "✅ Push กลับเข้า $BRANCH สำเร็จ (รอบที่ $attempt | commit $(git rev-parse --short HEAD))"
    if [ -n "${GAS_SYNC_WEBHOOK_URL:-}" ]; then
      curl -fsSL --max-time 10 -X POST \
        -H "Content-Type: application/json" \
        -d "{\"secret\":\"${SYNC_SECRET:-}\",\"source\":\"github_actions\"}" \
        "$GAS_SYNC_WEBHOOK_URL" >/dev/null 2>&1 \
        && echo "☁️ แจ้ง GAS Sync Webhook อัปเดต Drive ทันทีสำเร็จ" \
        || echo "⚠️ GAS Sync Webhook ไม่ตอบกลับ (รอซิงก์รอบ 6 ชม. ตามปกติ)"
    fi
    exit 0
  fi
  echo "⚠️ Push/Rebase ชนกัน — ล้าง rebase ค้างแล้วรอสุ่มก่อนลองใหม่ ($attempt/5)..."
  git rebase --abort 2>/dev/null || true
  sleep $(( (RANDOM % 5) + 3 ))
done

echo "❌ Push ไม่สำเร็จหลังลองครบ 5 รอบ"
exit 1
