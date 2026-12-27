#!/bin/bash
# 5차 로드맵 1단계: 2016-08-01 전 장 마감 시각(15:00)을 반영한 라벨로 결과를 다시 낸다.
# 한 번에 하나씩 돌리고, 한 단계가 실패하면 멈춘다. 이미 끝난 단계는 건너뛴다.
#
#   caffeinate -i bash scripts/rerun_close_fix.sh
#
# R-bert는 다시 학습하지 않는다. 학습 표본(2023-01 이후 Train)에 바뀐 공시가 없다.
# 이전 결과는 reports/close-1530/에 복사해 둔다.
set -euo pipefail
cd "$(dirname "$0")/.."

LOGS=reports/roadmap5/step1/logs
OLD=reports/close-1530
KEPT=reports/filing-date/dira-main/validation.json
mkdir -p "$LOGS"

if [ ! -d "$OLD" ]; then
  mkdir -p "$OLD"
  for name in dira-main roadmap2 roadmap3 roadmap4; do
    cp -R "reports/$name" "$OLD/$name"
  done
  echo "[$(date '+%m-%d %H:%M:%S')] previous reports copied to $OLD"
fi

step() {
  local name=$1
  shift
  if [ -f "$LOGS/$name.done" ]; then
    echo "[$(date '+%m-%d %H:%M:%S')] skip $name"
    return
  fi
  echo "[$(date '+%m-%d %H:%M:%S')] start $name"
  /usr/bin/time -l uv run python -m "$@" >"$LOGS/$name.log" 2>&1
  touch "$LOGS/$name.done"
  echo "[$(date '+%m-%d %H:%M:%S')] done $name"
}

step 01-validation-windows scripts.dira_main validation --keep-selection "$KEPT" --skip-bert
# --skip-bert는 R-bert 기록을 빼고 쓰므로, 다시 학습하지 않은 R-bert 기록을 이전 파일에서 옮긴다.
if [ ! -f "$LOGS/01b-bert-fields.done" ]; then
  uv run python - "$OLD/dira-main/validation.json" reports/dira-main/validation.json <<'PY'
import json
import sys

old = json.load(open(sys.argv[1], encoding="utf-8"))
new = json.load(open(sys.argv[2], encoding="utf-8"))
for key in ("bert_epochs", "chosen_epoch", "chosen_checkpoint"):
    new[key] = old[key]
with open(sys.argv[2], "w", encoding="utf-8") as file:
    json.dump(new, file, ensure_ascii=False, indent=1)
    file.write("\n")
PY
  touch "$LOGS/01b-bert-fields.done"
fi
step 02-walk-forward scripts.walk_forward
step 03-type-drift scripts.type_drift
step 04-confound scripts.confound_sensitivity
step 05-error-analysis scripts.error_analysis
step 06-label-robustness scripts.label_robustness
step 07-factor-labels scripts.factor_labels
step 08-earnings scripts.earnings_features --span all
step 09-sentiment-llm scripts.sentiment_llm_eval
step 10-test scripts.dira_main test
step 11-scar-ranking scripts.scar_ranking
step 12-time-correction-1 scripts.time_correction
step 13-time-correction-2 scripts.time_correction --stage 2
step 14-tradable-returns scripts.tradable_returns
step 15-alert-use scripts.alert_use
step 16-figures scripts.figures
echo "[$(date '+%m-%d %H:%M:%S')] all done"
