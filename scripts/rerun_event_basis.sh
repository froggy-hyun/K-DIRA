#!/bin/bash
# 3차 로드맵 6단계: 보정 라벨(사건일 기준)로 주 결과를 차례로 다시 낸다.
# 한 번에 하나씩 돌리고, 한 단계가 실패하면 멈춘다. 이미 끝난 단계는 건너뛴다.
#
#   caffeinate -i bash scripts/rerun_event_basis.sh
#
# 접수일 기준 결과는 reports/filing-date/, models/filing-date/에 있어야 한다.
set -euo pipefail
cd "$(dirname "$0")/.."

LOGS=reports/roadmap3/step6/logs
KEPT=reports/filing-date/dira-main/validation.json
BERT=models/roadmap2-bert
mkdir -p "$LOGS"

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

# 학습 기간은 1차에서 고른 것을 그대로 쓴다. 기간별 Validation 값만 먼저 적는다.
step 01-validation-windows scripts.dira_main validation --keep-selection "$KEPT" --skip-bert
step 02-walk-forward scripts.walk_forward
step 03-type-drift scripts.type_drift
step 04-confound scripts.confound_sensitivity
step 05-error-analysis scripts.error_analysis
step 06-label-robustness scripts.label_robustness
step 07-factor-labels scripts.factor_labels
step 08-earnings scripts.earnings_features --span all
step 09-sentiment-llm scripts.sentiment_llm_eval
# R-bert: 2에폭 일정의 1에폭째(1차에서 고른 에폭)까지만 학습한다.
step 10-validation-bert scripts.dira_main validation --keep-selection "$KEPT"
step 11-test scripts.dira_main test
step 12-scar-ranking scripts.scar_ranking
for seed in 1 2 3; do
  step "13-bert-seed$seed" scripts.bert_settings train --input head --lr 1e-5 --seed "$seed"
done
step 14-bert-report scripts.bert_settings report \
  --chosen head-lr1e-05-seed1,head-lr1e-05-seed2,head-lr1e-05-seed3
step 15-figures scripts.figures
echo "[$(date '+%m-%d %H:%M:%S')] all done ($BERT)"
