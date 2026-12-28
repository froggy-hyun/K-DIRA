#!/bin/bash
# 6차 로드맵: 표본 기간을 2010년까지 넓힌 확장 평가(docs/ROADMAP6.md).
# 한 번에 하나씩 돌리고, 한 단계가 실패하면 멈춘다. 이미 끝난 단계는 건너뛴다.
#
#   caffeinate -i bash scripts/run_extended.sh          # 끝까지
#   caffeinate -i bash scripts/run_extended.sh check    # 1단계(수집, 데이터셋, 확인 규칙)까지만
#
# 기존 데이터셋(data/k_dira/v2)과 1 ~ 5차 결과는 건드리지 않는다.
# 수집은 받은 것을 건너뛰므로 한도나 차단으로 멈추면 같은 명령으로 이어받는다.
# 접수 시각은 DART 누리집 화면을 읽으므로 수집기를 하나만 돌린다.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=reports/roadmap6
LOGS=$OUT/logs
KRX_NEW=data/raw/krx/daily_ext2010
KRX_OLD=data/raw/krx/daily
KRX_ALL=data/raw/krx/daily_all
LISTS=data/raw/opendart/ext2010
HISTORY=data/reference/korea_stock_history_ext2010.csv
PRICES=data/market/krx_daily_price_ext2010.parquet
FULLTEXT=data/fulltext/ext2010
DATASET=data/k_dira/ext2010
YEARS=2011-2017
LAST=${1:-all}
mkdir -p "$LOGS" "$OUT/step1"

stamp() { date '+%m-%d %H:%M:%S'; }

step() {
  local name=$1
  shift
  if [ -f "$LOGS/$name.done" ]; then
    echo "[$(stamp)] skip $name"
    return
  fi
  echo "[$(stamp)] start $name"
  /usr/bin/time -l "$@" >"$LOGS/$name.log" 2>&1
  touch "$LOGS/$name.done"
  echo "[$(stamp)] done $name"
}

# --- 1단계: 수집 ---

step 01-krx uv run python -m scripts.collect_krx_daily \
  --begin-date 2010-01-04 --end-date 2014-06-30 \
  --output-root "$KRX_NEW" --report-path "$KRX_NEW/collection-report.json"

for year in 2010 2011 2012 2013 2014; do
  step "02-list-${year}h1" uv run python -m scripts.collect_disclosures --all-pages --resume \
    --begin-date "$year-01-01" --end-date "$year-06-30" \
    --output-path "$LISTS/${year}h1/collected_alerts.jsonl" \
    --report-path "$LISTS/reports/${year}h1.json"
  step "02-list-${year}h2" uv run python -m scripts.collect_disclosures --all-pages --resume \
    --begin-date "$year-07-01" --end-date "$year-12-31" \
    --output-path "$LISTS/${year}h2/collected_alerts.jsonl" \
    --report-path "$LISTS/reports/${year}h2.json"
done

step 03-times uv run python -m scripts.collect_disclosure_times --start 2010-01-01 --end 2014-12-31

# --- 1단계: 시세 패널과 확장 데이터셋 ---

# 새로 받은 시세(2010-01 ~ 2014-06)와 기존 시세를 한 폴더로 잇는다. 원본은 옮기지 않는다.
if [ ! -f "$LOGS/04-link.done" ]; then
  for market in KOSPI KOSDAQ KONEX; do
    mkdir -p "$KRX_ALL/$market/2014"
    for year in 2010 2011 2012 2013; do
      ln -sfn "$PWD/$KRX_NEW/$market/$year" "$KRX_ALL/$market/$year"
    done
    for file in "$PWD/$KRX_NEW/$market/2014"/*.json "$PWD/$KRX_OLD/$market/2014"/*.json; do
      ln -sfn "$file" "$KRX_ALL/$market/2014/$(basename "$file")"
    done
    for directory in "$PWD/$KRX_OLD/$market"/20*; do
      year=$(basename "$directory")
      if [ "$year" -ge 2015 ]; then
        ln -sfn "$directory" "$KRX_ALL/$market/$year"
      fi
    done
  done
  touch "$LOGS/04-link.done"
  echo "[$(stamp)] done 04-link"
fi

step 05-history uv run python -m scripts.build_stock_history \
  --krx-root "$KRX_ALL" --output "$HISTORY" --report "$OUT/step1/stock-history.json"
step 06-prices uv run python -m scripts.build_krx_prices \
  --krx-root "$KRX_ALL" --output "$PRICES" \
  --compare-with data/market/krx_daily_price.parquet --report "$OUT/step1/prices.json"

RAW=()
for year in 2010 2011 2012 2013 2014; do
  RAW+=(--raw-path "$LISTS/${year}h1/collected_alerts.jsonl")
  RAW+=(--raw-path "$LISTS/${year}h2/collected_alerts.jsonl")
done
# 2015년 상반기는 2014년 말 공시의 겹침 판정과 확인 규칙에만 쓴다.
RAW+=(--raw-path data/raw/opendart/v2/2015h1/collected_alerts.jsonl)

BUILD=(uv run python -m scripts.build_dataset "${RAW[@]}"
  --full-content-path "$FULLTEXT/disclosure_full_content.jsonl"
  --stock-history-path "$HISTORY" --prices "$PRICES"
  --output-dir "$DATASET" --dataset-version k-dira-ext2010)

# 원문을 받기 전의 첫 빌드는 빈 원문 파일로 돌린다.
mkdir -p "$FULLTEXT"
[ -e "$FULLTEXT/disclosure_full_content.jsonl" ] || : >"$FULLTEXT/disclosure_full_content.jsonl"
step 07-dataset-titles "${BUILD[@]}"
step 08-documents uv run python -m scripts.collect_documents --dataset-dir "$DATASET" \
  --targets "$FULLTEXT/targets.jsonl" --sleep-seconds 0.2
step 09-extract uv run python -m scripts.extract_documents --targets "$FULLTEXT/targets.jsonl" \
  --output "$FULLTEXT/disclosure_full_content.jsonl" --report "$OUT/step1/fulltext.json"
step 10-dataset "${BUILD[@]}"
# 확인 규칙이 어긋나면 여기서 멈춘다.
step 11-check uv run python -m scripts.extended_period check
if [ "$LAST" = check ]; then
  echo "[$(stamp)] stopped after check"
  exit 0
fi

# --- 2단계: 확장 순차 평가 ---

step 12-walk-forward env KDIRA_WF_YEARS=$YEARS uv run --extra transformer python -m scripts.walk_forward \
  --earlier-dataset-dir "$DATASET" --output-dir "$OUT/step2"
step 13-summary uv run python -m scripts.extended_period summary

# --- 3단계: 거래 가능 수익과 급락기 ---

step 14-tradable env KDIRA_WF_YEARS=$YEARS uv run python -m scripts.tradable_returns \
  --dataset-dir "$DATASET" --step2-dir "$OUT/step2" --output-dir "$OUT/step3/tradable"
step 15-stress env KDIRA_WF_YEARS=$YEARS uv run python -m scripts.stress_periods \
  --dataset-dir "$DATASET" --step2-dir "$OUT/step2" --output-dir "$OUT/step3/stress"

echo "[$(stamp)] all done"
