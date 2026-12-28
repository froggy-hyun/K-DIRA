# K-DIRA

K-DIRA (Korean Disclosure–Investor Reaction Alignment)는 국내 상장사 공시를 텍스트 감성이 아니라 공시 이후 실제 시장 반응으로 호재·악재 라벨링하는 연구 코드입니다.

- 입력: OpenDART 공시 목록·공시 원문, 일별 주가
- 라벨: 공시 이후 [t, t+1] 시장조정 누적초과수익률을 표준화한 값(SCAR). t는 사건일(장 마감 뒤 공시는 다음 거래일)
- 질문: 시장 반응 라벨로 학습한 모델이 기존 텍스트 감성 분류보다 새 공시의 호재·악재를 더 잘 가려내는가

이 저장소에는 코드만 있습니다. 데이터는 GitHub 릴리스 [k-dira-v3](https://github.com/froggy-hyun/K-DIRA/releases/tag/k-dira-v3)로 배포하며(이전 판 [k-dira-v2](https://github.com/froggy-hyun/K-DIRA/releases/tag/k-dira-v2))(CC BY 4.0, 설명서: [docs/DATASET_CARD.md](docs/DATASET_CARD.md)), 아래 스크립트로 처음부터 다시 만들 수도 있습니다.

연구 진행 순서와 단계별 목표는 [docs/ROADMAP.md](docs/ROADMAP.md)(1차, 완료), [docs/ROADMAP2.md](docs/ROADMAP2.md)(2차, 완료), [docs/ROADMAP3.md](docs/ROADMAP3.md)(3차, 진행 중), [docs/ROADMAP4.md](docs/ROADMAP4.md)(4차, 완료), [docs/ROADMAP5.md](docs/ROADMAP5.md)(5차, 완료), [docs/ROADMAP6.md](docs/ROADMAP6.md)(6차, 완료)에 있습니다. 결과를 논문 구성에 맞춰 모은 문서는 [docs/RESULTS.md](docs/RESULTS.md)입니다.

## 데이터 원천

| 데이터 | 원천 | 저장소 포함 |
|---|---|---|
| 공시 목록 | OpenDART 공시검색 API (`list.json`), 회사 고유번호·종목코드 포함 | 아니요 (수집 스크립트로 생성) |
| 공시 원문 | OpenDART 공시서류 원본 API (`document.xml`), 실험 대상 중요 공시만 | 아니요 (수집 스크립트로 생성) |
| 종목 이력 | KRX 일별 매매정보에서 만든 상장·상장폐지 이력 + OpenDART 고유번호 | 아니요 |
| 일별 시세 | KRX Open API 일별 매매정보(유가증권·코스닥·코넥스, 상장폐지 종목 포함) | 아니요 (공개본에 포함) |

인증키는 환경 변수 또는 git이 무시하는 `secrets.local.env`에 둡니다. OpenDART 키를 여러 개 두면 한도에 걸릴 때 다음 키로 넘어갑니다.

```
OPEN_DART_API_KEY=...
OPEN_DART_API_KEY_2=...
OPEN_DART_API_KEY_3=...
KRX_SERVICE_KEY=...
```

KRX 자료의 출처는 "한국거래소 통계정보"로 밝힙니다.

## 설치

```bash
uv sync
```

트랜스포머 기준선(KR-FinBERT-SC)은 선택 사항입니다.

```bash
uv sync --extra transformer
```

## 파이프라인

```bash
# 1) KRX 일별 매매정보 (시세 계산에 60거래일 이전 자료가 필요해 공시 시작보다 반년 앞부터)
uv run python -m scripts.collect_krx_daily --begin-date 2014-07-01

# 2) 종목 이력(상장폐지 포함)과 수정주가 시세 패널
uv run python -m scripts.build_stock_history
uv run python -m scripts.build_krx_prices

# 3) 공시 목록 (반기별, 페이지 상한 없이). 2015h1 ~ 현재까지 반복합니다.
uv run python -m scripts.collect_disclosures --all-pages --resume \
  --begin-date 2015-01-01 --end-date 2015-06-30 \
  --output-path data/raw/opendart/v2/2015h1/collected_alerts.jsonl \
  --report-path data/raw/opendart/v2/reports/2015h1.json

# 4) 데이터셋 생성과 무결성 검증 (기본값이 위 경로들을 씁니다)
uv run python -m scripts.build_dataset
uv run python -m scripts.verify_dataset

# 5) 실험 대상 중요 공시의 원문을 받고 본문을 뽑은 뒤, 원문을 넣어 데이터셋을 다시 만듭니다.
uv run python -m scripts.collect_documents --sleep-seconds 0.2
uv run python -m scripts.extract_documents
uv run python -m scripts.build_dataset
uv run python -m scripts.verify_dataset

# 6) 타당성 실험
uv run python -m scripts.dira_feasibility --output-dir reports/dira-feasibility-v2/full

# 7) 본 실험: Validation으로 학습 기간·에폭을 고른 뒤 Test를 한 번 평가합니다.
uv run --extra transformer python -m scripts.dira_main validation
uv run --extra transformer python -m scripts.dira_main test

# 8) 공개본 만들기 (data/release/k-dira-v2)
uv run python -m scripts.export_release

# 9) 2차 연구(docs/ROADMAP2.md): 라벨 견고성, 연도별 순차 평가, 실적 숫자, 순위 평가, 미세조정 설정
uv run --extra transformer python -m scripts.label_robustness
uv run --extra transformer python -m scripts.walk_forward
uv run python -m scripts.earnings_features --span all
uv run python -m scripts.scar_ranking
uv run --extra transformer python -m scripts.bert_settings train --input head --lr 1e-5 --seed 1
uv run python -m scripts.bert_settings report --chosen head-lr1e-05-seed1,head-lr1e-05-seed2,head-lr1e-05-seed3

# 10) v3 공개본과 논문 그림 (data/release/k-dira-v3, docs/figures)
uv run python -m scripts.export_release_v3
uv run python -m scripts.figures

# 11) 3차 연구(docs/ROADMAP3.md): 접수 시각을 모으고 사건일 기준 라벨로 7) ~ 10)의 분석을 차례로 다시 돌립니다.
uv run python -m scripts.collect_disclosure_times --start 2015-01-01 --end 2026-12-08
caffeinate -i bash scripts/rerun_event_basis.sh

# 12) 4차 연구(docs/ROADMAP4.md): 공시 뒤 처음 거래할 수 있는 가격에 들어갔을 때의 수익. 11)의 순차 평가 예측을 다시 씁니다.
uv run python -m scripts.tradable_returns
# 악재 예측을 경보로 썼을 때의 손실과 큰 하락 비율(4차 2단계)
uv run python -m scripts.alert_use
uv run python -m scripts.figures

# 13) 5차 연구(docs/ROADMAP5.md): 2016-07 이전 장 마감 시각(15:00)을 바로잡은 라벨로 11) ~ 12)를 다시 돌립니다(BERT 학습 제외).
caffeinate -i bash scripts/rerun_close_fix.sh
# 공시 유형·시기·종목 특성을 통제한 회귀(5차 2단계)
uv run python -m scripts.fixed_effects
# 시장 급락기와 평시를 나눈 결과(5차 3단계)
uv run python -m scripts.stress_periods

# 14) 6차 연구(docs/ROADMAP6.md): 2010 ~ 2014년 자료를 따로 모아 2011 ~ 2017년을 같은 규칙으로 평가합니다.
# 기존 데이터셋과 1 ~ 5차 결과는 그대로 두고 data/k_dira/ext2010, reports/roadmap6에 씁니다.
caffeinate -i bash scripts/run_extended.sh
# 확장 구간의 악재 경보(6차 3단계의 사후 분석)
KDIRA_WF_YEARS=2011-2017 uv run python -m scripts.alert_use --dataset-dir data/k_dira/ext2010 \
  --step2-dir reports/roadmap6/step2 --output-dir reports/roadmap6/step3/alert
```

### 라벨 기준일

- 분석 스크립트는 기본으로 사건일 기준 라벨을 씁니다. 사건일은 장전·장중 공시는 접수일, 장 마감(15:30, 2016-07-29까지는 15:00) 뒤나 휴장일 공시는 다음 거래일입니다(`scripts/event_time.py`). 접수 시각 자료(`data/raw/dart_times/`)가 있어야 합니다.
- `KDIRA_LABEL_BASIS=filing`을 주면 접수일 기준으로 돌아갑니다. 공개본 v2·v3를 만드는 스크립트는 늘 접수일 기준입니다.
- 7) ~ 10)을 처음부터 돌릴 때는 `KDIRA_LABEL_BASIS=filing`으로 학습 기간·에폭을 고른 뒤, 결과를 `reports/filing-date/`와 `models/filing-date/`로 옮기고 11)을 돌립니다. 11)은 그 선택을 그대로 씁니다.
- 접수 시각 수집은 DART 누리집 화면을 읽습니다. 수집기는 하나만, 요청 간격 2초 이상으로 돌립니다. 여러 개를 함께 돌리면 접속이 막힙니다.

`--resume`은 앞선 수집 리포트에서 끝난 구간을 건너뜁니다. 한도에 걸려 멈추면 다음 날 같은 명령으로 이어받습니다. 원문 수집도 같은 명령을 다시 실행하면 받지 않은 공시만 받습니다. 원문은 공시 1건에 요청 1번이라 약 11만 건에 인증키 3개로 이틀이 걸립니다.

## 데이터셋 구조 (`data/k_dira/v2/`)

| 파일 | 내용 |
|---|---|
| `documents.parquet` | 공시 문서: 접수일, 유효 거래일, 제목, 원문, 사건 묶음 |
| `document_entities.parquet` | 공시–종목 연결 (PRIMARY/RELATED) |
| `market_impacts.parquet` | 시장조정 초과수익(1·3·5일), 비정상 거래량, 교란 여부 |
| `prices_daily.parquet` | 일별 시세 패널 |
| `splits.parquet` | 시간 기준 분할 (Train / Validation / Test / Embargo) |
| `manifest.json` | 모든 파일과 원천의 크기·SHA-256 |

### 처리 규칙

- 종목 연결:
  - 대표 종목(PRIMARY)은 공시 목록의 종목코드로 정합니다. 상장폐지된 회사의 공시도 종목코드가 남아 있어 연결됩니다.
  - 공시일에 그 종목이 거래 중이었을 때만 연결합니다. 상장 전·상장폐지 후 공시와 비상장 회사 공시는 대표 종목이 없습니다.
  - 제목·본문에 회사명이 나온 다른 종목은 관련 종목(RELATED)으로 남깁니다.

- 유효 거래일: OpenDART 목록은 접수일(`rcept_dt`)만 주고 접수 시각은 주지 않습니다. 거래일에 접수된 공시는 그날로, 휴장일에 접수된 공시는 다음 거래일로 배정합니다.
  - 접수 시각은 DART 누리집의 날짜별 최근공시 화면에서 따로 모읍니다(`scripts/collect_disclosure_times.py`). 데이터셋 파일의 유효 거래일은 접수일 기준 그대로이고, 실험은 접수 시각으로 정한 사건일을 씁니다(위 "라벨 기준일").
  - 접수일 기준 결과와 사건일 기준 결과의 비교는 [docs/RESULTS.md](docs/RESULTS.md) 4.7에 있습니다. 예측을 그대로 두고 정답만 바꿔 채점하는 스크립트는 `scripts/time_correction.py`입니다.
- 수정주가: KRX 대비(전일 기준가 대비 변동)로 일간 수익률을 계산해 액면분할·감자·권리락을 반영합니다.
- 초과수익: 종목 수익률에서 같은 시장(KOSPI/KOSDAQ/KONEX) 종목들의 동일가중 평균 수익률을 뺀 값입니다.
- 시간 분할:
  - Validation은 2026-01-01부터, Test는 2026-04-01부터입니다.
  - 각 경계 직전 7일은 Embargo로 뺍니다.

## 타당성 실험 라벨 (`scripts/dira_feasibility.py`)

- 대상 공시:
  - 주요 공시 유형: 주요사항보고서, 단일판매·공급계약, 영업(잠정)실적, 배당, 증자 등
  - 제외: 정정, 결과보고서, 신탁계약
- 라벨:
  - `CAR[t,t+1] = AR_t + AR_{t+1}`, `SCAR = CAR / (σ_pre·√2)`. σ_pre는 t-61..t-2 초과수익의 표준편차입니다.
  - SCAR ≤ −1이면 NEGATIVE, SCAR ≥ +1이면 POSITIVE, 그 외는 NEUTRAL입니다.
- 교란 제거: 같은 종목에 ±3일(달력일) 안에 다른 유형의 주요 공시가 있으면 뺍니다.
- 비교 대상:
  - 사전 분포, 공시 유형, 메타데이터, 텍스트 TF-IDF 기준선
  - 같은 표본 수에서 감성 라벨로 학습한 모델과 반응 라벨로 학습한 모델
  - KR-FinBERT-SC(사전학습 감성 모델)
  - 신뢰구간은 거래일 단위 클러스터 부트스트랩으로 구합니다.

## 개발

```bash
uv run pytest
uv run ruff check src scripts tests
uv run mypy src
```

## 커밋 규칙

접두사는 영어, 내용은 한국어로 짧게 씁니다.

```
feat: 공시 원문 수집기 추가
fix: OpenDART 한도 초과 응답 처리
docs: README 파이프라인 설명 보완
refactor: 시세 패널 로딩 정리
test: 시간 분할 경계 테스트 추가
chore: 의존성 갱신
```
