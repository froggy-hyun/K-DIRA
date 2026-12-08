# K-DIRA v2 데이터셋

K-DIRA(Korean Disclosure–Investor Reaction Alignment)는 한국 상장사 공시에 주가 반응으로 호재·악재 라벨을 붙인 데이터셋입니다. 문장의 감성 대신 공시 직후 이틀의 시장조정 초과수익(SCAR)으로 NEGATIVE / NEUTRAL / POSITIVE를 정합니다.

- 공시: OpenDART 공시 목록 2,677,172건(접수일 2015-01-02 ~ 2026-12-04)
- 실험 표본: 중요 공시 112,610건과 SCAR 라벨, 공시 원문
- 시세: KRX 일별 매매정보 2014-07-01 ~ 2026-12-04, 상장폐지 종목 포함 3,593종목
- 코드와 재현 절차: https://github.com/froggy-hyun/K-DIRA
- 내려받기: https://github.com/froggy-hyun/K-DIRA/releases/tag/k-dira-v2
- 라이선스: CC BY 4.0

## 구성

| 경로 | 내용 | 행 수 |
|---|---|---|
| `benchmark/dira_events.parquet` | 실험 표본: 공시, 종목, 유효 거래일, 유형, 본문, 반응 값, 라벨, 분할 | 112,610 |
| `benchmark/results/` | 기준 모델의 Validation 선택, Test 결과, Test 예측 | |
| `dataset/documents.parquet` | 전체 공시: 제목, 서식명, 원문(실험 표본만), 접수일, 유효 거래일, 고유번호, 법인구분 | 2,677,172 |
| `dataset/document_entities.parquet` | 공시–종목 연결(PRIMARY 대표 종목, RELATED 언급 종목) | 1,656,743 |
| `dataset/market_impacts.parquet` | 대표 종목 공시의 초과수익(1·3·5일), 거래량 이상치, 교란 여부 | 1,389,122 |
| `dataset/prices_daily.parquet` | 일별 시세(시가·고가·저가·종가·수정종가·거래량·거래대금) | 7,615,461 |
| `dataset/splits.parquet` | 시간 분할 | 2,677,172 |
| `dataset/manifest.json` | 빌드 설정과 원천 파일의 크기·SHA-256 | |
| `reference/korea_stock_history.csv` | 종목 이력: 첫·마지막 거래일, 이름·시장 변경 | 3,593 |
| `labels/` | 비교용 감성 라벨(silver 2,700건, gold 600건씩 2개)과 그 공시 원문 | |
| `SHA256SUMS` | 모든 파일의 SHA-256 | |

## 실험 표본 (`benchmark/dira_events.parquet`)

| 열 | 뜻 |
|---|---|
| `rcept_no` | OpenDART 접수번호. `https://dart.fss.or.kr/dsaf001/main.do?rcpNo=<rcept_no>`로 원문을 볼 수 있습니다. |
| `document_id` | `dataset/documents.parquet`와 연결하는 키 |
| `stock_code`, `market` | 대표 종목과 공시일의 시장(KOSPI/KOSDAQ/KONEX) |
| `effective_trade_date` | 유효 거래일 t. 휴장일 접수는 다음 거래일입니다. |
| `report_type` | 정정 표시를 뗀 공시 서식명 |
| `title`, `heading`, `body` | 공시 제목, 제목 + 서식명, 원문 본문(원문이 없는 40건은 빈 값) |
| `split` | TRAIN / VALIDATION / TEST |
| `car`, `scar` | CAR[t,t+1]과 SCAR |
| `sigma_pre`, `ar_prev`, `momentum_20`, `log_liquidity_20` | 공시 전 변동성, 전일 초과수익, 20일 누적 초과수익, 20일 평균 거래대금(로그) |
| `strict_confounded` | 엄격 기준(같은 종목 다른 공시 전체)으로 교란 여부 |
| `label` | NEGATIVE / NEUTRAL / POSITIVE |

### 라벨

- 초과수익 AR: 종목 수익률에서 같은 시장 종목들의 동일가중 평균 수익률을 뺀 값. 수익률은 KRX 대비(전일 기준가 대비 변동)로 계산해 액면분할·감자·권리락을 반영합니다.
- `CAR = AR_t + AR_{t+1}`, `SCAR = CAR / (σ_pre·√2)`. σ_pre는 t-61 ~ t-2 초과수익의 표준편차(관측 40일 이상)입니다.
- SCAR ≤ −1이면 NEGATIVE, SCAR ≥ +1이면 POSITIVE, 그 외는 NEUTRAL입니다.

### 표본 선정

1. 대표 종목이 있는 공시: 공시 목록의 종목코드로 연결하고, 공시일에 그 종목이 거래 중이었던 경우만 씁니다.
2. 정정·결과보고서·신탁계약 공시를 빼고, 주요 유형(주요사항보고서, 공급계약, 실적, 배당, 증자, 소송 등)만 남깁니다.
3. 같은 종목·거래일·유형이 여러 건이면 가장 먼저 접수된 공시 한 건을 씁니다.
4. 같은 종목에 ±3 달력일 안에 다른 유형의 주요 공시가 있으면 뺍니다(교란 제거).
5. 시세로 SCAR를 계산할 수 있는 공시만 남깁니다.

### 분할

| 분할 | 유효 거래일 | 표본 | NEGATIVE / NEUTRAL / POSITIVE |
|---|---|---|---|
| TRAIN | 2015-01-02 ~ 2025-12-24 | 101,011 | 14,422 / 69,620 / 16,969 |
| VALIDATION | 2026-01-02 ~ 2026-03-24 | 3,780 | 692 / 2,372 / 716 |
| TEST | 2026-04-01 ~ 2026-12-03 | 7,819 | 1,148 / 5,249 / 1,422 |

- 각 경계 직전 7일은 Embargo로 빼서 표본에 없습니다. Test는 t+1 시세가 있어야 하므로 2026-12-03까지입니다.
- 기준 실험에서는 Validation 성능이 가장 높았던 2023-01 이후 Train(30,813건)으로 학습했습니다.

## 기준 결과 (Test, macro-F1)

| 모델 | 라벨 | macro-F1 | SCAR와 Spearman |
|---|---|---|---|
| 유형 + 메타 로지스틱 회귀 | 반응 | 0.432 | 0.145 |
| 제목 TF-IDF + 유형 + 메타 | 반응 | 0.438 | 0.140 |
| 원문 TF-IDF + 유형 + 메타 | 반응 | 0.438 | 0.186 |
| KR-FinBERT 미세조정(원문 512토큰) | 반응 | 0.416 | 0.141 |
| KR-FinBERT-SC 그대로 | 감성 | 0.340 | 0.071 |
| 감성 silver 2,700건 TF-IDF | 감성 | 0.330 | 0.108 |
| 반응 라벨 2,700건 TF-IDF | 반응 | 0.423 | 0.143 |

설계와 가설은 Test 실행 전에 저장소 `docs/ROADMAP.md` 6단계에 고정했습니다. 신뢰구간과 공시 유형별 결과는 `benchmark/results/test.json`에 있습니다.

## 감성 라벨 (`labels/`)

- 이전 프로젝트(K-FNSPID v4)에서 만든 공시 감성 라벨입니다. 문서 ID 체계가 달라 접수번호(`source_url`의 rcpNo)로 연결합니다.
- silver: 2,700건(라벨별 900건), 2020-06 ~ 2024-06 공시. 규칙 기반 라벨(STRICT_RULE_SILVER_V1)이고 검토를 거치지 않았습니다.
- gold_confirmatory, gold_auxiliary: 각 600건, 2026-04 ~ 07 공시. 사람이 아니라 AI가 판정했습니다. Qwen3-4B가 초안을 만들고 Codex AI 검토자 2명이 독립으로 판정했으며, 판정이 다르면 AI 판정자가 정했습니다.
- `sentiment_full_content.jsonl`: 위 공시들의 원문(3,900건 중 3,867건)

## 내려받기

릴리스 첨부 파일은 폴더 없이 올라가 있으므로, 받은 뒤 아래처럼 폴더에 나눠 둡니다(파일 이름의 `__`가 폴더 구분입니다).

```bash
gh release download k-dira-v2 --repo froggy-hyun/K-DIRA --dir k-dira-v2
cd k-dira-v2
for f in *__*; do mkdir -p "$(dirname "${f//__//}")"; mv "$f" "${f//__//}"; done
shasum -a 256 -c SHA256SUMS
```

## 라이선스

- 이 데이터셋은 CC BY 4.0(https://creativecommons.org/licenses/by/4.0/)으로 공개합니다. 출처를 밝히면 상업적 이용을 포함해 자유롭게 쓰고 고칠 수 있습니다.
- 출처 표시: "K-DIRA v2 (https://github.com/froggy-hyun/K-DIRA)". 시세에서 나온 값을 쓰면 "한국거래소 통계정보"도 함께 밝혀 주십시오.

## 출처와 이용

- 공시 목록·원문: 금융감독원 전자공시시스템 OpenDART(https://opendart.fss.or.kr)
- 시세: 한국거래소 KRX Open API 일별 매매정보(https://openapi.krx.co.kr). 출처는 "한국거래소 통계정보"로 밝힙니다.
- 이 데이터는 연구 목적으로 만들었습니다. 투자 판단에 쓰지 마십시오.

## 한계

- 접수 시각이 없어 장중·장후 공시를 구분하지 못합니다. 같은 날 접수 공시는 모두 그날을 t로 둡니다.
- 시세 자료가 2014-07부터라 그보다 먼저 상장폐지된 종목은 없습니다.
- 원문은 실험 표본과 감성 라벨 공시에만 있습니다. 나머지 공시는 제목·서식명만 있습니다.
- Test 기간은 8개월입니다. 학습 기간을 최근으로 좁힐수록 Validation 성능이 높았으므로, 공시 문구와 반응의 관계는 시기에 따라 바뀝니다.

## 인용

```
K-DIRA: Korean Disclosure–Investor Reaction Alignment, v2 (2026-12-08).
https://github.com/froggy-hyun/K-DIRA
```
