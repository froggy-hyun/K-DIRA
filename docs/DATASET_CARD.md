# K-DIRA v3 데이터셋

K-DIRA(Korean Disclosure–Investor Reaction Alignment)는 한국 상장사 공시에 주가 반응으로 호재·악재 라벨을 붙인 데이터셋입니다. 문장의 감성 대신 공시 직후 이틀의 시장조정 초과수익(SCAR)으로 NEGATIVE / NEUTRAL / POSITIVE를 정합니다.

- 공시: OpenDART 공시 목록 2,677,172건(접수일 2015-01-02 ~ 2026-12-04)
- 실험 표본: 중요 공시 112,610건과 SCAR 라벨, 공시 원문
- 시세: KRX 일별 매매정보 2014-07-01 ~ 2026-12-04, 상장폐지 종목 포함 3,593종목
- 코드와 재현 절차: https://github.com/froggy-hyun/K-DIRA
- 내려받기: https://github.com/froggy-hyun/K-DIRA/releases/tag/k-dira-v3
- v3에서 바뀐 점: v2 파일은 그대로 두고, 라벨 정의별 반응 값, 실적 공시 숫자, 2차 연구(연도별 순차 평가 등) 결과를 더했습니다. 아래 "v3에서 더한 파일"을 보십시오.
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
| `benchmark/label_variants.parquet` | 반응 구간별 CAR·SCAR(t, t+1, t+2, t+5) | 112,610 |
| `benchmark/earnings_features.parquet` | 실적 공시 표의 매출액·영업이익·순이익과 증감률 | 28,380 |
| `benchmark/results/roadmap2/` | 2차 연구 결과: 연도별 순차 평가 예측과 단계별 보고서 | |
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

## v3에서 더한 파일

### 라벨 정의별 반응 값 (`benchmark/label_variants.parquet`)

다른 라벨 정의를 직접 만들어 볼 수 있도록 반응 구간마다 값을 넣었습니다. `rcept_no`, `stock_code`로 실험 표본과 연결합니다.

| 열 | 뜻 |
|---|---|
| `car_t0`, `scar_t0` | 공시일 하루(t)의 초과수익과 SCAR(√1로 나눔) |
| `car_t1`, `scar_t1` | t ~ t+1. 기본 라벨과 같은 값입니다. |
| `car_t2`, `scar_t2` | t ~ t+2(√3으로 나눔). 이후 시세가 없는 203건은 빈 값 |
| `car_t5`, `scar_t5` | t ~ t+5(√6으로 나눔). 이후 시세가 없는 346건은 빈 값 |

- σ_pre는 모든 구간에서 같습니다(t-61 ~ t-2).
- 연구에서 쓴 정의: 임계 0.5 / 1.0 / 1.5(t+1), 구간 t / t+2 / t+5(임계 1.0), 표준화 없이 |CAR| ≥ 2%(t+1). 모든 정의에서 반응 라벨 모델이 감성 모델보다 높았습니다(`step1_label_robustness.json`).

### 실적 공시 숫자 (`benchmark/earnings_features.parquet`)

실적 공시(영업(잠정)실적, 매출액또는손익구조30%이상변동 등, 결산실적공시예고 제외) 본문 표에서 뽑은 값입니다. 단위는 공시에 적힌 그대로(대개 원 또는 백만 원)라 회사 사이 크기 비교에는 쓰지 마십시오.

| 열 | 뜻 |
|---|---|
| `{revenue, operating_income, net_income}_current` | 당기(당해 실적) 값 |
| `..._prior_year` | 1년 전 같은 기간 값(잠정실적의 전년동기, 손익구조 변동의 직전사업연도) |
| `..._yoy` | (당기 − 1년 전) / \|1년 전\|, ±5로 자름. 1년 전이 0이거나 없으면 빈 값 |
| `..._turn` | turn_profit(흑자전환) / turn_loss(적자전환) / loss_continue / profit_continue / unknown |
| `operating_income_prior_quarter`, `operating_income_qoq` | 잠정실적의 직전 분기 영업이익과 증감률 |

- 28,380건 중 하나라도 숫자를 뽑은 공시는 26,977건, 영업이익 증감률이 있는 공시는 26,639건입니다.

### 2차 연구 결과 (`benchmark/results/roadmap2/`)

| 파일 | 내용 |
|---|---|
| `walk_forward_predictions.parquet` | 2018 ~ 2025년 각 연도를 그 전 해 12-24까지 자료로 학습해 예측한 확률. 열: `year`, `train_span`(1y / 3y / all), `model`, `rcept_no`, `stock_code`, `p_negative`, `p_neutral`, `p_positive` |
| `step1_label_robustness.json` | 라벨 정의 7개별 결과 |
| `step2_walk_forward.json`, `step2_type_drift.json` | 연도별 순차 평가, 공시 유형별 반응 방향의 연도별 변화 |
| `step3_earnings_features.json` | 실적 숫자 특징을 더한 모델 결과 |
| `step4_scar_ranking.json` | SCAR 순위(Spearman) 평가 |
| `step5_bert_settings.json` | 미세조정 KR-FinBERT 설정별 결과 |
| `step6_freeze.json` | 전향적 검증용 모델 고정 기록(파일 해시) |

주요 결과(연도별 순차 평가, 2018 ~ 2025, 77,270건, 학습 기간 3년):

| 비교 | macro-F1 차이 | 95% 구간 |
|---|---|---|
| 원문 TF-IDF(반응) − KR-FinBERT-SC(감성) | +0.081 | +0.075 ~ +0.086 |
| 원문 − 제목(둘 다 반응) | +0.036 | +0.032 ~ +0.040 |
| 반응 라벨 2,700건 − 감성 silver 2,700건 | +0.070 | +0.061 ~ +0.080 |

- 위 수치와 v3에 든 라벨·예측은 접수일을 t로 둔 것입니다. 논문의 주 결과는 장 마감 뒤 공시의 t를 다음 거래일로 옮긴 사건일 기준 라벨로 다시 낸 수치이고, 같은 비교가 +0.085(+0.080 ~ +0.090), +0.033(+0.029 ~ +0.037)입니다([RESULTS.md](RESULTS.md) 4.2, 4.7).

## 감성 라벨 (삭제됨, 2026-12-09)

- 이전에 넣었던 비교용 감성 라벨(silver, gold)은 공시 제목만 보고 만든 라벨이라 삭제했습니다.
- 본문까지 읽고 만든 감성 라벨로 바꿔 다음 버전(v4)에 넣을 예정입니다.
- 결과 표의 감성 silver 행은 삭제한 라벨로 계산한 값이며, v4에서 다시 계산합니다.
- 본문 기준 감성 라벨 7,200건은 2026-12-10에 만들었습니다(Claude Opus 5.5, 제목·서식명·본문 앞 4,000자). 같은 공시·같은 건수로 비교하면 순차 평가(2018 ~ 2025, 학습 기간 3년)에서 반응 라벨 모델이 감성 라벨 모델보다 macro-F1이 +0.043(+0.039 ~ +0.049) 높습니다(사건일 기준 라벨로는 +0.039, +0.034 ~ +0.044). 금융 전공 판정자 1명이 Test 100건을 같은 입력으로 판정한 결과와의 Cohen's kappa는 0.52(0.40 ~ 0.64, 97건)입니다. 라벨 파일은 v4에 넣습니다.

## 내려받기

릴리스 첨부 파일은 폴더 없이 올라가 있으므로, 받은 뒤 아래처럼 폴더에 나눠 둡니다(파일 이름의 `__`가 폴더 구분입니다).

```bash
gh release download k-dira-v3 --repo froggy-hyun/K-DIRA --dir k-dira-v3
cd k-dira-v3
for f in *__*; do mkdir -p "$(dirname "${f//__//}")"; mv "$f" "${f//__//}"; done
shasum -a 256 -c SHA256SUMS
```

## 라이선스

- 이 데이터셋은 CC BY 4.0(https://creativecommons.org/licenses/by/4.0/)으로 공개합니다. 출처를 밝히면 상업적 이용을 포함해 자유롭게 쓰고 고칠 수 있습니다.
- 출처 표시: "K-DIRA v3 (https://github.com/froggy-hyun/K-DIRA)". 시세에서 나온 값을 쓰면 "한국거래소 통계정보"도 함께 밝혀 주십시오.

## 출처와 이용

- 공시 목록·원문: 금융감독원 전자공시시스템 OpenDART(https://opendart.fss.or.kr)
- 시세: 한국거래소 KRX Open API 일별 매매정보(https://openapi.krx.co.kr). 출처는 "한국거래소 통계정보"로 밝힙니다.
- 이 데이터는 연구 목적으로 만들었습니다. 투자 판단에 쓰지 마십시오.

## 한계

- 접수 시각이 들어 있지 않아 장중·장후 공시를 구분하지 않습니다. 같은 날 접수 공시는 모두 그날을 t로 둡니다.
  - 실험 공시는 DART 화면의 접수 시각으로 따로 확인했습니다. 약 60%가 장 마감 뒤 공시였고, t를 다음 거래일로 옮기면 라벨의 약 17%가 바뀝니다.
  - 논문의 주 결과는 이렇게 옮긴 사건일 기준 라벨로 학습하고 채점한 수치입니다. 가설 판정은 접수일 기준과 모두 같았습니다(RESULTS.md 4.7).
  - 접수 시각과 사건일 기준 라벨은 v3에 들어 있지 않습니다. 저장소의 `scripts/collect_disclosure_times.py`와 `scripts/event_time.py`로 만들 수 있습니다.
- 시세 자료가 2014-07부터라 그보다 먼저 상장폐지된 종목은 없습니다.
- 원문은 실험 표본 공시에만 있습니다. 나머지 공시는 제목·서식명만 있습니다.
- Test 기간은 8개월입니다. 공시 유형별 반응 방향은 해마다 조금씩 바뀝니다(인접 연도 순위 상관 0.49 ~ 0.77, 사건일 기준 라벨로는 0.39 ~ 0.61). 다만 2018 ~ 2025년 순차 평가에서 학습 기간(1년 / 3년 / 전체)에 따른 macro-F1 차이는 0.006 안입니다.

## 인용

```
K-DIRA: Korean Disclosure–Investor Reaction Alignment, v3 (2026-12-09).
https://github.com/froggy-hyun/K-DIRA
```
