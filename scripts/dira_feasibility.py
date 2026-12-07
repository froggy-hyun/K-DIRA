"""K-DIRA 타당성 실험: 공시 후 [t, t+1] 시장 반응 라벨과 텍스트·메타데이터 기준선.

사전 고정 설정
- 대상: 대표 상장종목에 연결된 중요 공시 유형(키워드 목록), 정정·결과보고서·신탁 제외
- 정답: CAR[t, t+1] = 공시 유효거래일 t와 t+1의 시장조정 초과수익 합
  SCAR = CAR / (sigma_pre * sqrt(2)), sigma_pre는 t-61..t-2 일별 초과수익 표준편차
  SCAR <= -1 NEGATIVE, SCAR >= +1 POSITIVE, 그 외 NEUTRAL
- 교란: 같은 종목에서 ±3 달력일 안에 다른 유형의 중요 공시가 있으면 제외
- 분할: K-DIRA 데이터셋 시간 분할(Train < 2025-12-24, Validation 2026-01~03, Test >= 2026-04-01)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")
SCAR_THRESHOLD = 1.0
PRE_WINDOW = 60
MIN_PRE_OBSERVATIONS = 40
_RCEPT_NO = re.compile(r"rcpNo=(\d{14})")
BRACKET_PREFIX = re.compile(r"^(\[[^\]]*\]\s*)+")
TRAILING_PAREN = re.compile(r"\([^()]*\)$")
MATERIAL_KEYWORDS = (
    "주요사항보고서",
    "단일판매ㆍ공급계약",
    "매출액또는손익구조",
    "영업(잠정)실적",
    "결산실적공시예고",
    "현금ㆍ현물배당결정",
    "타법인주식및출자증권",
    "신규시설투자",
    "유형자산",
    "유상증자결정",
    "무상증자결정",
    "사채권발행결정",
    "자기주식",
    "주식소각결정",
    "감자결정",
    "채무보증결정",
    "금전대여결정",
    "단기차입금증가결정",
    "소송등의",
    "최대주주변경",
    "투자판단관련주요경영사항",
    "횡령",
    "배임",
    "부도",
    "회생절차",
    "파산",
    "상장폐지",
    "감사의견",
    "매매거래정지",
    "불성실공시",
    "조회공시요구",
    "풍문또는보도에대한해명",
    "특허권취득",
    "영업정지",
    "합병",
    "분할",
    "공개매수",
)
EXCLUDED_KEYWORDS = ("결과보고서", "신탁계약", "종료보고서")


def _rcept_no(source_url: str) -> str:
    """공시 URL의 접수번호. 없으면 다른 공시보다 뒤로 가도록 큰 값을 준다."""
    match = _RCEPT_NO.search(source_url)
    return match.group(1) if match else "9" * 14


def normalize_report_type(report_name: str) -> tuple[str, bool]:
    name = report_name.strip()
    corrected = bool(BRACKET_PREFIX.match(name))
    name = BRACKET_PREFIX.sub("", name).strip()
    if name.startswith("주요사항보고서(") and ")" in name:
        inner = name[len("주요사항보고서(") : name.index(")")]
        return f"주요사항보고서:{inner}", corrected
    previous = None
    while previous != name:
        previous = name
        name = TRAILING_PAREN.sub("", name).strip()
    return name, corrected


def is_material(report_type: str) -> bool:
    return any(key in report_type for key in MATERIAL_KEYWORDS) and not any(
        key in report_type for key in EXCLUDED_KEYWORDS
    )


class PricePanel:
    def __init__(self, path: Path) -> None:
        table = pq.read_table(
            path,
            columns=[
                "stock_code",
                "trade_date",
                "market",
                "adjusted_close",
                "close_price",
                "volume",
            ],
        )
        table = table.set_column(
            1,
            "trade_date",
            pc.cast(
                pc.strptime(table.column("trade_date"), format="%Y-%m-%d", unit="s"), pa.date32()
            ),
        )
        table = table.sort_by([("stock_code", "ascending"), ("trade_date", "ascending")])
        codes = table.column("stock_code").to_numpy(zero_copy_only=False).astype(str)
        self.days = table.column("trade_date").cast(pa.int32()).to_numpy()
        adjusted = table.column("adjusted_close").to_numpy(zero_copy_only=False).astype(float)
        close = table.column("close_price").to_numpy(zero_copy_only=False).astype(float)
        volume = table.column("volume").to_numpy(zero_copy_only=False).astype(float)
        markets = table.column("market").to_numpy(zero_copy_only=False).astype(str)
        unique_codes, starts = np.unique(codes, return_index=True)
        ends = np.append(starts[1:], len(codes))
        self.bounds = {
            str(code): (int(start), int(end))
            for code, start, end in zip(unique_codes, starts, ends, strict=True)
        }
        same_stock = np.zeros(len(codes), dtype=bool)
        same_stock[1:] = codes[1:] == codes[:-1]
        previous = np.roll(adjusted, 1)
        valid = same_stock & (adjusted > 0) & (previous > 0)
        returns = np.full(len(codes), np.nan)
        returns[valid] = adjusted[valid] / previous[valid] - 1
        # 수정주가 오류로 인한 극단값은 시장 평균과 초과수익 계산에서 제외한다.
        returns[np.abs(returns) > 0.35] = np.nan
        market_names, market_index = np.unique(markets, return_inverse=True)
        day_offset = self.days - self.days.min()
        key = market_index * (int(day_offset.max()) + 1) + day_offset
        finite = np.isfinite(returns)
        sums = np.bincount(key[finite], weights=returns[finite], minlength=int(key.max()) + 1)
        counts = np.bincount(key[finite], minlength=int(key.max()) + 1)
        market_mean = np.divide(sums, counts, out=np.full(len(sums), np.nan), where=counts > 0)
        self.abnormal = returns - market_mean[key]
        self.liquidity = close * volume
        self.markets = markets
        self.market_names = [str(name) for name in market_names]

    def event(self, stock_code: str, trade_date: str) -> dict[str, Any] | None:
        bounds = self.bounds.get(stock_code)
        if bounds is None:
            return None
        start, end = bounds
        target = (date.fromisoformat(trade_date) - date(1970, 1, 1)).days
        offset = int(np.searchsorted(self.days[start:end], target))
        index = start + offset
        if index >= end or self.days[index] != target:
            return None
        if index + 1 >= end or index - PRE_WINDOW - 1 < start:
            return None
        event_ar = self.abnormal[index : index + 2]
        pre = self.abnormal[index - PRE_WINDOW - 1 : index - 1]
        pre = pre[np.isfinite(pre)]
        if not np.all(np.isfinite(event_ar)) or len(pre) < MIN_PRE_OBSERVATIONS:
            return None
        sigma = float(np.std(pre, ddof=1))
        if sigma <= 0:
            return None
        car = float(event_ar.sum())
        momentum = self.abnormal[index - 21 : index - 1]
        liquidity = self.liquidity[index - 21 : index - 1]
        return {
            "car": car,
            "scar": car / (sigma * math.sqrt(2)),
            "sigma_pre": sigma,
            "ar_prev": float(np.nan_to_num(self.abnormal[index - 1])),
            "momentum_20": float(np.nansum(momentum)),
            "log_liquidity_20": float(np.log1p(np.nanmean(liquidity))),
            "market": str(self.markets[index]),
        }


def reaction_label(scar: float) -> str:
    if scar <= -SCAR_THRESHOLD:
        return "NEGATIVE"
    if scar >= SCAR_THRESHOLD:
        return "POSITIVE"
    return "NEUTRAL"


def build_events(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    documents = pq.read_table(
        dataset_dir / "documents.parquet",
        columns=[
            "document_id",
            "source_type",
            "source_url",
            "title",
            "snippet",
            "full_text",
            "effective_trade_date",
        ],
        filters=pc.field("source_type") == "DISCLOSURE",
    ).to_pylist()
    entities = pq.read_table(
        dataset_dir / "document_entities.parquet",
        columns=["document_id", "stock_code", "relation"],
        filters=pc.field("relation") == "PRIMARY",
    ).to_pylist()
    primary = {row["document_id"]: row["stock_code"] for row in entities}
    splits = pq.read_table(dataset_dir / "splits.parquet").to_pylist()
    split_by_document = {row["document_id"]: row["split"] for row in splits}
    strict = pq.read_table(
        dataset_dir / "market_impacts.parquet", columns=["document_id", "stock_code", "confounded"]
    ).to_pylist()
    strict_confounded = {
        (row["document_id"], row["stock_code"]): bool(row["confounded"]) for row in strict
    }

    funnel: Counter[str] = Counter()
    candidates: dict[tuple[str, str, str], dict[str, Any]] = {}
    for document in documents:
        funnel["disclosures"] += 1
        stock_code = primary.get(document["document_id"])
        if stock_code is None:
            continue
        funnel["primary_linked"] += 1
        report_type, corrected = normalize_report_type(str(document["snippet"]))
        if corrected:
            continue
        funnel["not_correction"] += 1
        if not is_material(report_type):
            continue
        funnel["material"] += 1
        key = (stock_code, str(document["effective_trade_date"]), report_type)
        # 같은 종목·거래일·유형이 여러 건이면 먼저 접수된 공시를 쓴다.
        # 문서 ID(해시)로 고르면 원문 유무에 따라 ID가 바뀔 때 고르는 공시도 바뀐다.
        order = (_rcept_no(str(document["source_url"])), document["document_id"])
        if key in candidates and candidates[key]["order"] <= order:
            continue
        candidates[key] = {
            "order": order,
            "document_id": document["document_id"],
            "stock_code": stock_code,
            "effective_trade_date": str(document["effective_trade_date"]),
            "report_type": report_type,
            "text": " ".join(
                part
                for part in (str(document["snippet"]), str(document["full_text"] or ""))
                if part
            ),
            "title": str(document["title"]),
            "has_full_text": bool(document["full_text"]),
            "split": split_by_document.get(document["document_id"], "EMBARGO"),
            "strict_confounded": strict_confounded.get((document["document_id"], stock_code), True),
        }
    funnel["material_dedup_stock_date_type"] = len(candidates)
    for candidate in candidates.values():
        del candidate["order"]

    by_stock: dict[str, list[tuple[date, str]]] = defaultdict(list)
    for stock_code, trade_date, report_type in candidates:
        by_stock[stock_code].append((date.fromisoformat(trade_date), report_type))
    events = []
    for (stock_code, trade_date, report_type), row in candidates.items():
        current = date.fromisoformat(trade_date)
        # 거래일 대신 달력일 ±3일로 근사해 주말을 사이에 둔 인접 거래일을 포함한다.
        if any(
            other_type != report_type and abs((other - current).days) <= 3
            for other, other_type in by_stock[stock_code]
        ):
            continue
        events.append(row)
    funnel["loose_unconfounded"] = len(events)
    return events, dict(funnel)


def attach_reactions(events: list[dict[str, Any]], prices: PricePanel) -> list[dict[str, Any]]:
    rows = []
    for event in events:
        reaction = prices.event(event["stock_code"], event["effective_trade_date"])
        if reaction is None:
            continue
        rows.append(event | reaction | {"label": reaction_label(reaction["scar"])})
    return rows


def evaluate(rows: list[dict[str, Any]], probabilities: np.ndarray) -> dict[str, Any]:
    expected = [row["label"] for row in rows]
    predicted = [LABELS[int(index)] for index in probabilities.argmax(axis=1)]
    score = probabilities[:, 2] - probabilities[:, 0]
    scar = np.array([row["scar"] for row in rows])
    directional = np.abs(scar) >= SCAR_THRESHOLD
    predicted_positive = np.array([label == "POSITIVE" for label in predicted])
    predicted_negative = np.array([label == "NEGATIVE" for label in predicted])
    return {
        "n": len(rows),
        "accuracy": round(float(accuracy_score(expected, predicted)), 4),
        "macro_f1": round(
            float(f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0)), 4
        ),
        "f1_by_label": {
            label: round(float(value), 4)
            for label, value in zip(
                LABELS,
                f1_score(expected, predicted, labels=LABELS, average=None, zero_division=0),
                strict=True,
            )
        },
        "spearman_score_vs_scar": round(float(spearmanr(score, scar).statistic), 4),
        "direction_accuracy_on_directional": round(
            float(np.mean(np.sign(score[directional]) == np.sign(scar[directional]))), 4
        ),
        "mean_scar_predicted_positive_minus_negative": round(
            float(scar[predicted_positive].mean() - scar[predicted_negative].mean())
            if predicted_positive.any() and predicted_negative.any()
            else float("nan"),
            4,
        ),
        "predicted_distribution": dict(Counter(predicted)),
    }


def paired_day_bootstrap(
    rows: list[dict[str, Any]],
    first: np.ndarray,
    second: np.ndarray,
    samples: int = 1000,
) -> dict[str, list[float]]:
    by_day: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_day[row["effective_trade_date"]].append(index)
    days = sorted(by_day)
    rng = random.Random(20260715)  # noqa: S311  # 재현용 고정 표본추출
    expected = np.array([LABELS.index(row["label"]) for row in rows])
    scar = np.array([row["scar"] for row in rows])
    first_class = first.argmax(axis=1)
    second_class = second.argmax(axis=1)
    first_score = first[:, 2] - first[:, 0]
    second_score = second[:, 2] - second[:, 0]
    f1_diff, rho_diff = [], []
    for _ in range(samples):
        picked = np.array([i for _ in days for i in by_day[rng.choice(days)]])
        f1_diff.append(
            f1_score(
                expected[picked],
                second_class[picked],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
            - f1_score(
                expected[picked],
                first_class[picked],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )
        rho_diff.append(
            spearmanr(second_score[picked], scar[picked]).statistic
            - spearmanr(first_score[picked], scar[picked]).statistic
        )
    out = {}
    for name, values in (("macro_f1", f1_diff), ("spearman", rho_diff)):
        values.sort()
        out[name] = [
            round(values[int(0.025 * samples)], 4),
            round(values[int(0.975 * samples) - 1], 4),
        ]
    return out


def _listing_status_labels(
    rows: list[dict[str, Any]], history_path: Path
) -> dict[str, dict[str, int]] | None:
    """종목 이력의 마지막 거래일이 자료 끝보다 앞서면 상장폐지 종목으로 본다."""
    if not history_path.exists():
        return None
    with history_path.open(newline="", encoding="utf-8") as file:
        active = {row["stock_code"]: row["active"] == "Y" for row in csv.DictReader(file)}
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        is_active = active.get(row["stock_code"])
        status = "unknown" if is_active is None else ("listed" if is_active else "delisted")
        groups[status][row["label"]] += 1
    return {status: dict(counts) for status, counts in sorted(groups.items())}


def classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=2_000, class_weight="balanced", C=1.0)


def ordered_probabilities(model: LogisticRegression, features: Any) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features))
    order = [list(model.classes_).index(label) for label in LABELS]
    return raw[:, order]


def kr_finbert_probabilities(rows: list[dict[str, Any]], model_dir: Path) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    id2label = {int(key): value.upper() for key, value in model.config.id2label.items()}
    order = [next(i for i, name in id2label.items() if name == label) for label in LABELS]
    outputs = []
    texts = [f"{row['title']} {row['text']}" for row in rows]
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(
                texts[start : start + 64],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            ).to(device)
            outputs.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
    return np.concatenate(outputs)[:, order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data/k_dira/v2")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "reports/dira-feasibility"
    )
    parser.add_argument(
        "--train-start",
        type=date.fromisoformat,
        default=None,
        help="이 날짜 이전 유효거래일의 Train 표본을 뺀다(학습 기간 비교용).",
    )
    parser.add_argument(
        "--train-end",
        type=date.fromisoformat,
        default=None,
        help="이 날짜부터의 Train 표본을 뺀다(학습 기간 비교용).",
    )
    parser.add_argument(
        "--test-end",
        type=date.fromisoformat,
        default=None,
        help="이 날짜부터의 Test 표본을 뺀다(이전 버전과 같은 Test 기간으로 비교할 때).",
    )
    parser.add_argument(
        "--stock-history",
        type=Path,
        default=PROJECT_ROOT / "data/reference/korea_stock_history.csv",
        help="있으면 상장폐지 종목과 상장 유지 종목의 라벨 분포를 따로 집계한다.",
    )
    parser.add_argument(
        "--sentiment-silver",
        type=Path,
        default=PROJECT_ROOT / "data/labels/disclosure_sentiment_silver.jsonl",
    )
    parser.add_argument(
        "--sentiment-gold",
        type=Path,
        action="append",
        default=[
            PROJECT_ROOT / "data/labels/disclosure_sentiment_gold_confirmatory.jsonl",
            PROJECT_ROOT / "data/labels/disclosure_sentiment_gold_auxiliary_v2.jsonl",
        ],
    )
    parser.add_argument(
        "--kr-finbert-dir", type=Path, default=PROJECT_ROOT / "models/kr-finbert-sc-raw-reference"
    )
    parser.add_argument("--skip-kr-finbert", action="store_true")
    args = parser.parse_args()

    events, funnel = build_events(args.dataset_dir)
    prices = PricePanel(args.dataset_dir / "prices_daily.parquet")
    rows = attach_reactions(events, prices)
    funnel["with_price_reaction"] = len(rows)
    partitions = {
        name: [row for row in rows if row["split"] == name]
        for name in ("TRAIN", "VALIDATION", "TEST")
    }
    full_train_count = len(partitions["TRAIN"])
    if args.test_end is not None:
        partitions["TEST"] = [
            row
            for row in partitions["TEST"]
            if row["effective_trade_date"] < args.test_end.isoformat()
        ]
    partitions["TRAIN"] = [
        row
        for row in partitions["TRAIN"]
        if (args.train_start is None or row["effective_trade_date"] >= args.train_start.isoformat())
        and (args.train_end is None or row["effective_trade_date"] < args.train_end.isoformat())
    ]
    train, validation, test = partitions["TRAIN"], partitions["VALIDATION"], partitions["TEST"]
    labels_train = [row["label"] for row in train]

    report: dict[str, Any] = {
        "schema_version": "k-dira-feasibility/v1",
        "design": {
            "label": "SCAR[t,t+1] = (AR_t + AR_t+1) / (sigma_pre * sqrt(2)); |SCAR|>=1 directional",
            "pre_window_trading_days": PRE_WINDOW,
            "abnormal_return": "stock return minus same-market equal-weighted mean return",
            "confounding": (
                "drop if another material disclosure type on the same stock within ±3 calendar days"
            ),
            "material_keywords": MATERIAL_KEYWORDS,
            "excluded_keywords": EXCLUDED_KEYWORDS,
        },
        "funnel": funnel,
        "train_filter": {
            "train_start": args.train_start.isoformat() if args.train_start else None,
            "train_end": args.train_end.isoformat() if args.train_end else None,
            "train_count_before_filter": full_train_count,
            "test_end": args.test_end.isoformat() if args.test_end else None,
            "train_trade_date_range": [
                min((row["effective_trade_date"] for row in train), default=""),
                max((row["effective_trade_date"] for row in train), default=""),
            ],
        },
        "partition_count": {name: len(values) for name, values in partitions.items()},
        "label_distribution_by_year": {
            year: dict(
                Counter(row["label"] for row in rows if row["effective_trade_date"][:4] == year)
            )
            for year in sorted({row["effective_trade_date"][:4] for row in rows})
        },
        "label_distribution_by_listing_status": _listing_status_labels(rows, args.stock_history),
        "label_distribution": {
            name: dict(Counter(row["label"] for row in values))
            for name, values in partitions.items()
        },
        "test_full_text_share": round(
            sum(row["has_full_text"] for row in test) / max(len(test), 1), 4
        ),
        "strict_unconfounded_test_count": sum(not row["strict_confounded"] for row in test),
    }

    type_encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    type_train = type_encoder.fit_transform([[row["report_type"]] for row in train])
    meta_names = ("sigma_pre", "ar_prev", "momentum_20", "log_liquidity_20")
    scaler = StandardScaler()
    market_encoder = OneHotEncoder(handle_unknown="ignore")

    def meta(values: list[dict[str, Any]], fit: bool = False) -> csr_matrix:
        numeric = np.array([[row[name] for name in meta_names] for row in values])
        numeric = np.nan_to_num(numeric)
        markets = [[row["market"]] for row in values]
        if fit:
            return hstack(
                [csr_matrix(scaler.fit_transform(numeric)), market_encoder.fit_transform(markets)]
            ).tocsr()
        return hstack(
            [csr_matrix(scaler.transform(numeric)), market_encoder.transform(markets)]
        ).tocsr()

    meta_train = meta(train, fit=True)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True
    )
    text_train = vectorizer.fit_transform([row["text"] for row in train])

    def features(values: list[dict[str, Any]], kind: str) -> Any:
        parts = {
            "type": lambda: type_encoder.transform([[row["report_type"]] for row in values]),
            "meta": lambda: meta(values),
            "text": lambda: vectorizer.transform([row["text"] for row in values]),
        }
        return hstack([parts[name]() for name in kind.split("+")]).tocsr()

    train_parts = {"type": type_train, "meta": meta_train, "text": text_train}
    probabilities: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {}
    prior = Counter(labels_train)
    prior_vector = np.array([[prior[label] / len(labels_train) for label in LABELS]])
    probabilities["prior"] = np.repeat(prior_vector, len(test), axis=0)
    for kind in ("type", "meta", "type+meta", "text", "text+type+meta"):
        model = classifier()
        model.fit(hstack([train_parts[name] for name in kind.split("+")]).tocsr(), labels_train)
        probabilities[kind] = ordered_probabilities(model, features(test, kind))
        results[kind] = {
            "validation": evaluate(
                validation, ordered_probabilities(model, features(validation, kind))
            ),
            "test": evaluate(test, probabilities[kind]),
        }
    results["prior"] = {"test": evaluate(test, probabilities["prior"])}

    # 같은 TF-IDF·학습량에서 감성 라벨과 시장 반응 라벨을 비교한다.
    silver = [
        json.loads(line)
        for line in args.sentiment_silver.read_text(encoding="utf-8").splitlines()
        if line
    ]
    document_text = {row["document_id"]: row["text"] for row in rows}
    silver_texts = [document_text.get(row["document_id"], row["text"]) for row in silver]
    silver_labels = [row["sentiment"] for row in silver]
    sentiment_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
    )
    sentiment_model = classifier().fit(
        sentiment_vectorizer.fit_transform(silver_texts), silver_labels
    )
    probabilities["text_sentiment_silver"] = ordered_probabilities(
        sentiment_model, sentiment_vectorizer.transform([row["text"] for row in test])
    )
    rng = random.Random(20260715)  # noqa: S311  # 재현용 고정 표본추출
    matched = rng.sample(train, len(silver))
    matched_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
    )
    matched_model = classifier().fit(
        matched_vectorizer.fit_transform([row["text"] for row in matched]),
        [row["label"] for row in matched],
    )
    probabilities["text_reaction_matched_n"] = ordered_probabilities(
        matched_model, matched_vectorizer.transform([row["text"] for row in test])
    )
    for kind in ("text_sentiment_silver", "text_reaction_matched_n"):
        results[kind] = {"test": evaluate(test, probabilities[kind])}
    report["matched_training_size"] = len(silver)
    report["silver_label_distribution"] = dict(Counter(silver_labels))

    if not args.skip_kr_finbert:
        probabilities["kr_finbert_sc_raw"] = kr_finbert_probabilities(test, args.kr_finbert_dir)
        results["kr_finbert_sc_raw"] = {"test": evaluate(test, probabilities["kr_finbert_sc_raw"])}

    gold: dict[tuple[str, str], str] = {}
    for path in args.sentiment_gold:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                gold[(row["document_id"], row["stock_code"])] = row["sentiment"]
    gold_rows = [row for row in test if (row["document_id"], row["stock_code"]) in gold]
    if gold_rows:
        one_hot = np.array(
            [
                [float(gold[(row["document_id"], row["stock_code"])] == label) for label in LABELS]
                for row in gold_rows
            ]
        )
        test_position = {id(row): i for i, row in enumerate(test)}
        gold_positions = [test_position[id(row)] for row in gold_rows]
        results["sentiment_gold_on_overlap"] = {
            "test": evaluate(gold_rows, one_hot),
            "text_type_meta_on_same_rows": evaluate(
                gold_rows, probabilities["text+type+meta"][gold_positions]
            ),
        }

    comparisons = {
        "text_vs_type": ("type", "text"),
        "type_meta_vs_type": ("type", "type+meta"),
        "text_type_meta_vs_type_meta": ("type+meta", "text+type+meta"),
        "reaction_vs_sentiment_labels_same_n": ("text_sentiment_silver", "text_reaction_matched_n"),
    }
    if "kr_finbert_sc_raw" in probabilities:
        comparisons["text_type_meta_vs_kr_finbert"] = ("kr_finbert_sc_raw", "text+type+meta")
    report["paired_trade_day_bootstrap_95ci_second_minus_first"] = {
        name: {"first": first, "second": second}
        | paired_day_bootstrap(test, probabilities[first], probabilities[second])
        for name, (first, second) in comparisons.items()
    }
    by_type: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(test):
        by_type[row["report_type"]].append(index)
    report["test_by_report_type_top"] = {
        report_type: {
            "n": len(indices),
            "label_distribution": dict(Counter(test[i]["label"] for i in indices)),
            "mean_scar": round(float(np.mean([test[i]["scar"] for i in indices])), 4),
            "text_type_meta_spearman": round(
                float(
                    spearmanr(
                        probabilities["text+type+meta"][indices, 2]
                        - probabilities["text+type+meta"][indices, 0],
                        [test[i]["scar"] for i in indices],
                    ).statistic
                ),
                4,
            ),
        }
        for report_type, indices in sorted(by_type.items(), key=lambda item: -len(item[1]))[:15]
        if len(indices) >= 30
    }
    report["results"] = results

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "test-predictions.jsonl").open("w", encoding="utf-8") as file:
        for index, row in enumerate(test):
            file.write(
                json.dumps(
                    {
                        "document_id": row["document_id"],
                        "stock_code": row["stock_code"],
                        "effective_trade_date": row["effective_trade_date"],
                        "report_type": row["report_type"],
                        "scar": round(row["scar"], 6),
                        "label": row["label"],
                        "probabilities": {
                            name: [round(float(v), 6) for v in values[index]]
                            for name, values in probabilities.items()
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {"funnel": funnel, "partition_count": report["partition_count"]}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
