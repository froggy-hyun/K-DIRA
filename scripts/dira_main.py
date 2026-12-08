"""K-DIRA 6단계 본 실험. 설계와 가설은 docs/ROADMAP.md 6단계 "사전 고정 설계"를 따른다.

- validation 단계: Test 행을 버린 뒤 학습 기간을 고르고, R-bert를 미세조정해 에폭을 고른다.
- test 단계: validation 결과(기간·에폭)를 읽어 모든 모델을 Test에서 한 번 평가한다.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_feasibility import (
    LABELS,
    PricePanel,
    attach_reactions,
    build_events,
    classifier,
    evaluate,
    ordered_probabilities,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data/k_dira/v2"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports/dira-main"
DEFAULT_FINBERT = PROJECT_ROOT / "models/kr-finbert-sc-raw-reference"
DEFAULT_BERT_OUTPUT = PROJECT_ROOT / "models/dira-r-bert"
DEFAULT_SILVER = PROJECT_ROOT / "data/labels/disclosure_sentiment_silver.jsonl"
DEFAULT_GOLD = PROJECT_ROOT / "data/labels/disclosure_sentiment_gold_confirmatory.jsonl"
DEFAULT_SILVER_FULL = PROJECT_ROOT / "data/fulltext/v2/sentiment_full_content.jsonl"

WINDOWS = {"2015-01": "2015-01-01", "2020-06": "2020-06-01", "2023-01": "2023-01-01"}
TFIDF_BODY_CHARS = 4_000
BERT_MAX_TOKENS = 512
BERT_SETTINGS = {
    "learning_rate": 2e-5,
    "batch_size": 16,
    "epochs": 2,
    "warmup_ratio": 0.06,
    "seed": 20261208,
}
BOOTSTRAP_SAMPLES = 1_000
BOOTSTRAP_SEED = 20261208
SAME_N_SEED = 20261208
HYPOTHESES = {
    "H1_reaction_full_vs_finbert": ("S-finbert", "R-full"),
    "H2_full_vs_title": ("R-title", "R-full"),
    "H3_bert_vs_tfidf": ("R-full", "R-bert"),
    "H4_reaction_vs_sentiment_same_n": ("S-silver", "R-same-n"),
}
# 유형 이름에 이 낱말이 들어가면 해당 묶음으로 따로 집계한다.
TYPE_GROUPS = {
    "실적": ("실적", "손익구조"),
    "공급계약": ("공급계약",),
    "유상증자": ("유상증자",),
    "배당": ("배당",),
}
_RCEPT_NO = re.compile(r"rcpNo=(\d{14})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument("--bert-output-dir", type=Path, default=DEFAULT_BERT_OUTPUT)
    parser.add_argument(
        "--bert-checkpoint",
        type=Path,
        help="test 단계에서 validation.json의 체크포인트 대신 쓸 경로(다른 환경 재현용).",
    )
    parser.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    parser.add_argument("--silver-full", type=Path, default=DEFAULT_SILVER_FULL)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument(
        "--skip-bert", action="store_true", help="validation 단계에서 미세조정을 건너뛴다."
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "validation":
        run_validation(args)
    else:
        run_test(args)


# --- 데이터 ---


def load_rows(dataset_dir: Path, *, drop_test: bool) -> list[dict[str, Any]]:
    events, _ = build_events(dataset_dir)
    if drop_test:
        # validation 단계는 Test 행의 주가 반응(라벨)을 아예 계산하지 않는다.
        events = [event for event in events if event["split"] != "TEST"]
    rows = attach_reactions(events, PricePanel(dataset_dir / "prices_daily.parquet"))
    rows = [row for row in rows if row["split"] in {"TRAIN", "VALIDATION", "TEST"}]
    documents = pq.read_table(
        dataset_dir / "documents.parquet",
        columns=["document_id", "snippet", "full_text", "source_url"],
        filters=pc.field("document_id").isin([row["document_id"] for row in rows]),
    ).to_pylist()
    by_id = {document["document_id"]: document for document in documents}
    for row in rows:
        document = by_id[row["document_id"]]
        match = _RCEPT_NO.search(str(document["source_url"]))
        row["rcept_no"] = match.group(1) if match else ""
        row["heading"] = f"{row['title']} {document['snippet']}"
        row["body"] = str(document["full_text"] or "")
    return rows


def tfidf_text(row: dict[str, Any]) -> str:
    return f"{row['heading']}\n{row['body'][:TFIDF_BODY_CHARS]}"


def bert_text(row: dict[str, Any]) -> str:
    return f"{row['heading']}\n{row['body']}"


def in_window(row: dict[str, Any], window: str) -> bool:
    return bool(row["effective_trade_date"] >= WINDOWS[window])


# --- 선형 모델 ---

META_NAMES = ("sigma_pre", "ar_prev", "momentum_20", "log_liquidity_20")


class LinearModel:
    """kind: "type+meta", "title+type+meta", "full+type+meta", "full"."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.parts = kind.split("+")
        self.type_encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
        self.market_encoder = OneHotEncoder(handle_unknown="ignore")
        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            max_features=200_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.model = classifier()

    def _text(self, row: dict[str, Any]) -> str:
        return row["heading"] if "title" in self.parts else tfidf_text(row)

    def _features(self, rows: list[dict[str, Any]], fit: bool) -> csr_matrix:
        blocks = []
        if "title" in self.parts or "full" in self.parts:
            texts = [self._text(row) for row in rows]
            blocks.append(
                self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
            )
        if "type" in self.parts:
            types = [[row["report_type"]] for row in rows]
            blocks.append(
                self.type_encoder.fit_transform(types)
                if fit
                else self.type_encoder.transform(types)
            )
        if "meta" in self.parts:
            numeric = np.nan_to_num(np.array([[row[n] for n in META_NAMES] for row in rows]))
            markets = [[row["market"]] for row in rows]
            if fit:
                blocks += [
                    csr_matrix(self.scaler.fit_transform(numeric)),
                    self.market_encoder.fit_transform(markets),
                ]
            else:
                blocks += [
                    csr_matrix(self.scaler.transform(numeric)),
                    self.market_encoder.transform(markets),
                ]
        return hstack(blocks).tocsr()

    def fit(self, rows: list[dict[str, Any]], labels: list[str]) -> LinearModel:
        self.model.fit(self._features(rows, fit=True), labels)
        return self

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        return ordered_probabilities(self.model, self._features(rows, fit=False))


# --- KR-FinBERT ---


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def bert_predict(
    model: Any, tokenizer: Any, texts: list[str], label_order: list[int]
) -> np.ndarray:
    import torch

    device = _device()
    model.to(device).eval()
    encoded = tokenizer(texts, truncation=True, max_length=BERT_MAX_TOKENS)["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    output = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(order), 64):
            picked = order[start : start + 64]
            batch = tokenizer.pad(
                {"input_ids": [encoded[i] for i in picked]}, return_tensors="pt"
            ).to(device)
            logits = model(**batch).logits
            output[picked] = torch.softmax(logits, dim=-1).cpu().numpy()[:, label_order]
    return output


def finbert_sentiment(rows: list[dict[str, Any]], model_dir: Path) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    id2label = {int(key): value.upper() for key, value in model.config.id2label.items()}
    order = [next(i for i, name in id2label.items() if name == label) for label in LABELS]
    return bert_predict(model, tokenizer, [bert_text(row) for row in rows], order)


def train_bert(
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    base_dir: Path,
    output_dir: Path,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    """KR-FinBERT-SC 인코더에 새 분류층을 붙여 반응 라벨로 미세조정한다. 에폭마다 저장·평가."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    settings = BERT_SETTINGS
    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True)
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = {label: index for index, label in enumerate(LABELS)}
    model.classifier.weight.data.normal_(mean=0.0, std=model.config.initializer_range)
    model.classifier.bias.data.zero_()
    model.to(device)

    encoded = tokenizer([bert_text(row) for row in train], truncation=True, max_length=512)
    input_ids = encoded["input_ids"]
    labels = [LABELS.index(row["label"]) for row in train]
    counts = Counter(labels)
    weights = torch.tensor(
        [len(labels) / (len(LABELS) * counts[index]) for index in range(len(LABELS))],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    batch_size = int(settings["batch_size"])
    epochs = int(settings["epochs"])
    steps_per_epoch = (len(train) + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]))
    scheduler = get_linear_schedule_with_warmup(  # type: ignore[no-untyped-call]
        optimizer,
        num_warmup_steps=int(steps_per_epoch * epochs * float(settings["warmup_ratio"])),
        num_training_steps=steps_per_epoch * epochs,
    )
    rng = random.Random(seed)  # noqa: S311  # 재현용 고정 순서
    results = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        running = 0.0
        for step in range(steps_per_epoch):
            picked = order[step * batch_size : (step + 1) * batch_size]
            batch = tokenizer.pad(
                {"input_ids": [input_ids[i] for i in picked]}, return_tensors="pt"
            ).to(device)
            target = torch.tensor([labels[i] for i in picked], device=device)
            loss = loss_fn(model(**batch).logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += float(loss.detach())
            if (step + 1) % 200 == 0:
                log(
                    f"epoch {epoch} step {step + 1}/{steps_per_epoch} "
                    f"loss {running / 200:.4f} elapsed {(time.time() - started) / 60:.1f}m"
                )
                running = 0.0
        checkpoint = output_dir / f"epoch-{epoch}"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        probabilities = bert_predict(
            model, tokenizer, [bert_text(row) for row in validation], [0, 1, 2]
        )
        metrics = evaluate(validation, probabilities)
        log(f"epoch {epoch} validation macro_f1 {metrics['macro_f1']}")
        results.append({"epoch": epoch, "checkpoint": _relative(checkpoint), "validation": metrics})
    return results


def bert_reaction(rows: list[dict[str, Any]], checkpoint: Path) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    return bert_predict(model, tokenizer, [bert_text(row) for row in rows], [0, 1, 2])


# --- 단계 ---


def _logger(path: Path) -> Callable[[str], None]:
    def log(message: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    return log


def run_validation(args: argparse.Namespace) -> None:
    log = _logger(args.output_dir / "validation.log")
    rows = load_rows(args.dataset_dir, drop_test=True)
    train = [row for row in rows if row["split"] == "TRAIN"]
    validation = [row for row in rows if row["split"] == "VALIDATION"]
    log(f"train {len(train)} validation {len(validation)}")
    windows: dict[str, dict[str, Any]] = {}
    for window in WINDOWS:
        subset = [row for row in train if in_window(row, window)]
        model = LinearModel("full+type+meta").fit(subset, [row["label"] for row in subset])
        metrics = evaluate(validation, model.predict(validation))
        windows[window] = {"train_count": len(subset), "validation": metrics}
        log(f"window {window} n={len(subset)} R-full validation macro_f1 {metrics['macro_f1']}")
    chosen = max(windows, key=lambda name: windows[name]["validation"]["macro_f1"])
    report: dict[str, Any] = {
        "schema_version": "k-dira-main-validation/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "windows": windows,
        "chosen_window": chosen,
        "bert_settings": BERT_SETTINGS,
    }
    _write(args.output_dir / "validation.json", report)
    if args.skip_bert:
        return
    subset = [row for row in train if in_window(row, chosen)]
    log(f"R-bert training on window {chosen} n={len(subset)}")
    epochs = train_bert(subset, validation, args.finbert_dir, args.bert_output_dir, log)
    best = max(epochs, key=lambda item: item["validation"]["macro_f1"])
    report |= {"bert_epochs": epochs, "chosen_epoch": best["epoch"]}
    report["chosen_checkpoint"] = best["checkpoint"]
    _write(args.output_dir / "validation.json", report)


def run_test(args: argparse.Namespace) -> None:
    log = _logger(args.output_dir / "test.log")
    selection = json.loads((args.output_dir / "validation.json").read_text(encoding="utf-8"))
    window = selection["chosen_window"]
    rows = load_rows(args.dataset_dir, drop_test=False)
    train = [row for row in rows if row["split"] == "TRAIN" and in_window(row, window)]
    validation = [row for row in rows if row["split"] == "VALIDATION"]
    test = [row for row in rows if row["split"] == "TEST"]
    labels = [row["label"] for row in train]
    log(f"window {window} train {len(train)} validation {len(validation)} test {len(test)}")

    probabilities: dict[str, np.ndarray] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    prior = Counter(labels)
    vector = np.array([[prior[label] / len(labels) for label in LABELS]])
    probabilities["P"] = np.repeat(vector, len(test), axis=0)
    for name, kind in (
        ("R-type", "type+meta"),
        ("R-title", "title+type+meta"),
        ("R-full", "full+type+meta"),
    ):
        model = LinearModel(kind).fit(train, labels)
        probabilities[name] = model.predict(test)
        validation_probabilities[name] = model.predict(validation)
        log(f"{name} done")
    checkpoint = args.bert_checkpoint or PROJECT_ROOT / selection["chosen_checkpoint"]
    probabilities["R-bert"] = bert_reaction(test, checkpoint)
    validation_probabilities["R-bert"] = bert_reaction(validation, checkpoint)
    log("R-bert done")
    probabilities["S-finbert"] = finbert_sentiment(test, args.finbert_dir)
    log("S-finbert done")

    silver = load_jsonl_payloads(args.silver)
    silver_body = {
        str(row["rcept_no"]): str(row["full_content"])
        for row in load_jsonl_payloads(args.silver_full)
    }
    silver_rows = []
    for row in silver:
        match = _RCEPT_NO.search(str(row.get("source_url") or row.get("canonical_url")))
        rcept_no = match.group(1) if match else ""
        silver_rows.append(
            {"heading": f"{row['title']} {row['snippet']}", "body": silver_body.get(rcept_no, "")}
        )
    silver_model = LinearModel("full").fit(silver_rows, [str(row["sentiment"]) for row in silver])
    probabilities["S-silver"] = silver_model.predict(test)
    matched = random.Random(SAME_N_SEED).sample(train, len(silver))  # noqa: S311
    same_n = LinearModel("full").fit(matched, [row["label"] for row in matched])
    probabilities["R-same-n"] = same_n.predict(test)
    log("S-silver, R-same-n done")

    results = {
        name: {"test": evaluate(test, values)}
        | (
            {"validation": evaluate(validation, validation_probabilities[name])}
            if name in validation_probabilities
            else {}
        )
        for name, values in probabilities.items()
    }
    hypotheses = {
        name: {"first": first, "second": second}
        | paired_bootstrap(test, probabilities[first], probabilities[second])
        for name, (first, second) in HYPOTHESES.items()
    }
    report = {
        "schema_version": "k-dira-main-test/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "selection": {
            "window": window,
            "epoch": selection.get("chosen_epoch"),
            "checkpoint": selection.get("chosen_checkpoint"),
        },
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "silver": len(silver),
            "silver_with_body": sum(bool(row["body"]) for row in silver_rows),
            "test_with_body": sum(bool(row["body"]) for row in test),
        },
        "label_distribution": {
            "train": dict(Counter(labels)),
            "test": dict(Counter(row["label"] for row in test)),
            "silver": dict(Counter(str(row["sentiment"]) for row in silver)),
        },
        "results": results,
        "hypotheses": hypotheses,
        "by_report_type": by_report_type(test, probabilities),
        "sentiment_gold_overlap": gold_overlap(test, args.gold),
    }
    _write(args.output_dir / "test.json", report)
    with (args.output_dir / "test-predictions.jsonl").open("w", encoding="utf-8") as file:
        for index, row in enumerate(test):
            payload = {
                "rcept_no": row["rcept_no"],
                "stock_code": row["stock_code"],
                "effective_trade_date": row["effective_trade_date"],
                "report_type": row["report_type"],
                "label": row["label"],
                "scar": round(float(row["scar"]), 6),
            } | {
                name: [round(float(v), 5) for v in values[index]]
                for name, values in probabilities.items()
                if name != "P"
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    log("test report written")


# --- 분석 ---


def paired_bootstrap(
    rows: list[dict[str, Any]], first: np.ndarray, second: np.ndarray
) -> dict[str, Any]:
    """거래일 단위로 복원 추출해 macro-F1 차이(second − first)의 구간을 낸다."""
    expected = np.array([LABELS.index(row["label"]) for row in rows])
    first_class, second_class = first.argmax(axis=1), second.argmax(axis=1)

    def macro(indices: np.ndarray, predicted: np.ndarray) -> float:
        return float(
            f1_score(
                expected[indices],
                predicted[indices],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )

    everything = np.arange(len(rows))
    point = macro(everything, second_class) - macro(everything, first_class)
    by_day: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_day[row["effective_trade_date"]].append(index)
    days = sorted(by_day)
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311  # 재현용 고정 표본추출
    differences = []
    for _ in range(BOOTSTRAP_SAMPLES):
        picked = np.array([i for _ in days for i in by_day[rng.choice(days)]])
        differences.append(macro(picked, second_class) - macro(picked, first_class))
    values = np.array(differences)
    return {
        "macro_f1_difference": round(point, 4),
        "ci95": [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)],
        "ci98_75_bonferroni": [round(float(np.quantile(values, q)), 4) for q in (0.00625, 0.99375)],
        "trading_days": len(days),
    }


def by_report_type(
    rows: list[dict[str, Any]], probabilities: dict[str, np.ndarray]
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    counts = Counter(row["report_type"] for row in rows)
    for index, row in enumerate(rows):
        if counts[row["report_type"]] >= 100:
            groups[f"type:{row['report_type']}"].append(index)
        for group, words in TYPE_GROUPS.items():
            if any(word in row["report_type"] for word in words):
                groups[f"group:{group}"].append(index)
    output = {}
    for name, indices in sorted(groups.items(), key=lambda item: -len(item[1])):
        subset = [rows[i] for i in indices]
        output[name] = {
            "n": len(indices),
            "label_distribution": dict(Counter(row["label"] for row in subset)),
            "models": {
                model: {
                    key: value
                    for key, value in evaluate(subset, values[indices]).items()
                    if key in {"macro_f1", "spearman_score_vs_scar"}
                }
                for model, values in probabilities.items()
                if model != "P"
            },
        }
    return output


def gold_overlap(rows: list[dict[str, Any]], gold_path: Path) -> dict[str, Any]:
    """감성 gold와 겹치는 Test 공시에서 감성 판정과 반응 라벨의 일치 정도."""
    gold = {}
    for row in load_jsonl_payloads(gold_path):
        match = _RCEPT_NO.search(str(row.get("source_url") or row.get("canonical_url") or ""))
        if match:
            gold[(match.group(1), str(row["stock_code"]))] = str(row["sentiment"])
    pairs = [
        (gold[(row["rcept_no"], row["stock_code"])], row["label"])
        for row in rows
        if (row["rcept_no"], row["stock_code"]) in gold
    ]
    if not pairs:
        return {"n": 0}
    sentiment, reaction = zip(*pairs, strict=True)
    return {
        "n": len(pairs),
        "agreement": round(float(np.mean([a == b for a, b in pairs])), 4),
        "macro_f1_sentiment_as_prediction": round(
            float(f1_score(reaction, sentiment, labels=LABELS, average="macro", zero_division=0)),
            4,
        ),
        "crosstab_sentiment_to_reaction": {
            label: dict(Counter(b for a, b in pairs if a == label)) for label in LABELS
        },
    }


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
