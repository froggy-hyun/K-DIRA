"""공개용 K-DIRA v2 묶음을 만든다.

구성
- dataset/: build_dataset 결과(공시·종목 연결·분할·시장 반응·시세)와 매니페스트
- benchmark/dira_events.parquet: 6단계 실험 표본(Train·Validation·Test)과 SCAR 라벨, 본문
- benchmark/results/: 6단계 Validation 선택과 Test 결과, Test 예측
- reference/: 종목 이력
- labels/: 감성 silver·gold 라벨과 그 공시 원문
- README.md(데이터셋 설명서), SHA256SUMS
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kdira.jsonl import load_jsonl_payloads, write_jsonl
from scripts.dira_main import load_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILES = (
    "documents.parquet",
    "document_entities.parquet",
    "splits.parquet",
    "market_impacts.parquet",
    "prices_daily.parquet",
    "manifest.json",
)
RESULT_FILES = ("validation.json", "test.json", "test-predictions.jsonl")
LABEL_FILES = {
    "disclosure_sentiment_silver.jsonl": "sentiment_silver.jsonl",
    "disclosure_sentiment_gold_confirmatory.jsonl": "sentiment_gold_confirmatory.jsonl",
    "disclosure_sentiment_gold_auxiliary_v2.jsonl": "sentiment_gold_auxiliary.jsonl",
}
EVENT_COLUMNS = (
    "rcept_no",
    "document_id",
    "stock_code",
    "market",
    "effective_trade_date",
    "report_type",
    "title",
    "heading",
    "body",
    "split",
    "strict_confounded",
    "car",
    "scar",
    "sigma_pre",
    "ar_prev",
    "momentum_20",
    "log_liquidity_20",
    "label",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="공개용 묶음을 만든다.")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data/k_dira/v2")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "reports/dira-main")
    parser.add_argument("--labels-dir", type=Path, default=PROJECT_ROOT / "data/labels")
    parser.add_argument(
        "--sentiment-full",
        type=Path,
        default=PROJECT_ROOT / "data/fulltext/v2/sentiment_full_content.jsonl",
    )
    parser.add_argument(
        "--stock-history",
        type=Path,
        default=PROJECT_ROOT / "data/reference/korea_stock_history.csv",
    )
    parser.add_argument("--card", type=Path, default=PROJECT_ROOT / "docs/DATASET_CARD.md")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/release/k-dira-v2")
    args = parser.parse_args()

    if args.output.exists():
        shutil.rmtree(args.output)
    for folder in ("dataset", "benchmark/results", "reference", "labels"):
        (args.output / folder).mkdir(parents=True)

    for name in DATASET_FILES:
        shutil.copy2(args.dataset_dir / name, args.output / "dataset" / name)
    for name in RESULT_FILES:
        # 결과 파일의 로컬 절대 경로는 저장소 기준 상대 경로로 바꾼다.
        text = (args.results_dir / name).read_text(encoding="utf-8")
        text = text.replace(f"{PROJECT_ROOT}/", "")
        (args.output / "benchmark/results" / name).write_text(text, encoding="utf-8")
    shutil.copy2(args.stock_history, args.output / "reference" / args.stock_history.name)
    for source, target in LABEL_FILES.items():
        shutil.copy2(args.labels_dir / source, args.output / "labels" / target)
    write_jsonl(
        args.output / "labels/sentiment_full_content.jsonl",
        load_jsonl_payloads(args.sentiment_full),
    )

    rows = load_rows(args.dataset_dir, drop_test=False)
    rows.sort(key=lambda row: (row["effective_trade_date"], row["rcept_no"], row["stock_code"]))
    table = pa.table({column: [row[column] for row in rows] for column in EVENT_COLUMNS})
    pq.write_table(table, args.output / "benchmark/dira_events.parquet", compression="zstd")
    shutil.copy2(args.card, args.output / "README.md")

    lines = []
    for path in sorted(args.output.rglob("*")):
        if path.is_file():
            lines.append(f"{_sha256(path)}  {path.relative_to(args.output)}")
    (args.output / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.output}: {len(lines)} files, events {table.num_rows}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
