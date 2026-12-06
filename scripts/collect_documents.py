"""실험 대상 중요 공시의 원본(document.xml)을 Test → Validation → Train 순서로 받는다.

대상은 dira_feasibility와 같은 규칙(대표 종목 연결, 정정 제외, 중요 유형, 교란 제외,
주가 반응 있음)으로 고른 공시다. 대상 목록이 없으면 데이터셋에서 먼저 만든다.
받은 ZIP은 접수번호별로 보관하므로 같은 명령을 다시 실행하면 남은 공시만 받는다.
인증키가 모두 한도에 걸리면 멈추고, 다음 날 같은 명령으로 이어받는다.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from kdira.opendart import OpenDartKeyPool, load_local_env, load_open_dart_keys
from kdira.opendart_document import DocumentCollectionReport, collect_documents
from scripts.dira_feasibility import PricePanel, attach_reactions, build_events

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data/k_dira/v2"
DEFAULT_TARGETS = PROJECT_ROOT / "data/fulltext/v2/targets.jsonl"
DEFAULT_ROOT = PROJECT_ROOT / "data/raw/opendart/documents"
SPLIT_ORDER = {"TEST": 0, "VALIDATION": 1, "TRAIN": 2, "EMBARGO": 3}
_RCEPT_NO = re.compile(r"rcpNo=(\d{14})")


def main() -> None:
    parser = argparse.ArgumentParser(description="중요 공시 원본을 받는다.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--rebuild-targets", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / "secrets.local.env")
    args = parser.parse_args()

    if args.rebuild_targets or not args.targets.exists():
        targets = build_targets(args.dataset_dir)
        args.targets.parent.mkdir(parents=True, exist_ok=True)
        with args.targets.open("w", encoding="utf-8") as file:
            for row in targets:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    targets = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    load_local_env(args.env_file)
    key_pool = OpenDartKeyPool(load_open_dart_keys())
    started = datetime.now().astimezone()
    report_path = args.output_root / "reports" / f"{started:%Y%m%d-%H%M%S}.json"

    def write_report(report: DocumentCollectionReport) -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "started_at": started.isoformat(),
            "updated_at": datetime.now().astimezone().isoformat(),
            "targets": _display_path(args.targets),
            "key_count": key_pool.size,
            **report.to_dict(),
        }
        report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")

    report = collect_documents(
        (row["rcept_no"] for row in targets),
        args.output_root,
        key_pool,
        sleep_seconds=args.sleep_seconds,
        max_requests=args.max_requests,
        on_progress=write_report,
    )
    write_report(report)
    print(json.dumps(report.to_dict(), ensure_ascii=False))


def build_targets(dataset_dir: Path) -> list[dict[str, Any]]:
    events, _ = build_events(dataset_dir)
    rows = attach_reactions(events, PricePanel(dataset_dir / "prices_daily.parquet"))
    ids = [row["document_id"] for row in rows]
    documents = pq.read_table(
        dataset_dir / "documents.parquet",
        columns=["document_id", "source_url", "published_at_kst"],
        filters=pc.field("document_id").isin(ids),
    ).to_pylist()
    by_id = {row["document_id"]: row for row in documents}
    targets = []
    for row in rows:
        document = by_id[row["document_id"]]
        match = _RCEPT_NO.search(document["source_url"])
        if match is None:
            continue
        targets.append(
            {
                "rcept_no": match.group(1),
                "document_id": row["document_id"],
                "source_url": document["source_url"],
                "published_at": document["published_at_kst"][:10].replace("-", ""),
                "title": row["title"],
                "report_type": row["report_type"],
                "split": row["split"],
                "stock_code": row["stock_code"],
            }
        )
    # 최근 공시가 실험에 더 중요하므로 같은 분할 안에서는 최근 것부터 받는다.
    targets.sort(key=lambda row: (SPLIT_ORDER.get(row["split"], 9), -int(row["rcept_no"])))
    return targets


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
