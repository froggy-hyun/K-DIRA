"""받아 둔 공시 원본 ZIP에서 본문을 뽑아 build_dataset이 읽는 원문 파일을 만든다.

원문 행에는 content_hash를 넣지 않는다. 넣으면 build_dataset이 문서 ID를 다시 계산해
원문 유무에 따라 같은 공시의 ID가 바뀌기 때문이다. 본문 해시는 full_content_sha256에 둔다.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from kdira.jsonl import write_sharded_jsonl
from kdira.opendart_document import document_path, extract_document, load_status_log

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = PROJECT_ROOT / "data/fulltext/v2/targets.jsonl"
DEFAULT_ROOT = PROJECT_ROOT / "data/raw/opendart/documents"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/fulltext/v2/disclosure_full_content.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "reports/fulltext-v2/report.json"
MIN_TEXT_LENGTH = 50


def main() -> None:
    parser = argparse.ArgumentParser(description="공시 원본에서 본문을 뽑는다.")
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--documents-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    targets = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    unavailable = load_status_log(args.documents_root / "status.jsonl")
    rows: list[dict[str, Any]] = []
    outcome_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    outcome_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    lengths: list[int] = []
    for target in targets:
        outcome, row = extract_target(target, args.documents_root, unavailable)
        outcome_by_split[target["split"]][outcome] += 1
        outcome_by_type[target["report_type"]][outcome] += 1
        if row is not None:
            rows.append(row)
            lengths.append(len(row["full_content"]))
    write_sharded_jsonl(args.output, rows)

    lengths.sort()
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "target_count": len(targets),
        "extracted_count": len(rows),
        "coverage": round(len(rows) / len(targets), 6) if targets else 0.0,
        "outcome_by_split": {k: dict(v) for k, v in sorted(outcome_by_split.items())},
        "text_length_quantiles": {
            q: lengths[min(int(len(lengths) * q / 100), len(lengths) - 1)]
            for q in (5, 25, 50, 75, 95)
        }
        if lengths
        else {},
        "outcome_by_report_type": {
            report_type: dict(counts) | {"failure_rate": _failure_rate(counts)}
            for report_type, counts in sorted(
                outcome_by_type.items(), key=lambda item: -sum(item[1].values())
            )
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    summary = {k: v for k, v in report.items() if k != "outcome_by_report_type"}
    print(json.dumps(summary, ensure_ascii=False))


def extract_target(
    target: dict[str, Any], root: Path, unavailable: dict[str, str]
) -> tuple[str, dict[str, Any] | None]:
    """결과 구분: extracted, too_short, bad_zip, unavailable_013/014, not_downloaded."""
    rcept_no = target["rcept_no"]
    path = document_path(root, rcept_no)
    if not path.exists():
        status = unavailable.get(rcept_no)
        return (f"unavailable_{status}" if status else "not_downloaded"), None
    try:
        document = extract_document(path.read_bytes(), rcept_no)
    except zipfile.BadZipFile:
        return "bad_zip", None
    if len(document.text) < MIN_TEXT_LENGTH:
        return "too_short", None
    return "extracted", {
        "source_url": target["source_url"],
        "provider": "open-dart",
        "published_at": target["published_at"],
        "title": target["title"],
        "rcept_no": rcept_no,
        "full_content": document.text,
        "full_content_sha256": sha256(document.text.encode()).hexdigest(),
        "main_file": document.main_file,
        "file_count": document.file_count,
    }


def _failure_rate(counts: Counter[str]) -> float:
    attempted = sum(v for k, v in counts.items() if k != "not_downloaded")
    failed = sum(v for k, v in counts.items() if k not in {"extracted", "not_downloaded"})
    return round(failed / attempted, 6) if attempted else 0.0


if __name__ == "__main__":
    main()
