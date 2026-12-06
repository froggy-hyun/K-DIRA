"""OpenDART 공시 목록을 기간 단위로 수집해 샤드 JSONL로 저장한다.

예: 2024년 전체를 페이지 상한 없이 수집
    python -m scripts.collect_disclosures --all-pages \
        --begin-date 2024-01-01 --end-date 2024-12-31 \
        --output-path data/raw/opendart/backfill/2024/collected_alerts.jsonl \
        --report-path data/raw/opendart/backfill/reports/2024.json

API 키는 환경 변수 또는 gitignore된 secrets.local.env의 OPEN_DART_API_KEY로 읽는다.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from kdira.jsonl import write_sharded_jsonl
from kdira.opendart import (
    collect_open_dart,
    collection_status_to_dict,
    load_local_env,
    merge_raw_alerts,
    raw_alert_to_dict,
    read_raw_alerts,
    should_write_raw_alerts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data/raw/opendart/latest/collected_alerts.jsonl"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data/raw/opendart/latest/collection-report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenDART 공시 목록을 수집한다.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument(
        "--all-pages",
        action="store_true",
        help="각 수집 기간의 OpenDART 전체 페이지를 끝까지 조회한다.",
    )
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument(
        "--begin-date",
        type=date.fromisoformat,
        help="지정하면 --end-date까지의 일수로 --days를 대신한다.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / "secrets.local.env")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="이전 리포트의 완료 기간은 건너뛰고 기존 수집분에 이어 붙인다.",
    )
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args()
    days = _resolve_days(parser, args)

    load_local_env(args.env_file)
    existing = read_raw_alerts(args.output_path)
    done_windows = _completed_windows(args.report_path) if args.resume else []
    result = collect_open_dart(
        days=days,
        pages=None if args.all_pages else args.pages,
        end_date=args.end_date,
        sleep_seconds=args.sleep_seconds,
        skip_windows=set(done_windows),
    )
    result.status.completed_windows[:0] = done_windows
    reuse = args.reuse_existing or args.resume
    alerts = merge_raw_alerts([*(existing if reuse else []), *result.alerts])
    should_write = should_write_raw_alerts(
        existing_count=len(existing),
        next_count=len(alerts),
        force=args.force_overwrite,
    )
    if should_write:
        write_sharded_jsonl(args.output_path, [raw_alert_to_dict(alert) for alert in alerts])

    report = {
        "write_status": "written" if should_write else "skipped_existing_dataset_is_larger",
        "existing_count": len(existing),
        "raw_count": len(alerts),
        "provider_statuses": collection_status_to_dict([result.status]),
        "output": _report_path(args.output_path),
        "request": {
            "begin_date": args.begin_date.isoformat() if args.begin_date else None,
            "end_date": args.end_date.isoformat() if args.end_date else None,
            "days": days,
            "all_pages": args.all_pages,
            "pages": None if args.all_pages else args.pages,
        },
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False))


def _completed_windows(report_path: Path) -> list[str]:
    if not report_path.exists():
        return []
    report = json.loads(report_path.read_text(encoding="utf-8"))
    statuses = report.get("provider_statuses", [])
    return [str(name) for status in statuses for name in status.get("completed_windows", [])]


def _resolve_days(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.begin_date is None:
        return int(args.days)
    if args.end_date is None:
        parser.error("--begin-date requires --end-date")
    days = int((args.end_date - args.begin_date).days) + 1
    if days < 1:
        parser.error("--begin-date must not be after --end-date")
    return days


def _report_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
