"""KRX Open API 일별 매매정보를 날짜·시장별 JSON 파일로 저장한다.

예: 2014-07-01부터 오늘까지 세 시장 전체
    python -m scripts.collect_krx_daily --begin-date 2014-07-01

이미 받은 날짜는 건너뛰므로 중단되면 같은 명령으로 다시 실행한다.
인증키는 secrets.local.env의 KRX_SERVICE_KEY에서 읽는다.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime
from pathlib import Path

from kdira.krx import KRX_MARKET_ENDPOINTS, collect_krx_daily, weekdays
from kdira.opendart import load_local_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data/raw/krx/daily"


def main() -> None:
    parser = argparse.ArgumentParser(description="KRX 일별 매매정보를 수집한다.")
    parser.add_argument("--begin-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--markets", nargs="+", default=list(KRX_MARKET_ENDPOINTS), choices=KRX_MARKET_ENDPOINTS
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_ROOT / "collection-report.json")
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / "secrets.local.env")
    args = parser.parse_args()

    load_local_env(args.env_file)
    auth_key = os.environ.get("KRX_SERVICE_KEY", "")
    if not auth_key:
        raise SystemExit("KRX_SERVICE_KEY가 없다.")
    started = datetime.now().astimezone().isoformat()
    status = collect_krx_daily(
        args.output_root,
        weekdays(args.begin_date, args.end_date),
        args.markets,
        auth_key,
        sleep_seconds=args.sleep_seconds,
        max_requests=args.max_requests,
    )
    report = {
        "started_at": started,
        "finished_at": datetime.now().astimezone().isoformat(),
        "begin_date": args.begin_date.isoformat(),
        "end_date": args.end_date.isoformat(),
        "markets": args.markets,
        **status.to_dict(),
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
