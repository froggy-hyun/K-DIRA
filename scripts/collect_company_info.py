"""3차 로드맵 1단계 준비: 종목별 업종코드(OpenDART 기업개황 induty_code)를 받는다.

종목 이력(korea_stock_history.csv)의 dart_corp_code마다 company.json을 한 번 부른다.
응답은 고유번호별로 보관하므로 같은 명령을 다시 실행하면 남은 회사만 받는다.
업종코드는 받는 시점의 값이다(과거 시점의 업종은 알 수 없다).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request

from kdira.opendart import (
    OPEN_DART_STATUS_QUOTA,
    OpenDartKeyPool,
    ProviderCollectionStatus,
    _json_request_with_retry,
    load_local_env,
    load_open_dart_keys,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://opendart.fss.or.kr/api/company.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stock-history",
        type=Path,
        default=PROJECT_ROOT / "data/reference/korea_stock_history.csv",
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/opendart/company")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/reference/company_industry.csv"
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / "secrets.local.env")
    args = parser.parse_args()

    with args.stock_history.open(encoding="utf-8") as handle:
        stocks = [row for row in csv.DictReader(handle) if row["dart_corp_code"]]
    corp_codes = sorted({row["dart_corp_code"] for row in stocks})
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    load_local_env(args.env_file)
    pool = OpenDartKeyPool(load_open_dart_keys())
    status = ProviderCollectionStatus(provider="opendart-company")
    fetched = 0
    for corp_code in corp_codes:
        path = args.raw_dir / f"{corp_code}.json"
        if path.exists():
            continue
        while True:
            query = urlencode({"crtfc_key": pool.current(), "corp_code": corp_code})
            payload = _json_request_with_retry(
                Request(f"{ENDPOINT}?{query}"),  # noqa: S310  # 고정된 https URL
                status,
                max_retries=3,
                base_sleep_seconds=1.0,
            )
            if payload is None or payload.get("status") != OPEN_DART_STATUS_QUOTA:
                break
            pool.mark_exhausted()
            if not pool.available:
                raise SystemExit(f"모든 인증키가 한도에 걸렸습니다. 받은 회사 {fetched}곳")
            print(f"한도: {pool.label}로 바꿉니다.", flush=True)
        if payload is None:
            print(f"{corp_code}: 응답 없음", flush=True)
            continue
        payload.pop("crtfc_key", None)
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        fetched += 1
        if fetched % 500 == 0:
            print(f"받은 회사 {fetched}곳", flush=True)
        time.sleep(args.sleep_seconds)

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stock_code", "dart_corp_code", "induty_code", "status"])
        missing = 0
        for row in stocks:
            path = args.raw_dir / f"{row['dart_corp_code']}.json"
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            induty = str(payload.get("induty_code") or "")
            missing += not induty
            writer.writerow(
                [row["stock_code"], row["dart_corp_code"], induty, payload.get("status", "")]
            )
    print(f"종목 {len(stocks)}개, 업종코드 없음 {missing}개, 이번에 받은 회사 {fetched}곳")


if __name__ == "__main__":
    main()
