"""KRX 일별 매매정보와 OpenDART 고유번호로 상장폐지 종목을 포함한 종목 이력을 만든다.

고유번호 파일(corpCode.xml 압축)이 없으면 OPEN_DART_API_KEY로 먼저 내려받는다.
--evaluate-dataset을 주면 그 데이터셋의 공시 제목을 현재 종목 목록과 종목 이력에 각각 대 보고
상장 종목에 연결되는 공시 수가 얼마나 늘어나는지 기록한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from kdira.krx import KRX_MARKET_ENDPOINTS, read_krx_daily
from kdira.stock_history import (
    StockHistoryEntry,
    build_stock_history,
    load_corp_codes,
    write_stock_history,
)
from kdira.stock_universe import load_env_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KRX_ROOT = PROJECT_ROOT / "data/raw/krx/daily"
DEFAULT_CORP_CODES = PROJECT_ROOT / "data/reference/opendart_corp_code.zip"
DEFAULT_CURRENT = PROJECT_ROOT / "data/reference/korea_stock_universe.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/reference/korea_stock_history.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports/stock-history/report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="상장폐지 종목을 포함한 종목 이력을 만든다.")
    parser.add_argument("--krx-root", type=Path, default=DEFAULT_KRX_ROOT)
    parser.add_argument("--corp-codes", type=Path, default=DEFAULT_CORP_CODES)
    parser.add_argument("--current-universe", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--evaluate-dataset", type=Path)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / "secrets.local.env")
    args = parser.parse_args()
    if not args.corp_codes.exists():
        load_env_file(args.env_file)
        download_corp_codes(args.corp_codes, os.environ.get("OPEN_DART_API_KEY", ""))

    daily = [
        (market, bas_dd, rows)
        for market in KRX_MARKET_ENDPOINTS
        for bas_dd, rows in read_krx_daily(args.krx_root, market)
    ]
    corp_codes = load_corp_codes(args.corp_codes)
    entries = build_stock_history(daily, corp_codes)
    write_stock_history(args.output, entries)

    trading_days = sorted({bas_dd for _, bas_dd, rows in daily if rows})
    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "krx_trading_day_range": [trading_days[0], trading_days[-1]] if trading_days else [],
        "krx_trading_day_count": len(trading_days),
        "stock_count": len(entries),
        "active_count": sum(e.active for e in entries),
        "inactive_count": sum(not e.active for e in entries),
        "inactive_by_last_year": dict(
            sorted(Counter(e.last_trade_date[:4] for e in entries if not e.active).items())
        ),
        "market_count": dict(sorted(Counter(e.market for e in entries).items())),
        "market_changed_count": sum(len(e.market_history) > 1 for e in entries),
        "name_changed_count": sum(len(e.name_history) > 1 for e in entries),
        "dart_corp_code_matched": sum(bool(e.dart_corp_code) for e in entries),
        "dart_corp_code_matched_inactive": sum(
            bool(e.dart_corp_code) for e in entries if not e.active
        ),
    }
    if args.evaluate_dataset:
        report["relink_evaluation"] = evaluate_relink(
            args.evaluate_dataset, entries, args.current_universe
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(report, ensure_ascii=False))


def download_corp_codes(path: Path, api_key: str) -> None:
    """OpenDART 고유번호 전체(corpCode.xml 압축)를 내려받는다. 상장폐지 회사도 들어 있다."""
    if not api_key:
        raise SystemExit("OPEN_DART_API_KEY가 없어 고유번호 파일을 내려받을 수 없다.")
    request = Request(
        f"https://opendart.fss.or.kr/api/corpCode.xml?{urlencode({'crtfc_key': api_key})}",
        headers={"User-Agent": "K-DIRA stock history"},
    )
    with urlopen(request, timeout=60) as response:  # noqa: S310  # nosec B310
        payload = response.read()
    if not payload.startswith(b"PK"):
        raise SystemExit("고유번호 파일 대신 오류 응답을 받았다. 인증키와 한도를 확인한다.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def evaluate_relink(
    dataset_dir: Path, entries: list[StockHistoryEntry], current_universe: Path
) -> dict[str, Any]:
    """공시 제목 앞부분(회사명)이 상장 종목 회사명과 일치하는지를 두 종목 목록으로 비교한다.

    종목 이력 쪽은 공시 유효 거래일에 실제로 거래되던 종목만 인정한다.
    """
    with current_universe.open(newline="", encoding="utf-8") as file:
        current = {row["stock_name"]: row["stock_code"] for row in csv.DictReader(file)}
    by_name: dict[str, list[StockHistoryEntry]] = {}
    for entry in entries:
        names = {entry.stock_name, entry.dart_corp_name, *(n for n, _, _ in entry.name_history)}
        for name in names - {""}:
            by_name.setdefault(name, []).append(entry)
    table = pq.read_table(
        dataset_dir / "documents.parquet", columns=["title", "effective_trade_date"]
    )
    total = 0
    current_hits = 0
    history_hits = 0
    history_inactive_hits = 0
    history_only_by_year: Counter[str] = Counter()
    titles = table.column("title").to_pylist()
    trade_dates = table.column("effective_trade_date").to_pylist()
    for title, trade_date in zip(titles, trade_dates, strict=True):
        total += 1
        prefixes = _name_prefixes(str(title))
        if any(prefix in current for prefix in prefixes):
            current_hits += 1
        matched = [
            entry
            for prefix in prefixes
            for entry in by_name.get(prefix, [])
            if entry.first_trade_date <= trade_date <= entry.last_trade_date
        ]
        if matched:
            history_hits += 1
            if not any(prefix in current for prefix in prefixes):
                history_only_by_year[str(trade_date)[:4]] += 1
            if all(not entry.active for entry in matched):
                history_inactive_hits += 1
    return {
        "dataset": str(dataset_dir),
        "document_count": total,
        "title_prefix_linked_current_universe": current_hits,
        "title_prefix_linked_stock_history": history_hits,
        "added_by_history": history_hits - current_hits,
        "linked_to_inactive_stock_only": history_inactive_hits,
        "history_only_by_year": dict(sorted(history_only_by_year.items())),
    }


def _name_prefixes(title: str) -> list[str]:
    """제목은 "회사명 보고서명" 형식이므로 공백마다 끊어 회사명 후보를 만든다(최대 3단어)."""
    words = title.split(" ")
    return [" ".join(words[:count]) for count in range(1, min(len(words), 4))]


if __name__ == "__main__":
    main()
