"""KRX 일별 매매정보 파일로 시세 패널(parquet)을 만들고 기존 패널과 수익률을 대조한다.

출력 패널은 dataset.schema.DailyPrice 열 구성을 따르므로 build_dataset의 --prices로 바로 쓴다.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kdira.krx import KRX_MARKET_ENDPOINTS, read_krx_daily
from kdira.krx_prices import krx_rows_to_prices

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KRX_ROOT = PROJECT_ROOT / "data/raw/krx/daily"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/market/krx_daily_price.parquet"
DEFAULT_COMPARE = PROJECT_ROOT / "data/market/market_daily_price.parquet"
DEFAULT_REPORT = PROJECT_ROOT / "reports/krx-prices/report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="KRX 일별 시세 패널을 만든다.")
    parser.add_argument("--krx-root", type=Path, default=DEFAULT_KRX_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compare-with", type=Path, default=DEFAULT_COMPARE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    daily = [
        (market, bas_dd, rows)
        for market in KRX_MARKET_ENDPOINTS
        for bas_dd, rows in read_krx_daily(args.krx_root, market)
    ]
    prices, skipped = krx_rows_to_prices(daily)
    del daily
    table = pa.Table.from_pylist([p.__dict__ for p in prices])
    del prices
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.output, compression="zstd")

    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "source": "KRX Open API 일별 매매정보 (유가증권·코스닥·코넥스)",
        "output": _display_path(args.output),
        "sha256": _sha256(args.output),
        "row_count": table.num_rows,
        "stock_count": len(pc.unique(table["stock_code"])),
        "trade_date_range": [
            pc.min(table["trade_date"]).as_py(),
            pc.max(table["trade_date"]).as_py(),
        ],
        "market_row_count": {
            str(k): int(v) for k, v in zip(*_value_counts(table["market"]), strict=True)
        },
        "skipped_rows": skipped,
    }
    if args.compare_with.exists():
        report["comparison"] = compare_returns(table, pq.read_table(args.compare_with))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(report, ensure_ascii=False))


def _value_counts(column: pa.ChunkedArray) -> tuple[list[Any], list[Any]]:
    counts = pc.value_counts(column)
    return counts.field("values").to_pylist(), counts.field("counts").to_pylist()


def _daily_returns(table: pa.Table) -> pa.Table:
    table = table.select(["stock_code", "trade_date", "adjusted_close"]).sort_by(
        [("stock_code", "ascending"), ("trade_date", "ascending")]
    )
    codes = table["stock_code"].to_numpy()
    adjusted = table["adjusted_close"].to_numpy().astype(float)
    dates = table["trade_date"].to_numpy()
    same = np.zeros(len(codes), dtype=bool)
    same[1:] = codes[1:] == codes[:-1]
    previous = np.empty(len(codes), dtype=float)
    previous[0] = np.nan
    previous[1:] = adjusted[:-1]
    previous_date = np.empty(len(codes), dtype=object)
    previous_date[0] = ""
    previous_date[1:] = dates[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(same & (previous > 0), adjusted / previous - 1, np.nan)
    return pa.table(
        {
            "stock_code": codes,
            "trade_date": dates,
            "previous_date": np.where(same, previous_date, ""),
            "ret": returns,
        }
    )


def compare_returns(new: pa.Table, old: pa.Table) -> dict[str, Any]:
    """같은 종목·같은 날·같은 직전 거래일인 수익률끼리 비교한다."""
    new_ret = _daily_returns(new)
    old_ret = _daily_returns(old).rename_columns(
        ["stock_code", "trade_date", "previous_date_old", "ret_old"]
    )
    joined = new_ret.join(old_ret, keys=["stock_code", "trade_date"], join_type="inner")
    previous_new = joined["previous_date"].to_numpy(zero_copy_only=False)
    previous_old = joined["previous_date_old"].to_numpy(zero_copy_only=False)
    ret_new = joined["ret"].to_numpy(zero_copy_only=False).astype(float)
    ret_old = joined["ret_old"].to_numpy(zero_copy_only=False).astype(float)
    valid = (previous_new == previous_old) & np.isfinite(ret_new) & np.isfinite(ret_old)
    diff = np.abs(ret_new[valid] - ret_old[valid])
    new_codes = set(pc.unique(new["stock_code"]).to_pylist())
    old_codes = set(pc.unique(old["stock_code"]).to_pylist())
    overlap_start = max(pc.min(new["trade_date"]).as_py(), pc.min(old["trade_date"]).as_py())
    old_in_range = old.filter(pc.field("trade_date") >= overlap_start)
    return {
        "compared_return_count": int(valid.sum()),
        "abs_diff_median": float(np.median(diff)) if diff.size else None,
        "share_within_0_1pct": float(np.mean(diff <= 0.001)) if diff.size else None,
        "share_within_1pct": float(np.mean(diff <= 0.01)) if diff.size else None,
        "share_over_5pct": float(np.mean(diff > 0.05)) if diff.size else None,
        "stocks_only_in_new": len(new_codes - old_codes),
        "stocks_only_in_old": len(old_codes - new_codes),
        "rows_in_overlap_period_old": old_in_range.num_rows,
        "overlap_start": overlap_start,
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
