"""KRX 일별 매매정보 파일로 수정주가가 들어간 일별 시세 패널을 만든다.

KRX 대비(CMPPREVDD_PRC)는 액면분할·감자·권리락 등을 반영한 기준가 대비 변동이므로
일간 수익률을 종가 / (종가 - 대비) - 1로 계산하면 기업행위가 반영된다.
이 수익률을 누적한 지수를 마지막 종가에 맞춰 수정종가(adjusted_close)로 쓴다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from kdira.dataset.schema import DailyPrice


def _number(value: Any) -> float:
    text = str(value or "").replace(",", "").strip()
    if not text or text == "-":
        return 0.0
    return float(text)


def krx_rows_to_prices(
    daily_rows: Iterable[tuple[str, str, Sequence[dict[str, Any]]]],
) -> tuple[list[DailyPrice], dict[str, int]]:
    """daily_rows: (시장, YYYYMMDD, 행 목록). 결과와 함께 제외 사유 집계를 돌려준다."""
    by_stock: dict[str, list[tuple[str, str, float, float, float, float, float, int, float]]] = {}
    skipped = {"missing_close": 0, "duplicate_stock_day": 0}
    seen: set[tuple[str, str]] = set()
    for market, bas_dd, rows in daily_rows:
        trade_date = f"{bas_dd[:4]}-{bas_dd[4:6]}-{bas_dd[6:]}"
        for row in rows:
            code = str(row.get("ISU_CD", "")).strip()
            close = _number(row.get("TDD_CLSPRC"))
            if not code or close <= 0:
                skipped["missing_close"] += 1
                continue
            if (code, trade_date) in seen:
                skipped["duplicate_stock_day"] += 1
                continue
            seen.add((code, trade_date))
            change = _number(row.get("CMPPREVDD_PRC"))
            open_price = _number(row.get("TDD_OPNPRC")) or close
            high_price = _number(row.get("TDD_HGPRC")) or close
            low_price = _number(row.get("TDD_LWPRC")) or close
            by_stock.setdefault(code, []).append(
                (
                    trade_date,
                    market,
                    open_price,
                    high_price,
                    low_price,
                    close,
                    change,
                    int(_number(row.get("ACC_TRDVOL"))),
                    _number(row.get("ACC_TRDVAL")),
                )
            )
    prices: list[DailyPrice] = []
    for code, series in sorted(by_stock.items()):
        series.sort(key=lambda item: item[0])
        index_values: list[float] = []
        level = series[0][5]
        for position, item in enumerate(series):
            close, change = item[5], item[6]
            base = close - change
            if position > 0 and base > 0:
                level *= close / base
            index_values.append(level)
        scale = series[-1][5] / index_values[-1] if index_values[-1] > 0 else 1.0
        for item, value in zip(series, index_values, strict=True):
            prices.append(
                DailyPrice(
                    stock_code=code,
                    trade_date=item[0],
                    market=item[1],
                    open_price=item[2],
                    high_price=item[3],
                    low_price=item[4],
                    close_price=item[5],
                    adjusted_close=value * scale,
                    volume=item[7],
                    trading_value=item[8],
                )
            )
    return prices, skipped
