from __future__ import annotations

import pytest

from kdira.krx_prices import krx_rows_to_prices


def _row(code: str, close: str, change: str, volume: str = "100") -> dict[str, str]:
    return {
        "ISU_CD": code,
        "TDD_CLSPRC": close,
        "CMPPREVDD_PRC": change,
        "TDD_OPNPRC": close,
        "TDD_HGPRC": close,
        "TDD_LWPRC": close,
        "ACC_TRDVOL": volume,
        "ACC_TRDVAL": "1000",
    }


def test_split_is_adjusted_with_krx_base_price() -> None:
    # 1:10 액면분할: 10,000원 → 기준가 1,000원, 다음날 1,100원(+10%)
    days = [
        ("KOSPI", "20250102", [_row("000001", "10000", "0")]),
        ("KOSPI", "20250103", [_row("000001", "1100", "100")]),
    ]
    prices, skipped = krx_rows_to_prices(days)

    assert [p.close_price for p in prices] == [10000, 1100]
    assert prices[0].adjusted_close == pytest.approx(1000)
    assert prices[1].adjusted_close == pytest.approx(1100)
    assert prices[1].adjusted_close / prices[0].adjusted_close - 1 == pytest.approx(0.10)
    assert skipped == {"missing_close": 0, "duplicate_stock_day": 0}


def test_zero_open_uses_close_and_missing_close_is_skipped() -> None:
    no_trade = _row("000002", "2400", "0", volume="0") | {"TDD_OPNPRC": "0", "TDD_HGPRC": "0"}
    days = [("KONEX", "20250102", [no_trade, _row("000003", "0", "0")])]
    prices, skipped = krx_rows_to_prices(days)

    assert len(prices) == 1
    assert prices[0].open_price == 2400
    assert prices[0].market == "KONEX"
    assert skipped["missing_close"] == 1
