from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.tradable_returns import (
    DayBootstrap,
    TradePanel,
    calendar_portfolio,
    eligible,
    entry_mode,
    event_windows,
    portfolio_stats,
    signals,
    strong_signals,
)

DAYS = [f"2026-04-{day:02d}" for day in (1, 2, 3, 6, 7, 8, 9, 10, 13, 14)]


def _panel(tmp_path: Path) -> TradePanel:
    """A는 4월 6일 시가에 +10% 뛰고, B와 C는 날마다 시가 = 종가 = 100이다."""
    rows = []
    opens = [100, 100, 100, 110, 121, 121, 121, 121, 121, 121]
    closes = [100, 100, 100, 121, 121, 121, 121, 121, 121, 121]
    for day, opened, close in zip(DAYS, opens, closes, strict=True):
        rows.append(("A", day, opened, close, 10))
    for code in ("B", "C"):
        for day in DAYS:
            rows.append((code, day, 100, 100, 10 if (code, day) != ("C", "2026-04-07") else 0))
    table = pa.table(
        {
            "stock_code": [row[0] for row in rows],
            "trade_date": [row[1] for row in rows],
            "market": ["KOSPI"] * len(rows),
            "open_price": [float(row[2]) for row in rows],
            "close_price": [float(row[3]) for row in rows],
            "adjusted_close": [float(row[3]) for row in rows],
            "volume": [row[4] for row in rows],
        }
    )
    path = tmp_path / "prices.parquet"
    pq.write_table(table, path)
    return TradePanel(path)


def test_entry_mode_follows_the_first_price_after_disclosure() -> None:
    assert entry_mode("AFTER_CLOSE", "16:00") == "open"
    assert entry_mode("PRE_MARKET", "08:30") == "open"
    assert entry_mode("NON_TRADING", "10:00") == "open"
    assert entry_mode("REGULAR", "15:20") == "close"
    assert entry_mode("REGULAR", "15:21") == "next_open"
    assert entry_mode("REGULAR", "10:00", all_next_open=True) == "next_open"
    # 2016-08-01 전에는 종가 단일가가 14:50에 시작했다.
    assert entry_mode("REGULAR", "14:55", listed="2016-07-29") == "next_open"
    assert entry_mode("REGULAR", "14:50", listed="2016-07-29") == "close"
    assert entry_mode("REGULAR", "15:10", listed="2016-08-01") == "close"


def test_panel_splits_the_day_into_overnight_and_intraday(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    index = panel.index_of("A", "2026-04-06")
    assert index is not None
    assert panel.overnight_raw[index] == pytest.approx(0.10)
    assert panel.intraday_raw[index] == pytest.approx(0.10)
    assert panel.close_raw[index] == pytest.approx(0.21)
    # 세 종목 가운데 하나만 움직였으므로 시장 평균은 그 3분의 1이다.
    assert panel.overnight[index] == pytest.approx(0.10 * 2 / 3)
    assert panel.intraday[index] == pytest.approx(0.10 * 2 / 3)
    assert panel.index_of("A", "2026-04-04") is None


def test_windows_depend_on_when_the_filing_came_out(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    row = {"stock_code": "A", "effective_trade_date": "2026-04-06"}
    regular = row | {"session": "REGULAR"}
    rows = [row | {"session": "AFTER_CLOSE"}, regular, regular]
    windows = event_windows(panel, rows, ["16:00", "10:00", "15:25"])
    assert windows["mode"].tolist() == ["open", "close", "next_open"]
    # 시가 진입: 시가까지 오른 몫은 못 얻고, 시가 뒤 몫만 얻는다.
    assert windows["w0"][0] == pytest.approx(0.10 * 2 / 3)
    assert windows["w1"][0] == pytest.approx(0.10 * 2 / 3)
    assert windows["r1"][0] == pytest.approx(0.10)
    # 종가 진입: 당일 오름은 전부 진입 전이다.
    assert windows["w0"][1] == pytest.approx(0.21 * 2 / 3)
    assert windows["w1"][1] == pytest.approx(0.0)
    assert windows["limit_move"][1] == pytest.approx(0.21)
    # 다음 날 시가 진입: 진입일은 4월 7일이다.
    assert windows["entry_day"][2] == (date(2026, 4, 7) - date(1970, 1, 1)).days
    assert windows["w1"][2] == pytest.approx(0.0)
    assert windows["w2"][0] == pytest.approx(0.0)
    assert np.isnan(windows["w3"][0])


def test_eligible_drops_halted_and_limit_locked_trades(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    rows = [
        {"stock_code": "C", "effective_trade_date": "2026-04-07", "session": "AFTER_CLOSE"},
        {"stock_code": "B", "effective_trade_date": "2026-04-07", "session": "AFTER_CLOSE"},
    ]
    windows = event_windows(panel, rows, ["16:00", "16:00"])
    usable, counts = eligible(np.array([1, 1]), windows)
    assert usable.tolist() == [False, True]
    assert counts["halted"] == 1

    windows["limit_move"][1] = 0.295
    assert eligible(np.array([1, 1]), windows)[0].tolist() == [False, False]
    # 상한가로 시작한 종목도 매도 신호라면 팔 수 있다.
    assert eligible(np.array([1, -1]), windows)[0].tolist() == [False, True]


def test_signals_follow_the_predicted_class() -> None:
    probabilities = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
    assert signals(probabilities).tolist() == [-1, 0, 1]


def test_strong_signals_use_only_last_years_thresholds() -> None:
    years = np.array([2018] * 10 + [2019] * 4)
    score = np.array([*np.linspace(-1, 1, 10), -2.0, 0.0, 0.5, 2.0])
    signal = strong_signals(score, years)
    assert signal[:10].tolist() == [0] * 10
    assert signal[10:].tolist() == [-1, 0, 0, 1]


def test_calendar_portfolio_puts_half_the_capital_in_each_cohort() -> None:
    # 0일 묶음 두 건(진입일 +2%, +4% / 다음 날 +1%, +1%), 2일 묶음은 비어 있다.
    daily = calendar_portfolio(
        np.array([0, 0]), np.array([0.02, 0.04]), np.array([0.01, 0.01]), 3, cost=0.004
    )
    assert daily == pytest.approx([0.5 * (0.03 - 0.004), 0.5 * 0.01, 0.0])


def test_portfolio_stats_reports_drawdown_and_yearly_returns() -> None:
    dates = [date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)]
    stats = portfolio_stats(np.array([0.10, -0.50, 0.0, 0.20]), dates)
    assert stats["max_drawdown"] == pytest.approx(-0.5)
    assert stats["by_year"] == {"2024": pytest.approx(-0.45), "2025": pytest.approx(0.2)}


def test_bootstrap_spread_is_paired_by_day() -> None:
    days = ["d1", "d1", "d2", "d2", "d3", "d3"]
    boot = DayBootstrap(days, samples=200)
    values = np.array([0.03, 0.01, 0.03, 0.01, 0.03, 0.01])
    buy = np.array([True, False] * 3)
    point, drawn = boot.spread(values, buy, ~buy)
    assert point == pytest.approx(0.02)
    # 날마다 차이가 같으므로 어느 날을 뽑아도 차이는 같다.
    assert np.allclose(drawn, 0.02)
