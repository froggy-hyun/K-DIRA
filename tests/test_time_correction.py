from __future__ import annotations

from datetime import date, time

from scripts.time_correction import EARLY_CLOSE, MARKET_CLOSE, corrected_date

# 2026-04-03(금), 04-06(월), 04-07(화)이 거래일이고 주말은 휴장이다.
TRADING = [date(2026, 4, 3), date(2026, 4, 6), date(2026, 4, 7)]


def test_pre_market_and_regular_keep_the_day() -> None:
    assert corrected_date("2026-04-03", "08:10", MARKET_CLOSE, TRADING) == (
        "PRE_MARKET",
        "2026-04-03",
    )
    assert corrected_date("2026-04-03", "15:30", MARKET_CLOSE, TRADING) == (
        "REGULAR",
        "2026-04-03",
    )


def test_after_close_moves_to_next_trading_day() -> None:
    assert corrected_date("2026-04-03", "15:31", MARKET_CLOSE, TRADING) == (
        "AFTER_CLOSE",
        "2026-04-06",
    )


def test_non_trading_day_moves_to_next_trading_day() -> None:
    assert corrected_date("2026-04-04", "10:00", MARKET_CLOSE, TRADING) == (
        "NON_TRADING",
        "2026-04-06",
    )


def test_early_close_treats_closing_auction_as_after_close() -> None:
    assert corrected_date("2026-04-06", "15:25", MARKET_CLOSE, TRADING)[0] == "REGULAR"
    assert corrected_date("2026-04-06", "15:25", EARLY_CLOSE, TRADING) == (
        "AFTER_CLOSE",
        "2026-04-07",
    )


def test_after_last_trading_day_has_no_date() -> None:
    assert corrected_date("2026-04-07", "16:00", time(15, 30), TRADING) == ("AFTER_CLOSE", "")
