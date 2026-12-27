from __future__ import annotations

from datetime import date, time

from scripts.event_time import EARLY_CLOSE, MARKET_CLOSE, close_on, corrected_date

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


def test_close_was_half_an_hour_earlier_before_august_2016() -> None:
    # 2016-07-29(금)까지는 15:00 마감, 08-01(월)부터 15:30 마감이다.
    trading = [date(2016, 7, 29), date(2016, 8, 1), date(2016, 8, 2)]
    assert corrected_date("2016-07-29", "15:00", MARKET_CLOSE, trading) == (
        "REGULAR",
        "2016-07-29",
    )
    assert corrected_date("2016-07-29", "15:01", MARKET_CLOSE, trading) == (
        "AFTER_CLOSE",
        "2016-08-01",
    )
    assert corrected_date("2016-08-01", "15:30", MARKET_CLOSE, trading) == (
        "REGULAR",
        "2016-08-01",
    )
    # 종가 단일가 시작도 14:50에서 15:20으로 옮겨졌다.
    assert close_on(date(2016, 7, 29), EARLY_CLOSE) == time(14, 50)
    assert close_on(date(2016, 8, 1), EARLY_CLOSE) == time(15, 20)
    assert corrected_date("2016-07-29", "14:55", EARLY_CLOSE, trading)[0] == "AFTER_CLOSE"


def test_after_last_trading_day_has_no_date() -> None:
    assert corrected_date("2026-04-07", "16:00", time(15, 30), TRADING) == ("AFTER_CLOSE", "")


class _Panel:
    """거래일 달력과 반응 값만 흉내 낸다."""

    def __init__(self, reactions: dict[tuple[str, str], float]) -> None:
        import numpy as np

        self.days = np.array([(day - date(1970, 1, 1)).days for day in TRADING])
        self.reactions = reactions

    def event(self, stock_code: str, trade_date: str) -> dict[str, float] | None:
        scar = self.reactions.get((stock_code, trade_date))
        return None if scar is None else {"scar": scar}


def test_event_reactions_move_after_close_filings_and_keep_the_sample() -> None:
    from scripts.event_time import attach_event_reactions

    panel = _Panel(
        {
            ("A", "2026-04-03"): 0.2,
            ("A", "2026-04-06"): 1.5,
            ("B", "2026-04-06"): -2.0,
            ("C", "2026-04-03"): 0.1,
        }
    )
    events = [
        {"rcept_no": "1", "stock_code": "A", "effective_trade_date": "2026-04-03"},
        # 접수일 기준 반응이 없으면 사건일 반응이 있어도 표본에 넣지 않는다.
        {"rcept_no": "2", "stock_code": "B", "effective_trade_date": "2026-04-03"},
        {"rcept_no": "3", "stock_code": "C", "effective_trade_date": "2026-04-03"},
        {"rcept_no": "4", "stock_code": "A", "effective_trade_date": "2026-04-06"},
    ]
    times = {
        "1": ("2026-04-03", "16:10"),
        "2": ("2026-04-03", "16:10"),
        "3": ("2026-04-03", "17:00"),
    }
    rows, dropped = attach_event_reactions(events, panel, times)  # type: ignore[arg-type]
    assert [(r["rcept_no"], r["effective_trade_date"], r["label"]) for r in rows] == [
        ("1", "2026-04-06", "POSITIVE")
    ]
    assert rows[0]["filing_trade_date"] == "2026-04-03"
    assert rows[0]["session"] == "AFTER_CLOSE"
    assert dropped == {"no_filing_reaction": 1, "no_event_reaction": 1, "time_not_found": 1}
