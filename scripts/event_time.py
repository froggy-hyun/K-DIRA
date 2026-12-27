"""공시 접수 시각으로 사건일(t')을 정하고, 사건일 기준 반응 라벨을 붙인다.

장전·장중 공시는 그날, 장 마감 뒤나 휴장일에 나온 공시는 다음 거래일이 사건일이다.
정규장 마감은 2016-08-01에 15:00에서 15:30으로 늦춰졌으므로 그 전 날짜는 30분 앞당겨 본다.
시각은 scripts/collect_disclosure_times.py로 모은 DART 최근공시 화면의 시:분이다.
설계는 docs/ROADMAP3.md 5·6단계에 있다.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_feasibility import PricePanel, reaction_label

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMES = PROJECT_ROOT / "data/raw/dart_times"
MARKET_OPEN = time(9, 0)
MARKET_CLOSE = time(15, 30)
# 민감도: 종가 단일가 매매가 시작하는 15:20 이후를 장후로 본다.
EARLY_CLOSE = time(15, 20)
# 이 날부터 정규장 마감이 15:00에서 15:30으로 30분 늦춰졌다(종가 단일가는 14:50에서 15:20으로).
CLOSE_EXTENDED_FROM = date(2016, 8, 1)
CLOSE_EXTENSION = timedelta(minutes=30)


def load_times(root: Path) -> dict[str, tuple[str, str]]:
    """접수번호 → (화면 날짜, 시각). 접수일 이하인 화면 가운데 가장 이른 것."""
    best: dict[str, tuple[str, str]] = {}
    for path in sorted(root.glob("*/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["listed"] > row["rcept_dt"]:
                continue
            candidate = (row["listed"], row["time"])
            if row["rcept_no"] not in best or candidate < best[row["rcept_no"]]:
                best[row["rcept_no"]] = candidate
    return best


def trading_calendar(panel: PricePanel) -> list[date]:
    return [date(1970, 1, 1) + timedelta(days=int(day)) for day in np.unique(panel.days)]


def close_on(day: date, close: time) -> time:
    """그 날짜에 적용되는 마감 시각. close는 2016-08-01 이후 기준으로 준다."""
    if day >= CLOSE_EXTENDED_FROM:
        return close
    return (datetime.combine(day, close) - CLOSE_EXTENSION).time()


def corrected_date(listed: str, clock: str, close: time, trading: list[date]) -> tuple[str, str]:
    """시각 구분과 사건일. 장전·장중은 그날, 장후·휴장일은 다음 거래일.

    close는 2016-08-01 이후 기준 마감 시각이고, 그 전 날짜에는 30분 이른 시각을 쓴다.
    """
    day = date.fromisoformat(listed)
    moment = time.fromisoformat(clock)
    position = bisect_right(trading, day)
    is_trading = position > 0 and trading[position - 1] == day
    if not is_trading:
        session = "NON_TRADING"
    elif moment < MARKET_OPEN:
        session = "PRE_MARKET"
    elif moment <= close_on(day, close):
        session = "REGULAR"
    else:
        session = "AFTER_CLOSE"
    if session in {"PRE_MARKET", "REGULAR"}:
        return session, listed
    return session, trading[position].isoformat() if position < len(trading) else ""


def attach_event_reactions(
    events: list[dict[str, Any]],
    prices: PricePanel,
    times: dict[str, tuple[str, str]],
    close: time = MARKET_CLOSE,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """사건일 기준 반응과 라벨을 붙인 행, 빠진 건수.

    effective_trade_date를 사건일로 바꾸고 접수일 기준 값은 filing_trade_date에 남긴다.
    반응 값과 함께 메타 특징(직전 초과수익 등)도 사건일 기준이 된다.
    표본은 접수일 기준 실험 표본 그대로 두므로, 접수일 기준 반응이 없는 공시는 넣지 않는다.
    events의 각 행에는 rcept_no가 있어야 한다.
    """
    trading = trading_calendar(prices)
    rows = []
    dropped: Counter[str] = Counter()
    for event in events:
        if prices.event(event["stock_code"], event["effective_trade_date"]) is None:
            dropped["no_filing_reaction"] += 1
            continue
        found = times.get(event["rcept_no"])
        if found is None:
            dropped["time_not_found"] += 1
            continue
        session, event_date = corrected_date(*found, close, trading)
        reaction = prices.event(event["stock_code"], event_date) if event_date else None
        if reaction is None:
            dropped["no_event_reaction"] += 1
            continue
        rows.append(
            event
            | reaction
            | {
                "label": reaction_label(reaction["scar"]),
                "filing_trade_date": event["effective_trade_date"],
                "effective_trade_date": event_date,
                "session": session,
                "clock": found[1],
                "listed": found[0],
            }
        )
    return rows, dict(dropped)
