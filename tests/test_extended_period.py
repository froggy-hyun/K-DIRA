"""6차 로드맵: 확장 평가에 쓰는 연도 범위, 표본 잇기, 가격제한폭 기준."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from scripts.tradable_returns import EPOCH, eligible, limit_of, limit_on
from scripts.walk_forward import merge_earlier, parse_years


def test_parse_years_reads_a_range_or_a_single_year() -> None:
    assert parse_years("2018-2025") == tuple(range(2018, 2026))
    assert parse_years("2011-2017")[0] == 2011
    assert parse_years("2013") == (2013,)
    with pytest.raises(SystemExit):
        parse_years("2017-2011")


def test_merge_earlier_splits_by_filing_date_without_overlap() -> None:
    earlier = [
        {"rcept_no": "20141230000001", "split": "TRAIN"},
        {"rcept_no": "20141231000002", "split": "TRAIN"},
        {"rcept_no": "20150102000003", "split": "TRAIN"},
        {"rcept_no": "20140102000004", "split": "EMBARGO"},
    ]
    current = [
        {"rcept_no": "20150102000003", "split": "TRAIN"},
        {"rcept_no": "20160104000005", "split": "TRAIN"},
    ]
    merged = merge_earlier(earlier, current, "2014-12-31")
    assert [row["rcept_no"] for row in merged] == [
        "20141230000001",
        "20141231000002",
        "20150102000003",
        "20160104000005",
    ]


def test_price_limit_threshold_follows_the_2015_widening() -> None:
    assert limit_on((date(2015, 6, 12) - EPOCH).days) == pytest.approx(0.14)
    assert limit_on((date(2015, 6, 15) - EPOCH).days) == pytest.approx(0.29)


def test_eligible_uses_the_limit_of_each_entry_day() -> None:
    windows = {
        "traded": np.array([True, True, True]),
        "limit_move": np.array([0.148, 0.148, -0.145]),
        "w1": np.zeros(3),
        "limit": np.array([0.14, 0.29, 0.14]),
    }
    usable, counts = eligible(np.array([1, 1, -1]), windows)
    assert usable.tolist() == [False, True, False]
    assert counts["limit_locked"] == 2


def test_limit_of_falls_back_to_the_current_limit() -> None:
    windows = {"limit_move": np.array([0.1, 0.2]), "limit": np.array([np.nan, 0.14])}
    assert limit_of(windows).tolist() == pytest.approx([0.29, 0.14])
    assert limit_of({"limit_move": np.array([0.1])}).tolist() == pytest.approx([0.29])
