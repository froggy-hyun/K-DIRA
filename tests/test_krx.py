from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from kdira import krx


def _fetcher(calls: list[tuple[str, str]]) -> krx.Fetcher:
    def fetch(endpoint: str, bas_dd: str, auth_key: str) -> dict[str, Any]:
        calls.append((endpoint, bas_dd))
        if bas_dd == "20250101":
            return {"OutBlock_1": []}
        return {"OutBlock_1": [{"BAS_DD": bas_dd, "ISU_CD": "005930", "ISU_NM": "삼성전자"}]}

    return fetch


def test_weekdays_skip_weekend() -> None:
    assert krx.weekdays(date(2025, 1, 3), date(2025, 1, 6)) == [date(2025, 1, 3), date(2025, 1, 6)]


def test_collect_saves_files_and_resumes(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    days = [date(2025, 1, 1), date(2025, 1, 2)]

    status = krx.collect_krx_daily(
        tmp_path, days, ["KOSPI"], "k", fetcher=_fetcher(calls), sleep_seconds=0
    )

    assert status.saved_files == 2
    assert status.empty_days == 1
    saved = json.loads((tmp_path / "KOSPI/2025/20250102.json").read_text("utf-8"))
    assert saved[0]["ISU_CD"] == "005930"

    again = krx.collect_krx_daily(
        tmp_path, days, ["KOSPI"], "k", fetcher=_fetcher(calls), sleep_seconds=0
    )
    assert again.skipped_existing == 2
    assert len(calls) == 2


def test_max_requests_stops_with_reason(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    status = krx.collect_krx_daily(
        tmp_path,
        [date(2025, 1, 2), date(2025, 1, 3)],
        ["KOSPI", "KOSDAQ"],
        "k",
        fetcher=_fetcher(calls),
        sleep_seconds=0,
        max_requests=3,
    )
    assert status.stopped_reason == "max_requests=3"
    assert status.to_dict()["completed"] is False
    assert len(calls) == 3


def test_authorization_error_is_raised(tmp_path: Path) -> None:
    from urllib.error import HTTPError

    def denied(endpoint: str, bas_dd: str, auth_key: str) -> dict[str, Any]:
        raise HTTPError("u", 401, "Unauthorized", {}, None)  # type: ignore[arg-type]

    with pytest.raises(krx.KrxAuthorizationError):
        krx.collect_krx_daily(
            tmp_path, [date(2025, 1, 2)], ["KOSPI"], "k", fetcher=denied, sleep_seconds=0
        )
