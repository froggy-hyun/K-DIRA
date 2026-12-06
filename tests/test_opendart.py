from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import date
from typing import Any
from urllib.parse import parse_qs, urlparse
from urllib.request import Request

import pytest

from kdira import opendart as collector
from scripts.collect_disclosures import _resolve_days


def _page_payload(page_no: int, total_page: int, size: int = 100) -> dict[str, Any]:
    return {
        "status": "000",
        "message": "정상",
        "page_no": page_no,
        "total_page": total_page,
        "list": [
            {
                "rcept_no": f"2025{page_no:04d}{index:06d}",
                "report_nm": f"주요사항보고서 {page_no}-{index}",
                "corp_name": "테스트",
                "corp_code": "00123456",
                "stock_code": "123450",
                "corp_cls": "K",
                "flr_nm": "테스트",
                "rm": "코",
                "rcept_dt": "20250808",
            }
            for index in range(size)
        ],
    }


@pytest.fixture
def dart_requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, list[str]]]:
    monkeypatch.setenv("OPEN_DART_API_KEY", "test-key")
    monkeypatch.setattr("kdira.opendart.time.sleep", lambda _s: None)
    return []


def _install_responses(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[dict[str, list[str]]],
    respond: Callable[[int], dict[str, Any]],
) -> None:
    def fake_json_request(request: Request) -> dict[str, Any]:
        query = parse_qs(urlparse(request.full_url).query)
        seen.append(query)
        return respond(int(query["page_no"][0]))

    monkeypatch.setattr(collector, "_json_request", fake_json_request)


def test_page_cap_is_reported_as_truncation(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(monkeypatch, dart_requests, lambda page: _page_payload(page, 5))

    result = collector.collect_open_dart(
        days=30, pages=2, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert len(dart_requests) == 2
    assert len(result.alerts) == 200
    assert result.status.completed is False
    assert result.status.errors == []
    assert result.status.truncated_windows == ["begin=2025-07-10 end=2025-08-08 pages=2/5"]
    assert result.status.to_dict()["truncated_windows"] == result.status.truncated_windows


def test_all_pages_reaches_provider_end_without_truncation(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(
        monkeypatch,
        dart_requests,
        lambda page: _page_payload(page, 3, size=100 if page < 3 else 40),
    )

    result = collector.collect_open_dart(
        days=30, pages=None, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert [query["page_no"] for query in dart_requests] == [["1"], ["2"], ["3"]]
    assert len(result.alerts) == 240
    assert result.status.completed is True
    assert result.status.truncated_windows == []


def test_last_page_at_configured_limit_is_not_truncation(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(monkeypatch, dart_requests, lambda page: _page_payload(page, 2))

    result = collector.collect_open_dart(
        days=30, pages=2, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert result.status.completed is True
    assert result.status.truncated_windows == []


def test_dart_error_status_in_http_200_is_recorded(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(
        monkeypatch,
        dart_requests,
        lambda _page: {"status": "010", "message": "등록되지 않은 키입니다."},
    )

    result = collector.collect_open_dart(
        days=60, pages=None, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert result.alerts == []
    assert result.status.completed is False
    assert len(result.status.errors) == 2
    assert "status=010" in result.status.errors[0]
    assert result.status.completed_windows == []


def test_quota_status_rotates_to_next_key(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    monkeypatch.setenv("OPEN_DART_API_KEY_2", "second-key")

    def fake_json_request(request: Request) -> dict[str, Any]:
        query = parse_qs(urlparse(request.full_url).query)
        dart_requests.append(query)
        if query["crtfc_key"][0] == "test-key":
            return {"status": "020", "message": "요청 제한을 초과하였습니다."}
        return _page_payload(int(query["page_no"][0]), 1, size=3)

    monkeypatch.setattr(collector, "_json_request", fake_json_request)

    result = collector.collect_open_dart(
        days=60, pages=None, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert result.status.completed is True
    assert result.status.quota_hits == ["key1 after 1"]
    assert result.status.key_request_counts == {"key1": 1, "key2": 2}
    assert len(result.status.completed_windows) == 2
    assert "test-key" not in str(result.status.to_dict())


def test_all_keys_exhausted_stops_and_reports_remaining_windows(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    monkeypatch.setenv("OPEN_DART_API_KEY_2", "second-key")
    _install_responses(
        monkeypatch,
        dart_requests,
        lambda _page: {"status": "020", "message": "요청 제한을 초과하였습니다."},
    )

    result = collector.collect_open_dart(
        days=90, pages=None, end_date=date(2025, 8, 8), sleep_seconds=0
    )

    assert result.status.quota_exhausted is True
    assert len(dart_requests) == 2
    assert len(result.status.errors) == 1
    assert result.status.completed_windows == []


def test_skip_windows_resumes_without_requesting_done_windows(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(monkeypatch, dart_requests, lambda page: _page_payload(page, 1, size=2))

    result = collector.collect_open_dart(
        days=60,
        pages=None,
        end_date=date(2025, 8, 8),
        sleep_seconds=0,
        skip_windows={"2025-07-10..2025-08-08"},
    )

    assert len(dart_requests) == 1
    assert dart_requests[0]["end_de"] == ["20250709"]
    assert result.status.completed_windows == ["2025-06-10..2025-07-09"]


def test_key_pool_reads_numbered_keys_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPEN_DART_API_KEY", "OPEN_DART_API_KEY_2", "OPEN_DART_API_KEY_10"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPEN_DART_API_KEY", "a")
    monkeypatch.setenv("OPEN_DART_API_KEY_10", "c")
    monkeypatch.setenv("OPEN_DART_API_KEY_2", "b")

    assert collector.load_open_dart_keys() == ["a", "b", "c"]


def test_dart_no_data_status_ends_window_quietly(
    monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    _install_responses(
        monkeypatch,
        dart_requests,
        lambda _page: {"status": "013", "message": "조회된 데이타가 없습니다."},
    )

    result = collector.collect_open_dart(
        days=30, pages=None, end_date=date(2025, 1, 1), sleep_seconds=0
    )

    assert result.alerts == []
    assert result.status.completed is True
    assert result.status.errors == []


def test_begin_date_resolves_inclusive_day_count() -> None:
    parser = argparse.ArgumentParser()
    args = argparse.Namespace(
        days=30,
        begin_date=date(2023, 6, 10),
        end_date=date(2023, 7, 9),
    )
    assert _resolve_days(parser, args) == 30

    args.begin_date = None
    assert _resolve_days(parser, args) == 30


def test_begin_date_requires_end_date() -> None:
    parser = argparse.ArgumentParser()
    args = argparse.Namespace(days=30, begin_date=date(2023, 6, 10), end_date=None)
    with pytest.raises(SystemExit):
        _resolve_days(parser, args)


def test_list_fields_are_kept_and_round_trip(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, dart_requests: list[dict[str, list[str]]]
) -> None:
    from kdira.jsonl import write_sharded_jsonl

    _install_responses(monkeypatch, dart_requests, lambda page: _page_payload(page, 1, size=1))
    alert = collector.collect_open_dart(
        days=1, pages=None, end_date=date(2025, 8, 8), sleep_seconds=0
    ).alerts[0]

    assert (alert.corp_code, alert.stock_code, alert.corp_cls) == ("00123456", "123450", "K")
    path = tmp_path / "raw.jsonl"
    write_sharded_jsonl(path, [collector.raw_alert_to_dict(alert)])
    assert collector.read_raw_alerts(path) == [alert]
