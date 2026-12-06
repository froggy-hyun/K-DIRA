from __future__ import annotations

from pathlib import Path

from kdira.stock_history import build_stock_history, load_stock_history, write_stock_history


def _row(code: str, name: str) -> dict[str, str]:
    return {"ISU_CD": code, "ISU_NM": name}


def _days() -> list[tuple[str, str, list[dict[str, str]]]]:
    return [
        ("KOSDAQ", "20150105", [_row("000001", "옛이름"), _row("000002", "폐지회사")]),
        ("KOSPI", "20150105", []),
        ("KOSDAQ", "20150106", [_row("000001", "새이름"), _row("000002", "폐지회사")]),
        ("KOSDAQ", "20150107", []),
        ("KOSPI", "20150107", [_row("000001", "새이름")]),
    ]


def test_history_tracks_names_markets_and_delisting() -> None:
    entries = {
        e.stock_code: e
        for e in build_stock_history(_days(), {"000002": ("00999999", "폐지회사(주)")})
    }

    moved = entries["000001"]
    assert moved.stock_name == "새이름"
    assert moved.market == "KOSPI"
    assert moved.active is True
    assert moved.name_history == (
        ("옛이름", "2015-01-05", "2015-01-05"),
        ("새이름", "2015-01-06", "2015-01-07"),
    )
    assert moved.to_universe_entry().aliases == ("옛이름",)

    gone = entries["000002"]
    assert gone.active is False
    assert gone.last_trade_date == "2015-01-06"
    assert gone.dart_corp_code == "00999999"
    assert gone.to_universe_entry().aliases == ("폐지회사(주)",)


def test_preferred_share_uses_common_share_corp_code() -> None:
    days = [("KOSPI", "20150105", [_row("005935", "삼성전자우")])]
    entry = build_stock_history(days, {"005930": ("00126380", "삼성전자")})[0]
    assert entry.dart_corp_code == "00126380"


def test_history_csv_round_trip(tmp_path: Path) -> None:
    entries = build_stock_history(_days())
    path = tmp_path / "history.csv"
    write_stock_history(path, entries)
    assert load_stock_history(path) == entries
