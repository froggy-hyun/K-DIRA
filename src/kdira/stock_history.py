"""KRX 일별 매매정보로 상장폐지 종목까지 포함한 종목 이력을 만든다.

종목마다 처음·마지막 거래일, 시장 이력, 종목명 이력을 남기고 OpenDART 고유번호를 붙인다.
마지막 거래일이 전체 자료의 마지막 날보다 앞서면 그 사이 상장폐지(또는 이전·합병)된 종목이다.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from defusedxml import ElementTree

from kdira.stock_universe import StockUniverseEntry


@dataclass
class _Builder:
    stock_code: str
    first_date: str
    last_date: str
    names: list[tuple[str, str, str]] = field(default_factory=list)
    markets: list[tuple[str, str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class StockHistoryEntry:
    stock_code: str
    stock_name: str
    market: str
    first_trade_date: str
    last_trade_date: str
    active: bool
    name_history: tuple[tuple[str, str, str], ...]
    market_history: tuple[tuple[str, str, str], ...]
    dart_corp_code: str = ""
    dart_corp_name: str = ""

    def aliases(self) -> tuple[str, ...]:
        names = [name for name, _, _ in self.name_history]
        if self.dart_corp_name:
            names.append(self.dart_corp_name)
        return tuple(dict.fromkeys(n for n in names if n and n != self.stock_name))

    def to_universe_entry(self) -> StockUniverseEntry:
        return StockUniverseEntry(
            stock_code=self.stock_code,
            stock_name=self.stock_name,
            market=self.market,
            dart_corp_code=self.dart_corp_code,
            aliases=self.aliases(),
        )


def build_stock_history(
    daily_rows: Iterable[tuple[str, str, Sequence[dict[str, Any]]]],
    corp_codes: dict[str, tuple[str, str]] | None = None,
) -> list[StockHistoryEntry]:
    """daily_rows: (시장, YYYYMMDD, 그날 행 목록)을 날짜순으로 받는다(시장 순서는 무관)."""
    builders: dict[str, _Builder] = {}
    last_seen_date = ""
    for market, bas_dd, rows in sorted(daily_rows, key=lambda item: (item[1], item[0])):
        day = f"{bas_dd[:4]}-{bas_dd[4:6]}-{bas_dd[6:]}"
        if rows:
            last_seen_date = max(last_seen_date, day)
        for row in rows:
            code = str(row.get("ISU_CD", "")).strip()
            name = str(row.get("ISU_NM", "")).strip()
            if not code:
                continue
            builder = builders.get(code)
            if builder is None:
                builder = _Builder(stock_code=code, first_date=day, last_date=day)
                builders[code] = builder
            builder.last_date = max(builder.last_date, day)
            _extend_period(builder.names, name, day)
            _extend_period(builder.markets, market, day)
    corp_codes = corp_codes or {}
    entries = []
    for code, builder in sorted(builders.items()):
        # 우선주 등은 보통주(끝자리 0) 회사의 고유번호를 쓴다.
        corp_code, corp_name = corp_codes.get(code) or corp_codes.get(code[:5] + "0", ("", ""))
        entries.append(
            StockHistoryEntry(
                stock_code=code,
                stock_name=builder.names[-1][0],
                market=builder.markets[-1][0],
                first_trade_date=builder.first_date,
                last_trade_date=builder.last_date,
                active=builder.last_date == last_seen_date,
                name_history=tuple(builder.names),
                market_history=tuple(builder.markets),
                dart_corp_code=corp_code,
                dart_corp_name=corp_name,
            )
        )
    return entries


def _extend_period(periods: list[tuple[str, str, str]], value: str, day: str) -> None:
    if periods and periods[-1][0] == value:
        periods[-1] = (value, periods[-1][1], day)
    else:
        periods.append((value, day, day))


def load_corp_codes(zip_path: Path) -> dict[str, tuple[str, str]]:
    """OpenDART corpCode.xml 압축 파일에서 종목코드 → (고유번호, 회사명)을 읽는다."""
    with zipfile.ZipFile(io.BytesIO(zip_path.read_bytes())) as archive:
        root = ElementTree.fromstring(archive.read(archive.namelist()[0]))
    mapping: dict[str, tuple[str, str]] = {}
    for item in root.findall("list"):
        stock_code = (item.findtext("stock_code") or "").strip()
        if stock_code:
            mapping[stock_code] = (
                (item.findtext("corp_code") or "").strip(),
                (item.findtext("corp_name") or "").strip(),
            )
    return mapping


HISTORY_FIELDS = (
    "stock_code",
    "stock_name",
    "market",
    "first_trade_date",
    "last_trade_date",
    "active",
    "dart_corp_code",
    "dart_corp_name",
    "name_history",
    "market_history",
)


def write_stock_history(path: Path, entries: Sequence[StockHistoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "stock_code": entry.stock_code,
                    "stock_name": entry.stock_name,
                    "market": entry.market,
                    "first_trade_date": entry.first_trade_date,
                    "last_trade_date": entry.last_trade_date,
                    "active": "Y" if entry.active else "N",
                    "dart_corp_code": entry.dart_corp_code,
                    "dart_corp_name": entry.dart_corp_name,
                    "name_history": _format_periods(entry.name_history),
                    "market_history": _format_periods(entry.market_history),
                }
            )


def load_stock_history(path: Path) -> list[StockHistoryEntry]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            StockHistoryEntry(
                stock_code=row["stock_code"],
                stock_name=row["stock_name"],
                market=row["market"],
                first_trade_date=row["first_trade_date"],
                last_trade_date=row["last_trade_date"],
                active=row["active"] == "Y",
                name_history=_parse_periods(row["name_history"]),
                market_history=_parse_periods(row["market_history"]),
                dart_corp_code=row["dart_corp_code"],
                dart_corp_name=row["dart_corp_name"],
            )
            for row in csv.DictReader(file)
        ]


def _format_periods(periods: Sequence[tuple[str, str, str]]) -> str:
    return "|".join(f"{value}@{start}~{end}" for value, start, end in periods)


def _parse_periods(text: str) -> tuple[tuple[str, str, str], ...]:
    periods = []
    for chunk in text.split("|") if text else []:
        value, span = chunk.rsplit("@", 1)
        start, end = span.split("~")
        periods.append((value, start, end))
    return tuple(periods)
