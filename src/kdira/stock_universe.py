"""국내 상장 종목 목록(KIS 종목 마스터 + OpenDART 고유번호)을 내려받고 읽는다."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from defusedxml import ElementTree

STOCK_UNIVERSE_SCHEMA_VERSION = "korea-stock-universe/v1"
KIS_STOCK_MASTER_SOURCES = (
    (
        "KOSPI",
        "https://new.real.download.dws.co.kr/common/master/kospi_code.mst.zip",
        "kospi_code.mst",
        228,
    ),
    (
        "KOSDAQ",
        "https://new.real.download.dws.co.kr/common/master/kosdaq_code.mst.zip",
        "kosdaq_code.mst",
        222,
    ),
    (
        "KONEX",
        "https://new.real.download.dws.co.kr/common/master/konex_code.mst.zip",
        "konex_code.mst",
        184,
    ),
)


@dataclass(frozen=True)
class StockUniverseEntry:
    stock_code: str
    stock_name: str
    stock_name_en: str = ""
    market: str = ""
    dart_corp_code: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def terms(self) -> tuple[str, ...]:
        values = [
            self.stock_code,
            self.stock_name,
            self.stock_name_en,
            *self.aliases,
        ]
        return tuple(value for value in values if value)


def fetch_open_dart_stock_universe(api_key: str) -> list[StockUniverseEntry]:
    params = urlencode({"crtfc_key": api_key})
    request = Request(
        f"https://opendart.fss.or.kr/api/corpCode.xml?{params}",
        headers={"User-Agent": "K-DIRA stock universe sync"},
    )
    with urlopen(request, timeout=30) as response:  # noqa: S310  # nosec B310
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        xml_name = archive.namelist()[0]
        root = ElementTree.fromstring(archive.read(xml_name))

    entries: dict[str, StockUniverseEntry] = {}
    for item in root.findall("list"):
        stock_code = (item.findtext("stock_code") or "").strip()
        stock_name = (item.findtext("corp_name") or "").strip()
        dart_corp_code = (item.findtext("corp_code") or "").strip()
        if not stock_code or not stock_name:
            continue
        entries[stock_code] = StockUniverseEntry(
            stock_code=stock_code,
            stock_name=stock_name,
            dart_corp_code=dart_corp_code,
        )
    return sorted(entries.values(), key=lambda stock: stock.stock_code)


def fetch_kis_stock_universe() -> list[StockUniverseEntry]:
    entries: dict[str, StockUniverseEntry] = {}
    for market, url, entry_name, tail_width in KIS_STOCK_MASTER_SOURCES:
        request = Request(  # noqa: S310  # nosec B310
            url,
            headers={"User-Agent": "K-DIRA KIS stock master sync"},
        )
        with urlopen(request, timeout=30) as response:  # noqa: S310  # nosec B310
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            content = archive.read(entry_name).decode("cp949")
        for entry in parse_kis_stock_master(content, market=market, tail_width=tail_width):
            entries[entry.stock_code] = entry
    return sorted(entries.values(), key=lambda stock: stock.stock_code)


def parse_kis_stock_master(
    content: str,
    *,
    market: str,
    tail_width: int,
) -> list[StockUniverseEntry]:
    entries: list[StockUniverseEntry] = []
    for line in content.splitlines():
        if len(line) <= tail_width + 21:
            continue
        head = line[:-tail_width]
        tail = line[-tail_width:]
        stock_code = head[:9].strip()
        isin_code = head[9:21].strip()
        stock_name = head[21:].strip()
        if (
            not re.fullmatch(r"\d{6}", stock_code)
            or not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{10}", isin_code)
            or not stock_name
            or not tail.lstrip().startswith("ST")
        ):
            continue
        entries.append(
            StockUniverseEntry(
                stock_code=stock_code,
                stock_name=stock_name,
                market=market,
            )
        )
    return entries


def merge_stock_universe_metadata(
    active_stocks: Sequence[StockUniverseEntry],
    metadata_sources: Sequence[Sequence[StockUniverseEntry]],
) -> list[StockUniverseEntry]:
    metadata_by_code: dict[str, StockUniverseEntry] = {}
    for source in metadata_sources:
        for entry in source:
            previous = metadata_by_code.get(entry.stock_code)
            if previous is None or entry.dart_corp_code:
                metadata_by_code[entry.stock_code] = entry

    merged: list[StockUniverseEntry] = []
    for active in active_stocks:
        metadata = metadata_by_code.get(active.stock_code)
        aliases = list(metadata.aliases if metadata else ())
        if metadata and metadata.stock_name != active.stock_name:
            aliases.append(metadata.stock_name)
        merged.append(
            StockUniverseEntry(
                stock_code=active.stock_code,
                stock_name=active.stock_name,
                stock_name_en=metadata.stock_name_en if metadata else "",
                market=active.market,
                dart_corp_code=metadata.dart_corp_code if metadata else "",
                aliases=tuple(dict.fromkeys(alias for alias in aliases if alias)),
            )
        )
    return merged


def load_stock_universe(path: Path) -> list[StockUniverseEntry]:
    if not path.exists():
        return []
    entries: list[StockUniverseEntry] = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            aliases = tuple(
                alias.strip() for alias in row.get("aliases", "").split("|") if alias.strip()
            )
            entries.append(
                StockUniverseEntry(
                    stock_code=row["stock_code"].strip(),
                    stock_name=row["stock_name"].strip(),
                    stock_name_en=row.get("stock_name_en", "").strip(),
                    market=row.get("market", "").strip(),
                    dart_corp_code=row.get("dart_corp_code", "").strip(),
                    aliases=aliases,
                )
            )
    return entries


def write_stock_universe(path: Path, entries: Sequence[StockUniverseEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "stock_code",
                "stock_name",
                "stock_name_en",
                "market",
                "dart_corp_code",
                "aliases",
            ],
        )
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "stock_code": entry.stock_code,
                    "stock_name": entry.stock_name,
                    "stock_name_en": entry.stock_name_en,
                    "market": entry.market,
                    "dart_corp_code": entry.dart_corp_code,
                    "aliases": "|".join(entry.aliases),
                }
            )


def write_json_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
