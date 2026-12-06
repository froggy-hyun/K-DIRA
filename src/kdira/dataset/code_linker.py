"""OpenDART 종목코드와 종목 이력으로 공시의 대표 종목을 정한다.

공시 목록 API는 공시 대상 회사의 종목코드를 주고, 상장폐지된 회사도 종목코드가 남아 있다.
그래서 회사명 대조 없이 종목코드로 대표 종목(PRIMARY)을 정하고, 공시일에 그 종목이
거래되고 있었는지만 종목 이력으로 확인한다. 회사명 대조는 본문에 언급된 다른 종목(RELATED)에만 쓴다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from kdira.dataset.schema import DocumentEntity
from kdira.stock_history import StockHistoryEntry

CODE_LINK_METHOD = "DART_STOCK_CODE"
CODE_LINK_CONFIDENCE = 0.99
# 제목 맨 앞 회사명은 공시 대상 회사 자신이라 관련 종목으로 쓰지 않는다.
_PREFIX_METHOD = "DART_CORPORATE_PREFIX"


@dataclass(frozen=True)
class CodeLinkResult:
    entity: DocumentEntity | None
    status: str


class StockCodeLinker:
    def __init__(self, history: Sequence[StockHistoryEntry]) -> None:
        self._by_code = {entry.stock_code: entry for entry in history}

    def trading_on(self, stock_code: str, day: str) -> bool:
        entry = self._by_code.get(stock_code)
        return entry is not None and entry.first_trade_date <= day <= entry.last_trade_date

    def link(self, *, document_id: str, stock_code: str, day: str) -> CodeLinkResult:
        """day: 공시 접수일(YYYY-MM-DD). status는 연결 결과 집계용이다."""
        if not stock_code:
            return CodeLinkResult(None, "no_stock_code")
        entry = self._by_code.get(stock_code)
        if entry is None:
            return CodeLinkResult(None, "stock_code_not_in_history")
        if day < entry.first_trade_date:
            return CodeLinkResult(None, "before_first_trade")
        if day > entry.last_trade_date:
            return CodeLinkResult(None, "after_last_trade")
        return CodeLinkResult(
            DocumentEntity(
                document_id=document_id,
                stock_code=stock_code,
                stock_name=_value_on(entry.name_history, day) or entry.stock_name,
                market=_value_on(entry.market_history, day) or entry.market,
                relation="PRIMARY",
                confidence=CODE_LINK_CONFIDENCE,
                evidence=(stock_code,),
                mapping_method=CODE_LINK_METHOD,
            ),
            "linked",
        )


def link_disclosure(
    code_linker: StockCodeLinker,
    *,
    document_id: str,
    stock_code: str,
    day: str,
    name_links: Iterable[DocumentEntity],
) -> tuple[list[DocumentEntity], str]:
    """종목코드로 대표 종목을 정한다.

    회사명 대조 결과는 그날 거래되던 다른 종목만 관련 종목으로 남긴다.
    """
    result = code_linker.link(document_id=document_id, stock_code=stock_code, day=day)
    entities = [result.entity] if result.entity is not None else []
    primary_code = result.entity.stock_code if result.entity is not None else ""
    entities.extend(
        replace(link, relation="RELATED")
        for link in name_links
        if link.stock_code != primary_code
        and link.mapping_method != _PREFIX_METHOD
        and code_linker.trading_on(link.stock_code, day)
    )
    return entities, result.status


def _value_on(periods: Sequence[tuple[str, str, str]], day: str) -> str:
    """day가 속한 기간의 값. 기간 사이(거래가 없던 날)면 그 직전 기간 값을 쓴다."""
    current = ""
    for value, start, _end in periods:
        if start > day:
            break
        current = value
    return current or (periods[0][0] if periods else "")
