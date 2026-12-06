from __future__ import annotations

from kdira.dataset.code_linker import StockCodeLinker, link_disclosure
from kdira.dataset.schema import DocumentEntity
from kdira.stock_history import StockHistoryEntry


def _history() -> list[StockHistoryEntry]:
    return [
        StockHistoryEntry(
            stock_code="000010",
            stock_name="새이름",
            market="KOSPI",
            first_trade_date="2015-01-02",
            last_trade_date="2018-06-29",
            active=False,
            name_history=(
                ("옛이름", "2015-01-02", "2016-12-30"),
                ("새이름", "2017-01-02", "2018-06-29"),
            ),
            market_history=(
                ("KOSDAQ", "2015-01-02", "2016-05-31"),
                ("KOSPI", "2016-06-01", "2018-06-29"),
            ),
            dart_corp_code="00000010",
        ),
        StockHistoryEntry(
            stock_code="000020",
            stock_name="다른회사",
            market="KOSDAQ",
            first_trade_date="2015-01-02",
            last_trade_date="2026-12-04",
            active=True,
            name_history=(("다른회사", "2015-01-02", "2026-12-04"),),
            market_history=(("KOSDAQ", "2015-01-02", "2026-12-04"),),
        ),
    ]


def _name_link(code: str, method: str = "EXACT_CONTEXT") -> DocumentEntity:
    return DocumentEntity(
        document_id="d1",
        stock_code=code,
        stock_name=code,
        market="KOSPI",
        relation="PRIMARY",
        confidence=0.72,
        mapping_method=method,
    )


def test_code_link_uses_name_and_market_on_publication_day() -> None:
    linker = StockCodeLinker(_history())

    result = linker.link(document_id="d1", stock_code="000010", day="2016-01-04")

    assert result.status == "linked"
    assert result.entity is not None
    assert (result.entity.stock_name, result.entity.market) == ("옛이름", "KOSDAQ")
    assert result.entity.relation == "PRIMARY"
    assert result.entity.mapping_method == "DART_STOCK_CODE"


def test_code_link_keeps_delisted_stock_until_last_trade_day() -> None:
    linker = StockCodeLinker(_history())

    assert linker.link(document_id="d", stock_code="000010", day="2018-06-29").status == "linked"
    assert linker.link(document_id="d", stock_code="000010", day="2018-07-02").status == (
        "after_last_trade"
    )
    assert linker.link(document_id="d", stock_code="000010", day="2014-12-31").status == (
        "before_first_trade"
    )
    assert linker.link(document_id="d", stock_code="999990", day="2016-01-04").status == (
        "stock_code_not_in_history"
    )
    assert linker.link(document_id="d", stock_code="", day="2016-01-04").status == "no_stock_code"


def test_name_links_become_related_except_primary_prefix_and_untraded() -> None:
    linker = StockCodeLinker(_history())

    entities, status = link_disclosure(
        linker,
        document_id="d1",
        stock_code="000010",
        day="2019-01-02",
        name_links=[
            _name_link("000010"),
            _name_link("000020"),
            _name_link("000020", method="DART_CORPORATE_PREFIX"),
        ],
    )

    # 2019년에는 000010이 이미 상장폐지되어 대표 종목이 없고, 다른회사만 관련 종목으로 남는다.
    assert status == "after_last_trade"
    assert [(row.stock_code, row.relation) for row in entities] == [("000020", "RELATED")]


def test_name_link_never_becomes_primary_when_code_link_exists() -> None:
    linker = StockCodeLinker(_history())

    entities, _ = link_disclosure(
        linker,
        document_id="d1",
        stock_code="000020",
        day="2016-01-04",
        name_links=[_name_link("000010"), _name_link("000020")],
    )

    assert [(row.stock_code, row.relation) for row in entities] == [
        ("000020", "PRIMARY"),
        ("000010", "RELATED"),
    ]
