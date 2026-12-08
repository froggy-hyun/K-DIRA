from __future__ import annotations

from kdira.earnings import ItemValues, growth, parse_earnings, parse_number, turn_state

PRELIMINARY = """연결재무제표 기준 영업(잠정)실적(공정공시)
구분 | 당기실적 | 전기실적 | 전기대비 | 전년동기실적 | 전년동기대비
매출액 | 당해실적 | 59,990 | 61,457 | -1,468 (-2.4%) | 59,370 | 620 (+1.0%)
누계실적 | 121,447 | - | - | 106,302 | 15,145 (+14.2%)
영업이익 | 당해실적 | -544 | 337 | -881 (적자전환) | -777 | 233 (적자축소)
누계실적 | -207 | - | - | -3,643 | 3,436 (적자축소)
당기순이익 | 당해실적 | 1,816 | 814 | 1,002 (123.0%) | 482 | 1,335 (276.9%)"""

ANNUAL = """매출액 또는 손익구조 30%(대규모법인은 15%)이상 변동
2. 매출액 또는 손익구조변동내용(단위: 원) | 당해사업연도 | 직전사업연도 | 증감금액 | 증감비율(%)
- 매출액(재화의 판매 등) | 23,388,721,418 | 27,120,408,716 | -3,731,687,298 | -13.7
- 영업이익 | -72,982,242 | 1,054,575,368 | -1,127,557,610 | 적자전환
- 당기순이익 | △66,820,454 | 685,114,029 | -751,934,483 | 적자전환"""


def test_parse_number_handles_signs_and_blanks() -> None:
    assert parse_number("1,234") == 1234
    assert parse_number("-544") == -544
    assert parse_number("△544") == -544
    assert parse_number("(544)") == -544
    assert parse_number("-") is None
    assert parse_number("적자전환") is None


def test_parse_preliminary_earnings_table() -> None:
    values = parse_earnings(PRELIMINARY)

    assert values["revenue"] == ItemValues(59990, 59370, 61457)
    assert values["operating_income"] == ItemValues(-544, -777, 337)
    assert values["net_income"] == ItemValues(1816, 482, 814)


def test_parse_preliminary_table_with_turn_columns() -> None:
    text = (
        "영업이익 | 당해실적 | -1,517 | 3,754 | - | 적자전환 | -2,819 | 46.2 | -\n"
        "누계실적 | -547 | - | - | - | -385 | -41.9 | -"
    )

    assert parse_earnings(text)["operating_income"] == ItemValues(-1517, -2819, 3754)


def test_parse_annual_change_table() -> None:
    values = parse_earnings(ANNUAL)

    assert values["revenue"] == ItemValues(23388721418, 27120408716)
    assert values["operating_income"] == ItemValues(-72982242, 1054575368)
    assert values["net_income"] == ItemValues(-66820454, 685114029)


def test_growth_and_turn_state() -> None:
    assert growth(150, 100) == 0.5
    assert growth(100, -50) == 3.0
    assert growth(100, 0) is None
    assert growth(10_000, 1) == 5.0
    assert turn_state(10, -5) == "turn_profit"
    assert turn_state(-10, 5) == "turn_loss"
    assert turn_state(-10, -5) == "loss_continue"
    assert turn_state(10, 5) == "profit_continue"
    assert turn_state(None, 5) == "unknown"
