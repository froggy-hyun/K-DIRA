"""실적 공시 본문(markup_to_text 결과)의 표에서 매출액·영업이익·순이익 숫자를 뽑는다.

두 서식을 다룬다.
- 영업(잠정)실적: "영업이익 | 당해실적 | 당기 | 전기 | 전기대비 | 전년동기 | 전년동기대비"
- 매출액또는손익구조30%이상변동: "- 영업이익 | 당해사업연도 | 직전사업연도 | 증감금액 | 증감비율"
비교 기준(전년 동기, 직전 사업연도)은 모두 1년 전 값이므로 prior로 통일한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ITEMS = {
    "revenue": ("매출액",),
    "operating_income": ("영업이익",),
    "net_income": ("당기순이익",),
}
_NUMBER = re.compile(r"^\(?([△▲-]?)\s*([\d,]+(?:\.\d+)?)\)?$")


@dataclass(frozen=True)
class ItemValues:
    current: float | None
    prior: float | None
    previous_quarter: float | None = None


def parse_number(cell: str) -> float | None:
    """'1,234', '-544', '△544', '(544)'를 숫자로. 빈칸·'-'는 None."""
    text = cell.strip().replace(" ", "")
    if not text or text in {"-", "－"}:
        return None
    match = _NUMBER.match(text)
    if match is None:
        return None
    value = float(match.group(2).replace(",", ""))
    negative = bool(match.group(1)) or (text.startswith("(") and text.endswith(")"))
    return -value if negative else value


def _item_of(label: str) -> str | None:
    cleaned = label.strip().lstrip("-").strip()
    for item, names in ITEMS.items():
        if any(cleaned.startswith(name) for name in names):
            return item
    return None


def parse_earnings(text: str) -> dict[str, ItemValues]:
    """찾은 항목만 돌려준다. 같은 항목이 여러 번 나오면 처음 것(당해 기간)을 쓴다."""
    found: dict[str, ItemValues] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 3:
            continue
        item = _item_of(cells[0])
        if item is None or item in found:
            continue
        if cells[1].startswith("당해실적") and len(cells) >= 6:
            # 잠정실적 표: 당기, 전기, 전기대비, 전년동기.
            # 2025년 무렵부터는 전기대비 뒤에 흑자적자전환여부 열이 붙어 전년동기가 한 칸 밀린다.
            prior_index = 6 if len(cells) >= 9 else 5
            found[item] = ItemValues(
                current=parse_number(cells[2]),
                prior=parse_number(cells[prior_index]),
                previous_quarter=parse_number(cells[3]),
            )
        elif "당해실적" not in cells[1] and "누계" not in cells[1] and len(cells) >= 3:
            # 손익구조 변동 표: 당해사업연도, 직전사업연도
            current, prior = parse_number(cells[1]), parse_number(cells[2])
            if current is not None or prior is not None:
                found[item] = ItemValues(current=current, prior=prior)
    return found


def growth(current: float | None, prior: float | None, cap: float = 5.0) -> float | None:
    """(당기 − 비교값) / |비교값|, ±cap으로 자른다. 비교값이 0이거나 없으면 None."""
    if current is None or prior is None or prior == 0:
        return None
    return max(-cap, min(cap, (current - prior) / abs(prior)))


def turn_state(current: float | None, prior: float | None) -> str:
    """흑자전환 / 적자전환 / 적자지속 / 흑자지속 / unknown."""
    if current is None or prior is None:
        return "unknown"
    if prior <= 0 < current:
        return "turn_profit"
    if prior > 0 >= current:
        return "turn_loss"
    if prior <= 0 and current <= 0:
        return "loss_continue"
    return "profit_continue"
