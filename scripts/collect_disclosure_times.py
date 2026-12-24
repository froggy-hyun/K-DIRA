"""DART 최근공시 화면에서 공시별 접수 시각을 모은다.

OpenDART 목록 API는 접수일만 준다. DART 누리집의 날짜별 최근공시 화면
(/dsac001/search.ax)은 공시마다 시:분을 보여 주므로 접수번호와 짝지어 저장한다.

    uv run python -m scripts.collect_disclosure_times --start 2025-12-26 --end 2026-12-04

- 하루치를 다 받은 뒤에만 파일을 쓴다. 이미 있는 날짜는 건너뛴다.
- 한 번에 하나만 돌린다. 2026-12-24에 3개를 동시에 돌리자 DART가 이 IP의 연결을 끊었다.
- 연결이 끊기면 길게 쉬고 몇 번만 다시 시도한 뒤 멈춘다. 차단된 상태에서 계속 두드리지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

URL = "https://dart.fss.or.kr/dsac001/search.ax"
DEFAULT_OUT = Path("data/raw/dart_times")
ROW = re.compile(
    r"<tr>\s*<td>\s*(\d{2}:\d{2})\s*</td>.*?rcpNo=(\d{14}).*?<td>(\d{4})\.(\d{2})\.(\d{2})</td>",
    re.S,
)
PAGE_INFO = re.compile(r"\[(\d+)/(\d+)\] \[총 ([\d,]+)건\]")
EMPTY = "검색된 자료가 없습니다"


def fetch(day: date, page: int, retries: int = 3) -> str:
    body = urllib.parse.urlencode(
        {
            "currentPage": page,
            "maxResults": "",
            "maxLinks": "",
            "sort": "",
            "series": "",
            "pageGrouping": "",
            "mdayCnt": "0",
            "selectDate": day.strftime("%Y.%m.%d"),
            "textCrpCik": "",
        }
    ).encode()
    request = urllib.request.Request(  # noqa: S310  # 고정된 https 주소
        URL, data=body, headers={"User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                return str(response.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == retries:
                break
            wait = 300 * (attempt + 1)
            print(f"  {day} {page}쪽 오류({error}); {wait}초 뒤 다시 시도", flush=True)
            time.sleep(wait)
    raise SystemExit(
        f"{day} {page}쪽을 받지 못해 멈춥니다. 차단됐을 수 있으니 나중에 다시 실행하세요."
    )


def parse(html: str) -> list[dict[str, str]]:
    return [
        {"rcept_no": number, "time": clock, "rcept_dt": f"{year}-{month}-{day}"}
        for clock, number, year, month, day in ROW.findall(html)
    ]


def collect_day(day: date, delay: float) -> tuple[list[dict[str, str]], int]:
    html = fetch(day, 1)
    info = PAGE_INFO.search(html)
    if info is None:
        if EMPTY in html or "rcpNo=" not in html:
            return [], 0
        raise RuntimeError(f"{day}: 쪽 정보를 읽지 못했습니다")
    pages, total = int(info.group(2)), int(info.group(3).replace(",", ""))
    rows = parse(html)
    for page in range(2, pages + 1):
        time.sleep(delay)
        rows.extend(parse(fetch(day, page)))
    return rows, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="이 날짜까지 포함")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--delay", type=float, default=2.0, help="요청 사이 쉬는 시간(초)")
    args = parser.parse_args()

    day = args.start
    while day <= args.end:
        path = args.out / f"{day.year}" / f"{day.isoformat()}.jsonl"
        if not path.exists():
            rows, total = collect_day(day, args.delay)
            # 받는 도중 새 공시가 올라오면 쪽이 밀려 같은 공시가 두 번 잡힐 수 있다.
            unique = {row["rcept_no"]: row for row in rows}
            if len(unique) < total * 0.98:
                raise RuntimeError(f"{day}: {total}건 중 {len(unique)}건만 읽었습니다")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for row in unique.values():
                    handle.write(json.dumps(row | {"listed": day.isoformat()}) + "\n")
            temporary.replace(path)
            print(f"{day} {len(unique)}/{total}건", flush=True)
            time.sleep(args.delay)
        day += timedelta(days=1)


if __name__ == "__main__":
    main()
