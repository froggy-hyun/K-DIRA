"""KRX Open API 일별 매매정보(유가증권·코스닥·코넥스)를 날짜별로 받아 저장한다.

일자별 전 종목 응답에는 그날 거래된 종목이 모두 들어 있으므로 이후 상장폐지된 종목도 남는다.
인증키는 요청 헤더(AUTH_KEY)로 보내고 파일·리포트에는 남기지 않는다.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

KRX_BASE_URL = "https://data-dbg.krx.co.kr/svc/apis/sto"
KRX_MARKET_ENDPOINTS = {
    "KOSPI": "stk_bydd_trd",
    "KOSDAQ": "ksq_bydd_trd",
    "KONEX": "knx_bydd_trd",
}

Fetcher = Callable[[str, str, str], dict[str, Any]]


class KrxAuthorizationError(RuntimeError):
    """인증키가 거부되었거나 해당 API 이용 신청이 되어 있지 않다."""


@dataclass
class KrxCollectionStatus:
    requested: int = 0
    skipped_existing: int = 0
    saved_files: int = 0
    empty_days: int = 0
    failed: list[str] = field(default_factory=list)
    stopped_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "skipped_existing": self.skipped_existing,
            "saved_files": self.saved_files,
            "empty_days": self.empty_days,
            "failed": self.failed,
            "stopped_reason": self.stopped_reason,
            "completed": not self.failed and not self.stopped_reason,
        }


def weekdays(begin: date, end: date) -> list[date]:
    days: list[date] = []
    current = begin
    while current <= end:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def daily_file_path(root: Path, market: str, day: date) -> Path:
    return root / market / str(day.year) / f"{day:%Y%m%d}.json"


def fetch_krx_daily(endpoint: str, bas_dd: str, auth_key: str) -> dict[str, Any]:
    request = Request(  # noqa: S310
        f"{KRX_BASE_URL}/{endpoint}?basDd={bas_dd}",
        headers={"AUTH_KEY": auth_key, "User-Agent": "K-DIRA research"},
    )
    # 공급자 URL은 코드에서 고정한다.
    with urlopen(request, timeout=30) as response:  # noqa: S310  # nosec B310
        return cast(dict[str, Any], json.loads(response.read().decode("utf-8")))


def collect_krx_daily(
    root: Path,
    days: Iterable[date],
    markets: Iterable[str],
    auth_key: str,
    *,
    fetcher: Fetcher = fetch_krx_daily,
    sleep_seconds: float = 0.2,
    max_retries: int = 3,
    max_requests: int | None = None,
) -> KrxCollectionStatus:
    """이미 저장한 날짜는 건너뛰므로 중단 후 같은 명령으로 이어서 받을 수 있다."""
    status = KrxCollectionStatus()
    for day in days:
        for market in markets:
            path = daily_file_path(root, market, day)
            if path.exists():
                status.skipped_existing += 1
                continue
            if max_requests is not None and status.requested >= max_requests:
                status.stopped_reason = f"max_requests={max_requests}"
                return status
            endpoint = KRX_MARKET_ENDPOINTS[market]
            payload = _fetch_with_retry(
                fetcher, endpoint, f"{day:%Y%m%d}", auth_key, status, max_retries
            )
            if payload is None:
                status.failed.append(f"{market}:{day.isoformat()}")
                continue
            rows = payload.get("OutBlock_1")
            if not isinstance(rows, list):
                status.failed.append(f"{market}:{day.isoformat()}:unexpected_payload")
                continue
            if not rows:
                status.empty_days += 1
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            status.saved_files += 1
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
    return status


def _fetch_with_retry(
    fetcher: Fetcher,
    endpoint: str,
    bas_dd: str,
    auth_key: str,
    status: KrxCollectionStatus,
    max_retries: int,
) -> dict[str, Any] | None:
    for attempt in range(max_retries + 1):
        status.requested += 1
        try:
            return fetcher(endpoint, bas_dd, auth_key)
        except HTTPError as error:
            if error.code in {401, 403}:
                raise KrxAuthorizationError(f"KRX API 인증 거부: HTTP {error.code}") from error
            if attempt < max_retries and (error.code == 429 or error.code >= 500):
                time.sleep(2.0 * (2**attempt))
                continue
            return None
        except (TimeoutError, URLError, ConnectionResetError, json.JSONDecodeError):
            if attempt < max_retries:
                time.sleep(2.0 * (2**attempt))
                continue
            return None
    return None


def read_krx_daily(root: Path, market: str) -> Iterable[tuple[str, list[dict[str, Any]]]]:
    """(YYYYMMDD, 행 목록)을 날짜순으로 돌려준다."""
    for path in sorted((root / market).glob("*/*.json")):
        yield path.stem, cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
