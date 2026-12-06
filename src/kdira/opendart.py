"""OpenDART 공시검색(list.json) API로 공시 목록을 수집한다.

OpenDART는 한도 초과·키 오류도 HTTP 200과 status 코드로 반환하므로 status를 반드시 검사한다.
공시 목록은 접수일(rcept_dt)만 제공하고 접수 시각은 제공하지 않는다.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from hashlib import sha256
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from kdira.jsonl import resolve_jsonl_paths

OPEN_DART_PROVIDER = "open-dart"
OPEN_DART_STATUS_OK = "000"
OPEN_DART_STATUS_NO_DATA = "013"
OPEN_DART_STATUS_QUOTA = "020"


@dataclass(frozen=True)
class RawDisclosure:
    """OpenDART 공시 목록 한 행. JSONL 필드와 content_hash 정의는 수집 원천과 호환된다."""

    source_type: str
    title: str
    snippet: str
    original_url: str
    published_at: str
    provider: str
    # 목록 API가 주는 공시 대상 회사 정보. 예전 수집분에는 없어 빈 문자열이다.
    corp_code: str = ""
    stock_code: str = ""
    corp_cls: str = ""
    filer_name: str = ""
    remark: str = ""

    @property
    def text(self) -> str:
        return normalize_text(f"{self.title} {self.snippet}")

    @property
    def content_hash(self) -> str:
        return sha256(f"{self.source_type}:{self.title}:{self.original_url}".encode()).hexdigest()


def normalize_text(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", without_tags).strip()


@dataclass
class ProviderCollectionStatus:
    provider: str
    attempted_requests: int = 0
    successful_requests: int = 0
    rate_limited_requests: int = 0
    failed_requests: int = 0
    collected_count: int = 0
    completed: bool = True
    errors: list[str] = field(default_factory=list)
    truncated_windows: list[str] = field(default_factory=list)
    completed_windows: list[str] = field(default_factory=list)
    key_request_counts: dict[str, int] = field(default_factory=dict)
    quota_hits: list[str] = field(default_factory=list)
    quota_exhausted: bool = False

    def record_error(self, message: str) -> None:
        self.completed = False
        self.errors.append(message)

    def record_truncation(self, message: str) -> None:
        # 설정한 페이지 상한에서 멈춘 기간은 부분 수집이므로 완료로 보고하지 않는다.
        self.completed = False
        self.truncated_windows.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "attempted_requests": self.attempted_requests,
            "successful_requests": self.successful_requests,
            "rate_limited_requests": self.rate_limited_requests,
            "failed_requests": self.failed_requests,
            "collected_count": self.collected_count,
            "completed": self.completed,
            "errors": self.errors,
            "truncated_windows": self.truncated_windows,
            "completed_windows": self.completed_windows,
            "key_request_counts": self.key_request_counts,
            "quota_hits": self.quota_hits,
            "quota_exhausted": self.quota_exhausted,
        }


@dataclass(frozen=True)
class RawCollectionResult:
    alerts: list[RawDisclosure]
    status: ProviderCollectionStatus


class ProviderCredentialError(RuntimeError):
    pass


class OpenDartKeyPool:
    """여러 OpenDART 인증키를 순서대로 쓰고, 한도 초과(020)를 받은 키는 그날 다시 쓰지 않는다.

    보고서에는 키 값 대신 1부터 시작하는 키 번호만 남긴다.
    """

    def __init__(self, keys: Sequence[str]) -> None:
        unique = list(dict.fromkeys(key for key in keys if key))
        if not unique:
            raise ProviderCredentialError("OpenDART 인증키가 없다.")
        self._keys = unique
        self._index = 0
        self._exhausted: set[int] = set()

    @property
    def size(self) -> int:
        return len(self._keys)

    @property
    def available(self) -> bool:
        return len(self._exhausted) < len(self._keys)

    @property
    def label(self) -> str:
        return f"key{self._index + 1}"

    def current(self) -> str:
        return self._keys[self._index]

    def mark_exhausted(self) -> None:
        self._exhausted.add(self._index)
        for offset in range(1, len(self._keys) + 1):
            candidate = (self._index + offset) % len(self._keys)
            if candidate not in self._exhausted:
                self._index = candidate
                return


def load_open_dart_keys() -> list[str]:
    """OPEN_DART_API_KEY, OPEN_DART_API_KEY_2, OPEN_DART_API_KEY_3 ... 순서로 읽는다."""
    keys = [os.environ.get("OPEN_DART_API_KEY", "")]
    numbered = sorted(
        (int(name.rsplit("_", 1)[1]), value)
        for name, value in os.environ.items()
        if re.fullmatch(r"OPEN_DART_API_KEY_\d+", name)
    )
    keys.extend(value for _, value in numbered)
    return list(dict.fromkeys(key.strip() for key in keys if key.strip()))


def load_local_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def collect_open_dart(
    days: int = 30,
    pages: int | None = 3,
    end_date: date | None = None,
    window_days: int = 30,
    sleep_seconds: float = 0.1,
    key_pool: OpenDartKeyPool | None = None,
    skip_windows: Collection[str] = (),
) -> RawCollectionResult:
    """기간을 window_days 단위로 나눠 최신 기간부터 수집한다.

    모든 키가 한도에 걸리면 남은 기간은 건너뛰고 status.quota_exhausted를 켠다.
    완료한 기간은 status.completed_windows에 남으므로 skip_windows로 넘겨 이어서 받을 수 있다.
    """
    pool = key_pool or OpenDartKeyPool(load_open_dart_keys())
    effective_end_date = end_date or date.today()
    collected: dict[str, RawDisclosure] = {}
    status = ProviderCollectionStatus(provider=OPEN_DART_PROVIDER)

    if days < 1 or window_days < 1:
        raise ValueError("days and window_days must be positive")
    if pages is not None and pages < 1:
        raise ValueError("pages must be positive or None")

    for offset in range(0, days, window_days):
        window_end = effective_end_date - timedelta(days=offset)
        span_days = min(window_days, days - offset)
        window_begin = window_end - timedelta(days=span_days - 1)
        window_name = f"{window_begin.isoformat()}..{window_end.isoformat()}"
        if window_name in skip_windows:
            continue
        if not pool.available:
            break
        page_no = 1
        window_ok = True
        while True:
            params = urlencode(
                {
                    "crtfc_key": pool.current(),
                    "bgn_de": window_begin.strftime("%Y%m%d"),
                    "end_de": window_end.strftime("%Y%m%d"),
                    "page_no": page_no,
                    "page_count": 100,
                }
            )
            label = pool.label
            status.key_request_counts[label] = status.key_request_counts.get(label, 0) + 1
            request = Request(f"https://opendart.fss.or.kr/api/list.json?{params}")
            payload = _json_request_with_retry(
                request,
                status=status,
                max_retries=2,
                base_sleep_seconds=sleep_seconds,
            )
            if payload is None:
                status.record_error(
                    f"dart window stopped: begin={window_begin} end={window_end} page={page_no}"
                )
                window_ok = False
                break
            dart_status = str(payload.get("status", OPEN_DART_STATUS_OK))
            if dart_status == OPEN_DART_STATUS_NO_DATA:
                break
            if dart_status == OPEN_DART_STATUS_QUOTA:
                status.quota_hits.append(f"{label} after {status.key_request_counts[label]}")
                pool.mark_exhausted()
                if pool.available:
                    continue
                status.quota_exhausted = True
                status.record_error(
                    f"dart all keys exhausted: begin={window_begin} end={window_end} "
                    f"page={page_no} status={dart_status}"
                )
                window_ok = False
                break
            if dart_status != OPEN_DART_STATUS_OK:
                # OpenDART는 한도 초과·키 오류도 HTTP 200과 status 코드로 반환한다.
                status.record_error(
                    f"dart window stopped: begin={window_begin} end={window_end} "
                    f"page={page_no} status={dart_status} "
                    f"message={normalize_text(str(payload.get('message', '')))}"
                )
                window_ok = False
                break
            items = payload.get("list", [])
            for item in items:
                receipt_number = str(item.get("rcept_no", ""))
                report_name = normalize_text(str(item.get("report_nm", "")))
                corp_name = normalize_text(str(item.get("corp_name", "")))
                if not receipt_number or not report_name:
                    continue
                alert = RawDisclosure(
                    source_type="DISCLOSURE",
                    title=f"{corp_name} {report_name}".strip(),
                    snippet=report_name,
                    original_url=f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={receipt_number}",
                    published_at=str(item.get("rcept_dt", "")),
                    provider=OPEN_DART_PROVIDER,
                    corp_code=str(item.get("corp_code", "")).strip(),
                    stock_code=str(item.get("stock_code", "")).strip(),
                    corp_cls=str(item.get("corp_cls", "")).strip(),
                    filer_name=normalize_text(str(item.get("flr_nm", ""))),
                    remark=str(item.get("rm", "")).strip(),
                )
                collected[alert.content_hash] = alert
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            total_pages = _positive_int(payload.get("total_page"))
            reached_configured_limit = pages is not None and page_no >= pages
            reached_provider_end = (
                (total_pages is not None and page_no >= total_pages)
                or not items
                or (total_pages is None and len(items) < 100)
            )
            if reached_provider_end:
                break
            if reached_configured_limit:
                status.record_truncation(
                    f"begin={window_begin} end={window_end} "
                    f"pages={page_no}/{total_pages if total_pages is not None else 'unknown'}"
                )
                window_ok = False
                break
            page_no += 1
        if window_ok:
            status.completed_windows.append(window_name)

    status.collected_count = len(collected)
    return RawCollectionResult(alerts=list(collected.values()), status=status)


def _positive_int(value: object) -> int | None:
    try:
        parsed = int(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def merge_raw_alerts(alerts: list[RawDisclosure]) -> list[RawDisclosure]:
    return list({alert.content_hash: alert for alert in alerts}.values())


def should_write_raw_alerts(existing_count: int, next_count: int, force: bool = False) -> bool:
    # 수집 실패로 기존 코퍼스를 빈 파일이나 축소된 파일로 덮어쓰지 않는다.
    return force or next_count >= existing_count


def collection_status_to_dict(statuses: list[ProviderCollectionStatus]) -> list[dict[str, Any]]:
    return [status.to_dict() for status in statuses]


def _json_request_with_retry(
    request: Request,
    status: ProviderCollectionStatus,
    max_retries: int,
    base_sleep_seconds: float,
) -> dict[str, Any] | None:
    for attempt in range(max_retries + 1):
        status.attempted_requests += 1
        try:
            payload = _json_request(request)
            status.successful_requests += 1
            return payload
        except HTTPError as exception:
            if exception.code == 429:
                status.rate_limited_requests += 1
                if attempt < max_retries:
                    time.sleep(_retry_sleep(base_sleep_seconds, attempt))
                    continue
                status.record_error("rate limit exceeded")
                return None
            if exception.code in {500, 502, 503, 504} and attempt < max_retries:
                status.failed_requests += 1
                time.sleep(_retry_sleep(base_sleep_seconds, attempt))
                continue
            status.failed_requests += 1
            raise
        except (
            TimeoutError,
            URLError,
            RemoteDisconnected,
            IncompleteRead,
            ConnectionResetError,
        ) as exception:
            status.failed_requests += 1
            if attempt < max_retries:
                time.sleep(_retry_sleep(base_sleep_seconds, attempt))
                continue
            status.record_error(
                f"transient network error exceeded retry budget: {exception.__class__.__name__}"
            )
            return None

    return None


def _retry_sleep(base_sleep_seconds: float, attempt: int) -> float:
    return float(max(base_sleep_seconds, 0.1) * (2**attempt))


def _json_request(request: Request) -> dict[str, Any]:
    # 공급자 URL은 코드에서 고정하고 사용자 입력을 받지 않는다.
    with urlopen(request, timeout=10) as response:  # noqa: S310  # nosec B310
        return cast(dict[str, Any], json.loads(response.read().decode("utf-8")))


def read_raw_alerts(path: Path) -> list[RawDisclosure]:
    if not path.exists():
        return []
    alerts: list[RawDisclosure] = []
    for jsonl_path in resolve_jsonl_paths(path):
        with jsonl_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                payload = json.loads(line)
                alerts.append(
                    RawDisclosure(
                        source_type=payload["source_type"],
                        title=payload["title"],
                        snippet=payload["snippet"],
                        original_url=payload["original_url"],
                        published_at=payload["published_at"],
                        provider=payload["provider"],
                        corp_code=payload.get("corp_code", ""),
                        stock_code=payload.get("stock_code", ""),
                        corp_cls=payload.get("corp_cls", ""),
                        filer_name=payload.get("filer_name", ""),
                        remark=payload.get("remark", ""),
                    )
                )
    return alerts


def raw_alert_to_dict(alert: RawDisclosure) -> dict[str, Any]:
    return asdict(alert) | {"content_hash": alert.content_hash}
