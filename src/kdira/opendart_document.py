"""OpenDART 공시서류 원본(document.xml)을 받아 저장하고 본문 텍스트를 뽑는다.

원본은 공시 1건에 요청 1번이며, 응답은 XML 파일들을 담은 ZIP이다.
오류일 때는 상태 코드가 든 XML을 준다.
- 013: 접수번호에 해당하는 원본이 없음, 014: 파일이 없음 → 다시 요청해도 같으므로 기록하고 건너뛴다.
- 020: 인증키 한도 초과 → 다음 키로 넘어가 같은 공시를 다시 요청한다.
- 010·011·012·901: 인증키 자체 문제 → 그 키를 빼고 계속한다.
원본 ZIP은 그대로 보관해 추출 규칙을 바꿔도 다시 받지 않게 한다.
"""

from __future__ import annotations

import html
import io
import json
import re
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from kdira.opendart import OpenDartKeyPool

DOCUMENT_URL = "https://opendart.fss.or.kr/api/document.xml"
PERMANENT_STATUSES = {"013", "014"}
QUOTA_STATUS = "020"
KEY_ERROR_STATUSES = {"010", "011", "012", "901"}
_STATUS = re.compile(rb"<status>\s*(\d+)\s*</status>")
_MESSAGE = re.compile(rb"<message>(.*?)</message>", re.DOTALL)

Fetcher = Callable[[str, str], bytes]


def fetch_document(rcept_no: str, api_key: str) -> bytes:
    request = Request(  # noqa: S310  # 고정된 https URL
        f"{DOCUMENT_URL}?{urlencode({'crtfc_key': api_key, 'rcept_no': rcept_no})}",
        headers={"User-Agent": "K-DIRA document collector"},
    )
    # 공급자 URL은 코드에서 고정한다.
    with urlopen(request, timeout=60) as response:  # noqa: S310  # nosec B310
        return bytes(response.read())


def response_status(payload: bytes) -> tuple[str, str]:
    """ZIP이면 ("000", ""), 오류 XML이면 (상태 코드, 메시지)."""
    if payload.startswith(b"PK"):
        return "000", ""
    status = _STATUS.search(payload)
    message = _MESSAGE.search(payload)
    return (
        status.group(1).decode() if status else "unknown",
        message.group(1).decode("utf-8", "replace").strip() if message else "",
    )


def document_path(root: Path, rcept_no: str) -> Path:
    return root / rcept_no[:4] / f"{rcept_no}.zip"


def load_status_log(path: Path) -> dict[str, str]:
    """이전 실행에서 영구 오류(013·014)로 기록된 접수번호."""
    if not path.exists():
        return {}
    statuses: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            statuses[row["rcept_no"]] = row["status"]
    return statuses


@dataclass
class DocumentCollectionReport:
    target_count: int = 0
    already_downloaded: int = 0
    already_unavailable: int = 0
    downloaded: int = 0
    unavailable: Counter[str] = field(default_factory=Counter)
    network_failures: list[str] = field(default_factory=list)
    key_request_counts: Counter[str] = field(default_factory=Counter)
    quota_hits: list[dict[str, Any]] = field(default_factory=list)
    key_errors: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = ""

    @property
    def completed(self) -> bool:
        done = (
            self.already_downloaded
            + self.already_unavailable
            + self.downloaded
            + sum(self.unavailable.values())
        )
        return done == self.target_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_count": self.target_count,
            "already_downloaded": self.already_downloaded,
            "already_unavailable": self.already_unavailable,
            "downloaded": self.downloaded,
            "unavailable_by_status": dict(sorted(self.unavailable.items())),
            "network_failure_count": len(self.network_failures),
            "network_failure_sample": self.network_failures[:20],
            "key_request_counts": dict(sorted(self.key_request_counts.items())),
            "quota_hits": self.quota_hits,
            "key_errors": self.key_errors,
            "completed": self.completed,
            "stopped_reason": self.stopped_reason,
        }


def collect_documents(
    rcept_nos: Iterable[str],
    root: Path,
    key_pool: OpenDartKeyPool,
    *,
    fetcher: Fetcher = fetch_document,
    sleep_seconds: float = 0.1,
    max_retries: int = 3,
    max_requests: int | None = None,
    on_progress: Callable[[DocumentCollectionReport], None] | None = None,
) -> DocumentCollectionReport:
    targets = list(dict.fromkeys(rcept_nos))
    report = DocumentCollectionReport(target_count=len(targets))
    status_log_path = root / "status.jsonl"
    previous = load_status_log(status_log_path)
    root.mkdir(parents=True, exist_ok=True)
    requests = 0
    with status_log_path.open("a", encoding="utf-8") as status_log:
        for position, rcept_no in enumerate(targets, 1):
            path = document_path(root, rcept_no)
            if path.exists():
                report.already_downloaded += 1
                continue
            if previous.get(rcept_no) in PERMANENT_STATUSES:
                report.already_unavailable += 1
                continue
            while True:
                if not key_pool.available:
                    report.stopped_reason = "all_keys_exhausted"
                    return report
                if max_requests is not None and requests >= max_requests:
                    report.stopped_reason = "max_requests"
                    return report
                label = key_pool.label
                payload = _fetch_with_retry(fetcher, rcept_no, key_pool.current(), max_retries)
                requests += 1
                report.key_request_counts[label] += 1
                if payload is None:
                    report.network_failures.append(rcept_no)
                    break
                status, message = response_status(payload)
                if status == "000":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(payload)
                    temporary.replace(path)
                    report.downloaded += 1
                    break
                if status in PERMANENT_STATUSES:
                    report.unavailable[status] += 1
                    status_log.write(
                        json.dumps(
                            {"rcept_no": rcept_no, "status": status, "message": message},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    status_log.flush()
                    break
                if status == QUOTA_STATUS:
                    report.quota_hits.append({"key": label, "after_targets": position - 1})
                    key_pool.mark_exhausted()
                    continue
                if status in KEY_ERROR_STATUSES:
                    report.key_errors.append({"key": label, "status": status})
                    key_pool.mark_exhausted()
                    continue
                # 점검(800) 등 알 수 없는 상태는 더 진행하지 않고 멈춘다.
                report.stopped_reason = f"status_{status}: {message}"
                return report
            if on_progress is not None and position % 500 == 0:
                on_progress(report)
            if sleep_seconds:
                time.sleep(sleep_seconds)
    return report


def _fetch_with_retry(
    fetcher: Fetcher, rcept_no: str, api_key: str, max_retries: int
) -> bytes | None:
    for attempt in range(max_retries + 1):
        try:
            return fetcher(rcept_no, api_key)
        except HTTPError as exception:
            if exception.code not in {429, 500, 502, 503, 504}:
                raise
        except (TimeoutError, URLError, RemoteDisconnected, IncompleteRead, ConnectionResetError):
            pass
        if attempt < max_retries:
            time.sleep(min(2.0**attempt, 30.0))
    return None


# --- 본문 추출 ---

_DROP_BLOCKS = re.compile(
    r"<(COMMENT|LIBRARYLIST|FILENAME|DOCUMENT-HEADER|COLGROUP|STYLE|SCRIPT|HEAD)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_CELL_END = re.compile(r"</(TD|TH|TE|TU)\s*>", re.IGNORECASE)
_BLOCK_END = re.compile(
    r"</(TR|P|TITLE|SECTION-\d|TABLE|DIV|LI|H\d)\s*>|<BR\s*/?>|<PGBRK[^>]*>", re.IGNORECASE
)
_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")
_SPACES = re.compile(r"[ \t 　]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def decode_document(raw: bytes) -> str:
    """선언은 utf-8이어도 옛 공시는 EUC-KR(cp949)인 경우가 있다."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp949", errors="replace")


def markup_to_text(markup: str) -> str:
    # 원본의 줄바꿈은 서식용이라 버리고, 행·문단 끝과 &cr;만 줄바꿈으로 쓴다.
    text = _WHITESPACE.sub(" ", _DROP_BLOCKS.sub(" ", markup))
    text = text.replace("&cr;", "\n")
    text = _CELL_END.sub(" | ", text)
    text = _BLOCK_END.sub("\n", text)
    text = html.unescape(_TAG.sub(" ", text))
    lines = []
    for line in text.splitlines():
        cleaned = _SPACES.sub(" ", line).strip(" |")
        if cleaned.strip():
            lines.append(cleaned.strip())
    return _BLANK_LINES.sub("\n", "\n".join(lines)).strip()


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    main_file: str
    file_count: int


def extract_document(payload: bytes, rcept_no: str) -> ExtractedDocument:
    """ZIP 안에서 접수번호와 같은 이름의 본문 파일을 고르고(없으면 가장 큰 파일) 텍스트로 바꾼다."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [info for info in archive.infolist() if not info.is_dir()]
        if not names:
            return ExtractedDocument("", "", 0)
        main = next(
            (info for info in names if Path(info.filename).stem == rcept_no),
            max(names, key=lambda info: info.file_size),
        )
        text = markup_to_text(decode_document(archive.read(main)))
    return ExtractedDocument(text=text, main_file=main.filename, file_count=len(names))
