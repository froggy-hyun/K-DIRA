from __future__ import annotations

import io
import zipfile
from pathlib import Path

from kdira.opendart import OpenDartKeyPool
from kdira.opendart_document import (
    collect_documents,
    decode_document,
    document_path,
    extract_document,
    markup_to_text,
    response_status,
)


def _error(status: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><result>'
        f"<status>{status}</status><message>오류</message></result>"
    ).encode()


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_response_status_reads_zip_and_error_xml() -> None:
    assert response_status(_zip({"a.xml": b"<A/>"})) == ("000", "")
    assert response_status(_error("014")) == ("014", "오류")


def test_collect_saves_zip_logs_missing_and_skips_them_next_time(tmp_path: Path) -> None:
    calls: list[str] = []
    responses = {"20250101000001": _zip({"x.xml": b"<P>a</P>"}), "20250101000002": _error("013")}

    def fetcher(rcept_no: str, key: str) -> bytes:
        calls.append(rcept_no)
        return responses[rcept_no]

    targets = list(responses)
    report = collect_documents(targets, tmp_path, OpenDartKeyPool(["k1"]), fetcher=fetcher)

    assert report.downloaded == 1
    assert report.unavailable == {"013": 1}
    assert report.completed
    assert document_path(tmp_path, "20250101000001").exists()

    again = collect_documents(targets, tmp_path, OpenDartKeyPool(["k1"]), fetcher=fetcher)
    assert (again.already_downloaded, again.already_unavailable) == (1, 1)
    assert calls == targets


def test_collect_rotates_key_on_quota_and_stops_when_all_exhausted(tmp_path: Path) -> None:
    used: list[tuple[str, str]] = []

    def fetcher(rcept_no: str, key: str) -> bytes:
        used.append((rcept_no, key))
        if key == "k1" or rcept_no.endswith("3"):
            return _error("020")
        return _zip({f"{rcept_no}.xml": b"<P>a</P>"})

    report = collect_documents(
        ["20250101000001", "20250101000002", "20250101000003"],
        tmp_path,
        OpenDartKeyPool(["k1", "k2"]),
        fetcher=fetcher,
        sleep_seconds=0,
    )

    assert used[:2] == [("20250101000001", "k1"), ("20250101000001", "k2")]
    assert report.downloaded == 2
    assert report.stopped_reason == "all_keys_exhausted"
    assert [hit["key"] for hit in report.quota_hits] == ["key1", "key2"]
    assert dict(report.key_request_counts) == {"key1": 1, "key2": 3}
    assert not report.completed


def test_collect_stops_on_unknown_status(tmp_path: Path) -> None:
    report = collect_documents(
        ["20250101000001"],
        tmp_path,
        OpenDartKeyPool(["k1"]),
        fetcher=lambda rcept_no, key: _error("800"),
        sleep_seconds=0,
    )

    assert report.stopped_reason.startswith("status_800")
    assert not (tmp_path / "status.jsonl").read_text()


def test_markup_to_text_keeps_table_rows_and_drops_editor_comments() -> None:
    markup = (
        "<COMMENT>작성 안내</COMMENT><TITLE>단일판매ㆍ공급계약 체결</TITLE>\n"
        "<TABLE><TR>\n<TD>1. 계약금액</TD>\n<TD>1,000</TD>\n</TR>"
        "<TR><TD>2. 상대방</TD><TD>A&amp;B</TD></TR></TABLE><P>비고&cr;끝</P>"
    )

    assert markup_to_text(markup) == (
        "단일판매ㆍ공급계약 체결\n1. 계약금액 | 1,000\n2. 상대방 | A&B\n비고\n끝"
    )


def test_decode_document_falls_back_to_cp949() -> None:
    assert decode_document("자기주식".encode("cp949")) == "자기주식"
    assert decode_document("자기주식".encode()) == "자기주식"


def test_extract_document_prefers_file_named_after_rcept_no() -> None:
    payload = _zip(
        {
            "20250101000001_00760.xml": b"<P>" + "첨부".encode() * 100 + b"</P>",
            "20250101000001.xml": "<P>본문</P>".encode("cp949"),
        }
    )

    document = extract_document(payload, "20250101000001")

    assert (document.text, document.main_file, document.file_count) == (
        "본문",
        "20250101000001.xml",
        2,
    )
