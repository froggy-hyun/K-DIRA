"""OpenDART 공시 목록·원문·일별 시세로 K-DIRA 데이터셋(parquet + manifest)을 만든다."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from kdira.dataset.code_linker import StockCodeLinker, link_disclosure
from kdira.dataset.entity_linker import ExactContextEntityLinker
from kdira.dataset.event_clusterer import assign_event_clusters
from kdira.dataset.impact_labeler import build_market_impacts
from kdira.dataset.quality import build_quality_report
from kdira.dataset.schema import CanonicalDocument, DailyPrice, DocumentEntity
from kdira.dataset.splitter import temporal_split
from kdira.dataset.temporal import (
    effective_trade_date,
    normalize_publication_time,
)
from kdira.jsonl import load_jsonl_payloads, resolve_jsonl_paths
from kdira.opendart import RawDisclosure, read_raw_alerts
from kdira.stock_history import load_stock_history
from kdira.stock_universe import load_stock_universe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 3단계에서 반기별로 다시 받은 공시 목록(회사 고유번호·종목코드 포함).
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data/raw/opendart/v2"
DEFAULT_FULL = PROJECT_ROOT / "data/fulltext/v2/disclosure_full_content.jsonl"
DEFAULT_HISTORY = PROJECT_ROOT / "data/reference/korea_stock_history.csv"
DEFAULT_PRICES = PROJECT_ROOT / "data/market/krx_daily_price.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/k_dira/v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="K-DIRA 공시 데이터셋을 만든다.")
    parser.add_argument(
        "--raw-path",
        type=Path,
        action="append",
        default=None,
        help=(
            "원시 수집 manifest. 여러 번 지정하면 앞선 원천을 우선하고 뒤 원천의 "
            "같은 provider·URL 행은 제외한다. 생략하면 data/raw/opendart/v2의 반기별 목록을 쓴다."
        ),
    )
    parser.add_argument("--full-content-path", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--stock-history-path", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument(
        "--stock-universe-path",
        type=Path,
        default=None,
        help="지정하면 종목 이력 대신 이 종목 목록으로 회사명만 대조한다(k-dira-v1 재현용).",
    )
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset-version", default="k-dira-v2")
    parser.add_argument("--minimum-document-count", type=int, default=500_000)
    parser.add_argument("--minimum-price-row-count", type=int, default=3_000_000)
    parser.add_argument("--minimum-price-stock-count", type=int, default=2_000)
    parser.add_argument("--validation-start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 4, 1))
    args = parser.parse_args()
    # manifest는 저장소 기준 논리 경로를 기록하므로 상대 경로 인자를 절대 경로로 맞춘다.
    for name in (
        "full_content_path",
        "stock_history_path",
        "stock_universe_path",
        "prices",
        "output_dir",
    ):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).absolute())
    raw_paths: list[Path] = [
        path.absolute()
        for path in args.raw_path or sorted(DEFAULT_RAW_ROOT.glob("*/collected_alerts.jsonl"))
    ]
    if not raw_paths:
        raise SystemExit("공시 목록 원천이 없다. --raw-path를 지정한다.")
    _refuse_other_version_output(args.output_dir, args.dataset_version)

    prices = load_prices(args.prices)
    trading_dates = sorted({date.fromisoformat(row.trade_date) for row in prices})
    if not trading_dates:
        raise SystemExit("파일 기반 market daily price 데이터셋이 비어 있다.")
    if len(prices) < args.minimum_price_row_count:
        raise SystemExit("시세 행 수가 대규모 품질 gate에 미달한다.")
    if len({row.stock_code for row in prices}) < args.minimum_price_stock_count:
        raise SystemExit("시세 종목 수가 전체 시장 품질 gate에 미달한다.")
    trading_date_set = set(trading_dates)
    full_rows = load_jsonl_payloads(args.full_content_path)
    full_by_url = {
        str(row.get("source_url", "")): row for row in full_rows if row.get("source_url")
    }
    code_linker: StockCodeLinker | None = None
    if args.stock_universe_path is not None:
        stock_source = args.stock_universe_path
        linker = ExactContextEntityLinker(load_stock_universe(stock_source))
    else:
        stock_source = args.stock_history_path
        history = load_stock_history(stock_source)
        linker = ExactContextEntityLinker([entry.to_universe_entry() for entry in history])
        code_linker = StockCodeLinker(history)
    link_status: Counter[str] = Counter()

    documents: list[CanonicalDocument] = []
    entities: list[DocumentEntity] = []
    raw_alerts, raw_merge = read_raw_sources(raw_paths)
    for raw in raw_alerts:
        if raw.source_type != "DISCLOSURE":
            raise SystemExit(f"공시가 아닌 원시 행이 있다: {raw.provider} {raw.original_url}")
        publication = normalize_publication_time(raw.published_at, trading_date_set)
        publication_date = date.fromisoformat(publication.published_at_kst[:10])
        if publication_date < trading_dates[0]:
            continue
        trade_date = effective_trade_date(publication, trading_dates)
        if not trade_date:
            continue
        full = full_by_url.get(raw.original_url, {})
        full_text = str(full.get("full_content", ""))
        content_hash = str(full.get("content_hash") or raw.content_hash)
        document_id = sha256(
            f"{raw.provider}:{raw.original_url}:{raw.published_at}:{content_hash}".encode()
        ).hexdigest()
        document = CanonicalDocument(
            document_id=document_id,
            provider=raw.provider,
            source_type=raw.source_type,
            title=raw.title,
            snippet=raw.snippet,
            full_text=full_text,
            source_url=raw.original_url,
            content_hash=content_hash,
            published_at_utc=publication.published_at_utc,
            published_at_kst=publication.published_at_kst,
            published_precision=publication.precision,
            market_session=publication.market_session,
            effective_trade_date=trade_date,
            dart_corp_code=raw.corp_code,
            dart_corp_cls=raw.corp_cls,
            dataset_version=args.dataset_version,
        )
        documents.append(document)
        result = linker.link(
            document_id=document_id,
            title=raw.title,
            body=f"{raw.snippet} {full_text}",
            source_type=raw.source_type,
        )
        if code_linker is None or not raw.corp_code:
            # 고유번호가 없는 예전 수집분은 회사명 대조 결과를 그대로 쓴다.
            link_status["name_match_only"] += 1
            entities.extend(result.links)
            continue
        linked, status = link_disclosure(
            code_linker,
            document_id=document_id,
            stock_code=raw.stock_code,
            day=publication.published_at_kst[:10],
            name_links=result.links,
        )
        link_status[status] += 1
        entities.extend(linked)

    documents = list({row.document_id: row for row in documents}.values())
    if len(documents) < args.minimum_document_count:
        raise SystemExit("문서 수가 K-DIRA 대규모 품질 gate에 미달한다.")
    entities = list({(row.document_id, row.stock_code): row for row in entities}.values())
    clusters = assign_event_clusters(documents)
    documents = [replace(row, event_cluster_id=clusters[row.document_id]) for row in documents]
    document_dates = {row.document_id: row.effective_trade_date for row in documents}
    primary_pairs = [
        (row.document_id, row.stock_code, document_dates[row.document_id])
        for row in entities
        if row.relation == "PRIMARY"
    ]
    impacts = build_market_impacts(primary_pairs, prices)
    clusters_by_stock_date: dict[tuple[str, str], set[str]] = defaultdict(set)
    cluster_by_document = {row.document_id: row.event_cluster_id for row in documents}
    for document_id, stock_code, trade_date in primary_pairs:
        clusters_by_stock_date[(stock_code, trade_date)].add(cluster_by_document[document_id])
    impacts = [
        replace(
            row,
            confounded=(
                row.confounded
                or len(clusters_by_stock_date[(row.stock_code, row.effective_trade_date)]) > 1
            ),
        )
        for row in impacts
    ]
    split_rows = [
        {
            "document_id": document.document_id,
            "event_cluster_id": document.event_cluster_id,
            "split": temporal_split(
                document.effective_trade_date,
                validation_start=args.validation_start,
                test_start=args.test_start,
            ),
        }
        for document in documents
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(args.output_dir / "documents.parquet", [row.to_dict() for row in documents])
    write_parquet(
        args.output_dir / "document_entities.parquet", [row.to_dict() for row in entities]
    )
    if args.prices.suffix == ".parquet":
        shutil.copyfile(args.prices, args.output_dir / "prices_daily.parquet")
    else:
        write_parquet(args.output_dir / "prices_daily.parquet", [row.__dict__ for row in prices])
    write_parquet(args.output_dir / "market_impacts.parquet", [row.to_dict() for row in impacts])
    write_parquet(args.output_dir / "splits.parquet", split_rows)

    report = build_quality_report(documents, entities, impacts)
    split_by_document = {str(row["document_id"]): str(row["split"]) for row in split_rows}
    eligible_impacts = [
        row for row in impacts if row.materiality_score is not None and not row.confounded
    ]
    manifest = report | {
        "dataset_version": args.dataset_version,
        "generated_at": datetime.now().astimezone().isoformat(),
        "validation_start": args.validation_start.isoformat(),
        "test_start": args.test_start.isoformat(),
        "scale_gate": {
            "minimum_document_count": args.minimum_document_count,
            "minimum_price_row_count": args.minimum_price_row_count,
            "minimum_price_stock_count": args.minimum_price_stock_count,
            "passed": True,
        },
        "split_count": dict(sorted(Counter(row["split"] for row in split_rows).items())),
        "publication_year_count": dict(
            sorted(Counter(row.published_at_kst[:4] for row in documents).items())
        ),
        "unconfounded_impact_count": len(eligible_impacts),
        "unconfounded_impact_split_count": dict(
            sorted(Counter(split_by_document[row.document_id] for row in eligible_impacts).items())
        ),
        "entity_linking": {
            "method": "name_match" if code_linker is None else "dart_stock_code",
            "status_count": dict(sorted(link_status.items())),
        },
        "raw_source": _sources_manifest(raw_paths),
        **({"raw_source_merge": raw_merge} if len(raw_paths) > 1 else {}),
        "full_content_source": _source_manifest(args.full_content_path),
        "stock_universe_source": _source_manifest(stock_source),
        "price_source": _source_manifest(args.prices),
        "files": file_manifest(args.output_dir),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False))


def read_raw_sources(
    paths: list[Path],
) -> tuple[list[RawDisclosure], list[dict[str, Any]]]:
    """여러 원시 원천을 합치되 앞선 원천의 문서와 문서 ID를 보존한다.

    재수집 시점에 회사·상품명이 바뀌면 같은 공시 URL이 다른 제목으로 다시 수집되므로
    원천 사이에서는 provider·URL로 중복을 제거한다. 단일 원천 내부 처리는 바꾸지 않는다.
    """
    alerts: list[RawDisclosure] = []
    merge: list[dict[str, Any]] = []
    seen_urls: set[tuple[str, str]] = set()
    for index, path in enumerate(paths):
        rows = read_raw_alerts(path)
        kept = [row for row in rows if (row.provider, row.original_url) not in seen_urls]
        if index > 0 and not kept and rows:
            raise SystemExit(f"추가 원시 원천의 모든 행이 앞선 원천과 중복된다: {path}")
        seen_urls.update((row.provider, row.original_url) for row in kept)
        alerts.extend(kept)
        merge.append(
            {
                "path": _display_path(path),
                "row_count": len(rows),
                "kept_row_count": len(kept),
                "skipped_cross_source_url_duplicate_count": len(rows) - len(kept),
            }
        )
    return alerts, merge


def _refuse_other_version_output(output_dir: Path, dataset_version: str) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        return
    existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("dataset_version")
    if existing != dataset_version:
        raise SystemExit(
            f"{output_dir}에는 {existing} 데이터셋이 있다. "
            f"{dataset_version} 빌드로 덮어쓰지 않도록 다른 --output-dir를 지정한다."
        )


def load_prices(path: Path) -> list[DailyPrice]:
    if not path.exists():
        return []
    rows: list[DailyPrice] = []
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000):
            rows.extend(DailyPrice(**row) for row in batch.to_pylist())
        return rows
    with path.open(newline="", encoding="utf-8") as file:
        for payload in csv.DictReader(file):
            rows.append(
                DailyPrice(
                    stock_code=_field(payload, "stock_code", "stockCode"),
                    trade_date=_field(payload, "trade_date", "tradeDate"),
                    market=_field(payload, "market"),
                    open_price=_number(payload, "open_price_krw", "openPriceKrw"),
                    high_price=_number(payload, "high_price_krw", "highPriceKrw"),
                    low_price=_number(payload, "low_price_krw", "lowPriceKrw"),
                    close_price=_number(payload, "close_price_krw", "closePriceKrw"),
                    adjusted_close=_number(
                        payload, "adjusted_close_price_krw", "adjustedClosePriceKrw"
                    ),
                    volume=int(_number(payload, "trading_volume", "tradingVolume")),
                    trading_value=_number(payload, "trading_value_krw", "tradingValueKrw"),
                )
            )
    return rows


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        pq.write_table(
            pa.table({"empty": pa.array([], type=pa.string())}), path, compression="zstd"
        )
        return
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def file_manifest(directory: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
        for path in sorted(directory.glob("*.parquet"))
    ]


def _source_manifest(path: Path) -> dict[str, Any]:
    resolved = resolve_jsonl_paths(path) if path.suffix == ".jsonl" else [path]
    files = [path, *resolved] if resolved != [path] else [path]
    file_rows: list[dict[str, str | int]] = [
        {
            "path": _source_display_path(file, path),
            "bytes": file.stat().st_size,
            "sha256": _file_sha256(file),
        }
        for file in files
    ]
    composite = sha256()
    for row in file_rows:
        composite.update(f"{row['path']}:{row['sha256']}\n".encode())
    source_sha256 = str(file_rows[0]["sha256"]) if len(file_rows) == 1 else composite.hexdigest()
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": sum(int(row["bytes"]) for row in file_rows),
        "sha256": source_sha256,
        "files": file_rows,
    }


def _sources_manifest(paths: list[Path]) -> dict[str, Any]:
    if len(paths) == 1:
        return _source_manifest(paths[0])
    sources = [_source_manifest(path) for path in paths]
    file_rows = [row for source in sources for row in source["files"]]
    composite = sha256()
    for row in file_rows:
        composite.update(f"{row['path']}:{row['sha256']}\n".encode())
    return {
        "path": sources[0]["path"],
        "paths": [source["path"] for source in sources],
        "bytes": sum(int(row["bytes"]) for row in file_rows),
        "sha256": composite.hexdigest(),
        "files": file_rows,
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _source_display_path(file: Path, source_path: Path) -> str:
    try:
        return str(file.relative_to(PROJECT_ROOT))
    except ValueError:
        # 작업트리 symlink의 실제 대상 대신 저장소 내부 논리 경로를 기록한다.
        return str((source_path.parent / file.name).relative_to(PROJECT_ROOT))


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _field(row: dict[str, str], *names: str) -> str:
    return next((row.get(name, "") for name in names if row.get(name)), "")


def _number(row: dict[str, str], *names: str) -> float:
    value = _field(row, *names)
    return float(value) if value else 0.0


if __name__ == "__main__":
    main()
