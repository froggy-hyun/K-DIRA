"""공개용 K-DIRA v3 묶음을 만든다(2차 로드맵 7단계).

v2 묶음(scripts/export_release.py 결과)을 그대로 담고 다음을 더한다.
- benchmark/label_variants.parquet: 반응 구간(t, t+1, t+2, t+5)별 CAR·SCAR(2차 1단계 라벨 정의)
- benchmark/earnings_features.parquet: 실적 공시 표에서 뽑은 매출액·영업이익·순이익(2차 3단계)
- benchmark/results/roadmap2/walk_forward_predictions.parquet: 2018 ~ 2025 연도별 순차 평가 예측
- benchmark/results/roadmap2/stepN_*.json: 2차 1 ~ 6단계 결과 보고서와 모델 고정 기록
- README.md(데이터셋 설명서), SHA256SUMS
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kdira.earnings import ITEMS, growth, parse_earnings, turn_state
from scripts.dira_feasibility import PricePanel
from scripts.dira_main import DEFAULT_DATASET, load_rows
from scripts.earnings_features import is_earnings
from scripts.export_release import _sha256
from scripts.label_robustness import DEFINITIONS, event_reactions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports/roadmap2"
RESULT_FILES = {
    "step1/report.json": "step1_label_robustness.json",
    "step2/report.json": "step2_walk_forward.json",
    "step2/type_drift.json": "step2_type_drift.json",
    "step3/report.json": "step3_earnings_features.json",
    "step4/report.json": "step4_scar_ranking.json",
    "step5/report.json": "step5_bert_settings.json",
    "step6/freeze.json": "step6_freeze.json",
}
WINDOWS = sorted({k for k, _, _ in DEFINITIONS.values()})
SORT_KEY = ("effective_trade_date", "rcept_no", "stock_code")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=PROJECT_ROOT / "data/release/k-dira-v2")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--card", type=Path, default=PROJECT_ROOT / "docs/DATASET_CARD.md")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/release/k-dira-v3")
    args = parser.parse_args()

    if args.output.exists():
        shutil.rmtree(args.output)
    for path in sorted(args.base.rglob("*")):
        if path.is_file() and path.name not in {"README.md", "SHA256SUMS"}:
            target = args.output / path.relative_to(args.base)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target)  # v2 파일은 바뀌지 않으므로 복사 대신 하드 링크

    rows = load_rows(args.dataset_dir, drop_test=False, basis="filing")
    rows.sort(key=lambda row: tuple(row[key] for key in SORT_KEY))
    write(args.output / "benchmark/label_variants.parquet", label_variants(rows, args.dataset_dir))
    write(args.output / "benchmark/earnings_features.parquet", earnings_table(rows))

    results = args.output / "benchmark/results/roadmap2"
    results.mkdir(parents=True)
    write(results / "walk_forward_predictions.parquet", walk_forward_predictions())
    for source, name in RESULT_FILES.items():
        text = (REPORTS / source).read_text(encoding="utf-8").replace(f"{PROJECT_ROOT}/", "")
        (results / name).write_text(text, encoding="utf-8")
    shutil.copy2(args.card, args.output / "README.md")

    lines = [
        f"{_sha256(path)}  {path.relative_to(args.output)}"
        for path in sorted(args.output.rglob("*"))
        if path.is_file()
    ]
    (args.output / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.output}: {len(lines)} files")


def label_variants(rows: list[dict[str, Any]], dataset_dir: Path) -> dict[str, list[Any]]:
    panel = PricePanel(dataset_dir / "prices_daily.parquet")
    columns: dict[str, list[Any]] = {key: [row[key] for row in rows] for key in SORT_KEY}
    mismatched = 0
    for k in WINDOWS:
        columns[f"car_t{k}"], columns[f"scar_t{k}"] = [], []
    for row in rows:
        reactions = event_reactions(panel, row["stock_code"], row["effective_trade_date"])
        for k in WINDOWS:
            value = reactions.get(k)
            columns[f"car_t{k}"].append(value["car"] if value else None)
            columns[f"scar_t{k}"].append(value["scar"] if value else None)
        base = reactions.get(1)
        if base is None or not np.isclose(base["scar"], float(row["scar"]), atol=1e-4):
            mismatched += 1
    if mismatched:
        raise SystemExit(f"기준 정의(t+1) SCAR가 v2 값과 다른 행 {mismatched}건")
    return columns


def earnings_table(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    picked = [row for row in rows if is_earnings(row["report_type"])]
    columns: dict[str, list[Any]] = {
        key: [row[key] for row in picked] for key in (*SORT_KEY, "report_type")
    }
    for row in picked:
        values = parse_earnings(row["body"])
        for item in ITEMS:
            found = values.get(item)
            current = found.current if found else None
            prior = found.prior if found else None
            columns.setdefault(f"{item}_current", []).append(current)
            columns.setdefault(f"{item}_prior_year", []).append(prior)
            columns.setdefault(f"{item}_yoy", []).append(growth(current, prior))
            columns.setdefault(f"{item}_turn", []).append(turn_state(current, prior))
        operating = values.get("operating_income")
        quarter = operating.previous_quarter if operating else None
        columns.setdefault("operating_income_prior_quarter", []).append(quarter)
        columns.setdefault("operating_income_qoq", []).append(
            growth(operating.current, quarter) if operating else None
        )
    return columns


def walk_forward_predictions() -> dict[str, list[Any]]:
    saved = np.load(REPORTS / "step2/predictions.npz")
    rows = [
        json.loads(line)
        for line in (REPORTS / "step2/rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_year: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_year.setdefault(row["year"], []).append(row)
    columns: dict[str, list[Any]] = {
        key: []
        for key in (
            "year",
            "train_span",
            "model",
            "rcept_no",
            "stock_code",
            "p_negative",
            "p_neutral",
            "p_positive",
        )
    }
    for key in saved:
        year, span, model = key.split("/")
        probabilities = saved[key]
        year_rows = by_year[int(year)]
        if len(year_rows) != len(probabilities):
            raise SystemExit(f"{key}: 행 수가 다릅니다.")
        for row, (negative, neutral, positive) in zip(year_rows, probabilities, strict=True):
            columns["year"].append(int(year))
            columns["train_span"].append(span)
            columns["model"].append(model)
            columns["rcept_no"].append(row["rcept_no"])
            columns["stock_code"].append(row["stock_code"])
            columns["p_negative"].append(float(negative))
            columns["p_neutral"].append(float(neutral))
            columns["p_positive"].append(float(positive))
    return columns


def write(path: Path, columns: dict[str, list[Any]]) -> None:
    table = pa.table(columns)
    pq.write_table(table, path, compression="zstd")
    print(f"{path.name}: {table.num_rows} rows", flush=True)


if __name__ == "__main__":
    main()
