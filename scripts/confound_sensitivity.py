"""3차 로드맵 2단계: 교란 가능성이 큰 공시를 빼도 순차 평가 결론(H1·H2·H4)이 같은가.

새 학습 없이 2차 2단계가 저장한 예측(학습 기간 3년)을 부분집합에서 다시 평가한다.
- strict 제외: strict_confounded(같은 종목 ±3일 안에 다른 공시, 유형 무관)
- 몰린 날 제외: 그날 표본 공시 수가 연도 안 상위 10%인 거래일
- 시장 급변일 제외: 그날 시장 동일가중 수익률 절대값이 연도·시장 안 상위 5%인 거래일
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_feasibility import evaluate
from scripts.dira_main import DEFAULT_DATASET, load_rows, paired_bootstrap
from scripts.factor_labels import group_mean_adjusted, price_arrays
from scripts.walk_forward import COMPARISONS, SILVER_OVERLAP_YEARS, YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPAN = "3y"
BUSY_SHARE = 0.10
MOVE_SHARE = 0.05


def top_days(values: dict[str, float], share: float) -> set[str]:
    """값이 큰 순서(같으면 날짜 순)로 상위 share 비율의 날짜."""
    ordered = sorted(values, key=lambda day: (-values[day], day))
    return set(ordered[: math.ceil(len(ordered) * share)])


def market_moves(dataset_dir: Path) -> dict[tuple[str, str], float]:
    """(시장, 날짜) → 시장 동일가중 수익률."""
    arrays = price_arrays(dataset_dir / "prices_daily.parquet")
    adjusted, _ = group_mean_adjusted(arrays, None)
    market_mean = arrays["returns"] - adjusted
    finite = np.isfinite(market_mean)
    pairs = np.stack([arrays["markets"][finite], arrays["days"][finite]], axis=1)
    unique, first = np.unique(pairs, axis=0, return_index=True)
    values = market_mean[finite][first]
    return {
        (str(arrays["market_names"][m]), str(date.fromordinal(int(d) + 719163))): float(v)
        for (m, d), v in zip(unique, values, strict=True)
    }


def pooled(rows: list[dict[str, Any]], predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "n": len(rows),
        "trading_days": len({row["effective_trade_date"] for row in rows}),
        "models": {
            name: round(evaluate(rows, values)["macro_f1"], 4)
            for name, values in predictions.items()
        },
        "comparisons": {
            name: paired_bootstrap(rows, predictions[first], predictions[second])
            for name, (first, second) in COMPARISONS.items()
            if first != "S-silver"
        },
    }
    silver = np.array([row["year"] not in SILVER_OVERLAP_YEARS for row in rows])
    silver_rows = [row for row, keep in zip(rows, silver, strict=True) if keep]
    entry["comparisons"]["H4_R-same-n_vs_S-silver"] = paired_bootstrap(
        silver_rows, predictions["S-silver"][silver], predictions["R-same-n"][silver]
    ) | {"n": len(silver_rows)}
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step2/report.json"
    )
    args = parser.parse_args()

    saved = np.load(args.step2_dir / "predictions.npz")
    rows = [
        json.loads(line)
        for line in (args.step2_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    names = sorted({key.split("/")[2] for key in saved})
    predictions = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS]) for name in names
    }
    if [row["year"] for row in rows] != sorted(row["year"] for row in rows):
        raise SystemExit("2단계 저장 행이 연도 순서가 아닙니다.")
    events = {
        (row["rcept_no"], row["stock_code"]): row
        for row in load_rows(args.dataset_dir, drop_test=False)
    }
    for row in rows:
        source = events[(row["rcept_no"], row["stock_code"])]
        row["strict_confounded"] = bool(source["strict_confounded"])
        row["market"] = source["market"]
    moves = market_moves(args.dataset_dir)
    log("inputs ready")

    busy: set[str] = set()
    moving: set[tuple[str, str]] = set()
    for year in YEARS:
        counts = Counter(row["effective_trade_date"] for row in rows if row["year"] == year)
        busy |= top_days(dict(counts), BUSY_SHARE)
        by_market: dict[str, dict[str, float]] = defaultdict(dict)
        for (market, day), value in moves.items():
            if day[:4] == str(year):
                by_market[market][day] = abs(value)
        for market, values in by_market.items():
            moving |= {(market, day) for day in top_days(values, MOVE_SHARE)}

    subsets = {
        "all": [True] * len(rows),
        "no_strict_confounded": [not row["strict_confounded"] for row in rows],
        "no_busy_days": [row["effective_trade_date"] not in busy for row in rows],
        "no_market_move_days": [
            (row["market"], row["effective_trade_date"]) not in moving for row in rows
        ],
    }
    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap3-step2/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "span": SPAN,
        "busy_share": BUSY_SHARE,
        "move_share": MOVE_SHARE,
        "subsets": {},
    }
    for name, mask in subsets.items():
        keep = np.array(mask)
        picked = [row for row, flag in zip(rows, keep, strict=True) if flag]
        report["subsets"][name] = pooled(
            picked, {model: values[keep] for model, values in predictions.items()}
        )
        comparisons = report["subsets"][name]["comparisons"]
        log(
            f"{name}: n={len(picked)} "
            + " ".join(f"{k[:2]} {v['ci95']}" for k, v in comparisons.items())
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
