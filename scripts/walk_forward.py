"""2차 로드맵 2단계: 2018 ~ 2025년을 한 해씩 평가 구간으로 삼는 순차 평가(walk-forward).

평가 연도 Y는 Y-1년 12월 24일까지(경계 직전 7일 Embargo)의 Train 표본으로만 학습한다.
학습 기간 길이는 직전 1년 / 3년 / 전체 세 가지다. 라벨·모델 설정은 1차 6단계와 같다.
예측 확률은 3·4단계에서 다시 쓰도록 연도·기간별로 저장한다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_feasibility import evaluate
from scripts.dira_main import (
    DEFAULT_DATASET,
    DEFAULT_FINBERT,
    LABEL_BASIS,
    LinearModel,
    finbert_sentiment,
    load_rows,
    paired_bootstrap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YEARS = tuple(range(2018, 2026))
SPANS = {"1y": 1, "3y": 3, "all": None}
REACTION_MODELS = {
    "R-type": "type+meta",
    "R-title": "title+type+meta",
    "R-full": "full+type+meta",
}
COMPARISONS = {
    "H1_R-full_vs_S-finbert": ("S-finbert", "R-full"),
    "H2_R-full_vs_R-title": ("R-title", "R-full"),
}
# H4는 본문 기준 감성 라벨로 scripts/sentiment_llm_eval.py에서 검정한다.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [row for row in load_rows(args.dataset_dir, drop_test=True) if row["split"] == "TRAIN"]
    by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_year[int(row["effective_trade_date"][:4])].append(row)
    log(f"train rows {len(rows)}")

    predictions: dict[str, dict[str, np.ndarray]] = {}
    years_report: dict[str, Any] = {}
    for year in YEARS:
        test = by_year[year]
        cutoff = f"{year - 1}-12-24"
        fixed = {
            "S-finbert": finbert_sentiment(test, args.finbert_dir),
        }
        year_entry: dict[str, Any] = {
            "n": len(test),
            "label_distribution": dict(Counter(row["label"] for row in test)),
            "spans": {},
        }
        for span, length in SPANS.items():
            start = f"{year - length}-01-01" if length else "0000"
            train = [row for row in rows if start <= row["effective_trade_date"] <= cutoff]
            labels = [row["label"] for row in train]
            probabilities = dict(fixed)
            for name, kind in REACTION_MODELS.items():
                probabilities[name] = LinearModel(kind).fit(train, labels).predict(test)
            key = f"{year}/{span}"
            predictions[key] = probabilities
            year_entry["spans"][span] = {
                "train_count": len(train),
                "models": {
                    name: _short(evaluate(test, values)) for name, values in probabilities.items()
                },
                "comparisons": {
                    name: paired_bootstrap(test, probabilities[first], probabilities[second])
                    for name, (first, second) in COMPARISONS.items()
                },
            }
            log(
                f"{key} n={len(test)} train={len(train)} "
                + " ".join(
                    f"{name}={year_entry['spans'][span]['models'][name]['macro_f1']}"
                    for name in ("R-full", "R-title", "S-finbert")
                )
            )
        years_report[str(year)] = year_entry

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap2-step2/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "label_basis": LABEL_BASIS,
        "years": years_report,
        "pooled": pooled(by_year, predictions),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    arrays: dict[str, Any] = {
        f"{key}/{name}": values
        for key, models in predictions.items()
        for name, values in models.items()
    }
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    with (args.output_dir / "rows.jsonl").open("w", encoding="utf-8") as file:
        for year in YEARS:
            for row in by_year[year]:
                file.write(
                    json.dumps(
                        {
                            "year": year,
                            "rcept_no": row["rcept_no"],
                            "stock_code": row["stock_code"],
                            "effective_trade_date": row["effective_trade_date"],
                            "filing_trade_date": row.get(
                                "filing_trade_date", row["effective_trade_date"]
                            ),
                            "session": row.get("session", ""),
                            "report_type": row["report_type"],
                            "label": row["label"],
                            "scar": round(float(row["scar"]), 6),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    log("done")


def pooled(
    by_year: dict[int, list[dict[str, Any]]], predictions: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """연도들을 이어 붙여 비교 차이의 구간을 낸다(거래일 단위 부트스트랩)."""
    output: dict[str, Any] = {}
    for span in SPANS:
        rows = [row for year in YEARS for row in by_year[year]]
        stacked = {
            name: np.concatenate([predictions[f"{year}/{span}"][name] for year in YEARS])
            for name in predictions[f"{YEARS[0]}/{span}"]
        }
        entry: dict[str, Any] = {
            "n": len(rows),
            "models": {name: _short(evaluate(rows, values)) for name, values in stacked.items()},
            "comparisons": {
                name: paired_bootstrap(rows, stacked[first], stacked[second])
                for name, (first, second) in COMPARISONS.items()
            },
        }
        output[span] = entry
    # 같은 평가 연도에서 학습 기간 길이에 따른 R-full 차이
    rows = [row for year in YEARS for row in by_year[year]]
    full = {
        span: np.concatenate([predictions[f"{year}/{span}"]["R-full"] for year in YEARS])
        for span in SPANS
    }
    if "all" not in SPANS:
        return output
    output["span_effect_R-full"] = {
        "1y_vs_all": paired_bootstrap(rows, full["all"], full["1y"]),
        "3y_vs_all": paired_bootstrap(rows, full["all"], full["3y"]),
    }
    return output


def _short(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metrics[key]
        for key in ("macro_f1", "spearman_score_vs_scar", "direction_accuracy_on_directional")
    }


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
