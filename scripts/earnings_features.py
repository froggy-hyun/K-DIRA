"""2차 로드맵 3단계: 실적 공시 표의 숫자를 특징으로 넣으면 실적 공시 예측이 나아지는가(H5).

2단계 순차 평가와 같은 연도·학습 기간에서 R-full + 수치 특징을 학습하고,
2단계가 저장한 R-full 예측과 실적 공시 행에서 비교한다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer

from kdira.earnings import ITEMS, growth, parse_earnings, turn_state
from scripts.dira_feasibility import evaluate
from scripts.dira_main import DEFAULT_DATASET, LinearModel, in_window, load_rows, paired_bootstrap
from scripts.walk_forward import YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_TYPES = ("결산실적공시예고",)
GROWTH_BINS = ((-0.5, "le_-50"), (-0.1, "-50_-10"), (0.1, "-10_10"), (0.5, "10_50"))


def is_earnings(report_type: str) -> bool:
    return ("실적" in report_type or "손익구조" in report_type) and not any(
        excluded in report_type for excluded in EXCLUDED_TYPES
    )


def earnings_features(row: dict[str, Any]) -> dict[str, float]:
    """실적 공시가 아니면 모든 항목이 '없음'인 특징을 돌려준다."""
    values = parse_earnings(row["body"]) if is_earnings(row["report_type"]) else {}
    features: dict[str, float] = {}
    for item in ITEMS:
        found = values.get(item)
        current = found.current if found else None
        prior = found.prior if found else None
        change = growth(current, prior)
        features[f"{item}_growth"] = change if change is not None else 0.0
        features[f"{item}_bin={_bin(change)}"] = 1.0
        features[f"{item}_state={turn_state(current, prior)}"] = 1.0
    operating = values.get("operating_income")
    quarter = growth(operating.current, operating.previous_quarter) if operating else None
    features["operating_income_qoq"] = quarter if quarter is not None else 0.0
    features[f"operating_income_qoq_bin={_bin(quarter)}"] = 1.0
    return features


def _bin(change: float | None) -> str:
    if change is None:
        return "missing"
    for upper, name in GROWTH_BINS:
        if change <= upper:
            return name
    return "ge_50"


class NumericModel(LinearModel):
    """LinearModel 특징에 실적 수치 블록을 붙인다. kind가 "type"이면 유형 + 수치만 쓴다."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.numeric = DictVectorizer()

    def _features(self, rows: list[dict[str, Any]], fit: bool) -> csr_matrix:
        base = super()._features(rows, fit)
        dicts = [row["earnings_features"] for row in rows]
        block = self.numeric.fit_transform(dicts) if fit else self.numeric.transform(dicts)
        return hstack([base, block]).tocsr()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span", required=True, choices=("1y", "3y", "all"))
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument(
        "--selection", type=Path, default=PROJECT_ROOT / "reports/dira-main/validation.json"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step3/report.json"
    )
    args = parser.parse_args()
    spans = {"1y": 1, "3y": 3, "all": None}

    rows = load_rows(args.dataset_dir, drop_test=False)
    for row in rows:
        row["earnings_features"] = earnings_features(row)
    train_rows = [row for row in rows if row["split"] == "TRAIN"]
    saved = np.load(args.step2_dir / "predictions.npz")
    saved_rows = [
        json.loads(line)
        for line in (args.step2_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    years: dict[str, Any] = {}
    pooled_rows: list[dict[str, Any]] = []
    pooled: dict[str, list[np.ndarray]] = {"R-full": [], "R-full+num": [], "type+num": []}
    for year in YEARS:
        test = [row for row in train_rows if int(row["effective_trade_date"][:4]) == year]
        order = [row["rcept_no"] for row in saved_rows if row["year"] == year]
        if order != [row["rcept_no"] for row in test]:
            raise SystemExit(f"{year}: 2단계 저장 행 순서가 다릅니다.")
        length = spans[args.span]
        start = f"{year - length}-01-01" if length else "0000"
        cutoff = f"{year - 1}-12-24"
        train = [row for row in train_rows if start <= row["effective_trade_date"] <= cutoff]
        labels = [row["label"] for row in train]
        picked = [i for i, row in enumerate(test) if is_earnings(row["report_type"])]
        subset = [test[i] for i in picked]
        probabilities = {
            "R-full": saved[f"{year}/{args.span}/R-full"][picked],
            "R-full+num": NumericModel("full+type+meta").fit(train, labels).predict(subset),
            "type+num": NumericModel("type").fit(train, labels).predict(subset),
        }
        years[str(year)] = summarize(subset, probabilities) | {"train_count": len(train)}
        pooled_rows.extend(subset)
        for name, values in probabilities.items():
            pooled[name].append(values)
        log(
            f"{year} n={len(subset)} R-full={years[str(year)]['models']['R-full']['macro_f1']} "
            f"+num={years[str(year)]['models']['R-full+num']['macro_f1']}"
        )
    stacked = {name: np.concatenate(values) for name, values in pooled.items()}

    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    train = [row for row in train_rows if in_window(row, window)]
    labels = [row["label"] for row in train]
    test = [row for row in rows if row["split"] == "TEST" and is_earnings(row["report_type"])]
    auxiliary = {
        "R-full": LinearModel("full+type+meta").fit(train, labels).predict(test),
        "R-full+num": NumericModel("full+type+meta").fit(train, labels).predict(test),
        "type+num": NumericModel("type").fit(train, labels).predict(test),
    }

    report = {
        "schema_version": "k-dira-roadmap2-step3/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "span": args.span,
        "extraction_on_evaluated_rows": extraction_rate(pooled_rows + test),
        "pooled_2018_2025": summarize(pooled_rows, stacked),
        "years": years,
        "auxiliary_test_2026": summarize(test, auxiliary) | {"window": window},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    log("done")


def summarize(rows: list[dict[str, Any]], probabilities: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "label_distribution": dict(Counter(row["label"] for row in rows)),
        "models": {
            name: {
                key: value
                for key, value in evaluate(rows, values).items()
                if key
                in {"macro_f1", "spearman_score_vs_scar", "direction_accuracy_on_directional"}
            }
            for name, values in probabilities.items()
        },
        "H5_R-full+num_vs_R-full": paired_bootstrap(
            rows, probabilities["R-full"], probabilities["R-full+num"]
        ),
    }


def extraction_rate(rows: list[dict[str, Any]]) -> dict[str, float]:
    states = Counter(
        next(
            key.split("=")[1]
            for key in row["earnings_features"]
            if key.startswith("operating_income_state=")
        )
        for row in rows
    )
    total = sum(states.values())
    return {state: round(count / total, 4) for state, count in sorted(states.items())}


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
