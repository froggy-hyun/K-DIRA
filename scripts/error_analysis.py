"""3차 로드맵 3단계: 감성 모델과 반응 라벨이 어긋나는 공시를 유형별로 정리한다(기술 분석).

2차 2단계 순차 평가(학습 기간 3년) 예측을 쓴다.
- 유형별 어긋남: S-finbert 예측 POSITIVE인데 반응이 NEUTRAL·NEGATIVE, NEGATIVE인데 NEUTRAL·POSITIVE
- R-full은 맞히고 S-finbert는 틀린 비율이 큰 유형 상위 5개(1,000건 이상 유형), 유형마다 사례 2건
  (반응이 POSITIVE·NEGATIVE인 공시에서 고정 시드로 무작위 추출)
- 실적 공시: 영업이익 전년 대비 증감 구간 × 반응 라벨 교차표
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from kdira.earnings import growth, parse_earnings
from scripts.dira_feasibility import LABELS
from scripts.dira_main import DEFAULT_DATASET, load_rows
from scripts.earnings_features import _bin, is_earnings
from scripts.walk_forward import YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPAN = "3y"
MIN_TYPE_ROWS = 1000
TOP_TYPES = 5
CASES_PER_TYPE = 2
CASE_SEED = 20261209
EXCERPT_CHARS = 160
_SPACE = re.compile(r"\s+")


def excerpt(body: str) -> str:
    """표 줄을 빼고 본문 앞부분을 짧게 자른다."""
    lines = [line for line in body.splitlines() if "|" not in line and line.strip()]
    text = _SPACE.sub(" ", " ".join(lines)).strip()
    return text[:EXCERPT_CHARS] + ("…" if len(text) > EXCERPT_CHARS else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step3/report.json"
    )
    args = parser.parse_args()

    saved = np.load(args.step2_dir / "predictions.npz")
    rows = [
        json.loads(line)
        for line in (args.step2_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    events = {
        (r["rcept_no"], r["stock_code"]): r for r in load_rows(args.dataset_dir, drop_test=False)
    }
    for row in rows:
        source = events[(row["rcept_no"], row["stock_code"])]
        row["title"], row["body"] = source["title"], source["body"]
    predicted = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS]).argmax(axis=1)
        for name in ("S-finbert", "R-full")
    }
    actual = np.array([LABELS.index(row["label"]) for row in rows])
    negative, neutral, positive = (LABELS.index(name) for name in LABELS)

    by_type: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_type[row["report_type"]].append(index)
    mismatch: dict[str, dict[str, Any]] = {}
    for name, indices in sorted(by_type.items(), key=lambda item: -len(item[1])):
        if len(indices) < MIN_TYPE_ROWS:
            continue
        picked = np.array(indices)
        finbert, full, truth = (
            predicted["S-finbert"][picked],
            predicted["R-full"][picked],
            actual[picked],
        )
        said_positive = finbert == positive
        said_negative = finbert == negative
        mismatch[name] = {
            "n": len(picked),
            "label_share": {
                label: round(float(np.mean(truth == i)), 4) for i, label in enumerate(LABELS)
            },
            "finbert_positive_share": round(float(np.mean(said_positive)), 4),
            "finbert_positive_but_not_positive": round(
                float(np.mean(truth[said_positive] != positive)) if said_positive.any() else 0.0, 4
            ),
            "finbert_negative_share": round(float(np.mean(said_negative)), 4),
            "finbert_negative_but_not_negative": round(
                float(np.mean(truth[said_negative] != negative)) if said_negative.any() else 0.0, 4
            ),
            "full_right_finbert_wrong": round(
                float(np.mean((full == truth) & (finbert != truth))), 4
            ),
            "finbert_right_full_wrong": round(
                float(np.mean((finbert == truth) & (full != truth))), 4
            ),
            "accuracy": {
                "S-finbert": round(float(np.mean(finbert == truth)), 4),
                "R-full": round(float(np.mean(full == truth)), 4),
            },
        }
    top = sorted(mismatch, key=lambda name: -mismatch[name]["full_right_finbert_wrong"])[:TOP_TYPES]

    rng = random.Random(CASE_SEED)  # noqa: S311  # 재현용 고정 표본추출
    cases = []
    for name in top:
        pool = [
            i
            for i in by_type[name]
            if actual[i] != neutral
            and predicted["R-full"][i] == actual[i]
            and predicted["S-finbert"][i] != actual[i]
        ]
        for i in sorted(rng.sample(pool, min(CASES_PER_TYPE, len(pool)))):
            row = rows[i]
            cases.append(
                {
                    "report_type": name,
                    "rcept_no": row["rcept_no"],
                    "effective_trade_date": row["effective_trade_date"],
                    "title": row["title"],
                    "excerpt": excerpt(row["body"]),
                    "scar": round(float(row["scar"]), 3),
                    "label": row["label"],
                    "S-finbert": LABELS[predicted["S-finbert"][i]],
                    "R-full": LABELS[predicted["R-full"][i]],
                }
            )

    crosstab: dict[str, Counter[str]] = defaultdict(Counter)
    finbert_by_bin: dict[str, Counter[str]] = defaultdict(Counter)
    for index, row in enumerate(rows):
        if not is_earnings(row["report_type"]):
            continue
        operating = parse_earnings(row["body"]).get("operating_income")
        change = growth(operating.current, operating.prior) if operating else None
        crosstab[_bin(change)][row["label"]] += 1
        finbert_by_bin[_bin(change)][LABELS[predicted["S-finbert"][index]]] += 1

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap3-step3/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "span": SPAN,
        "n": len(rows),
        "overall": {
            "finbert_positive_but_not_positive": round(
                float(np.mean(actual[predicted["S-finbert"] == positive] != positive)), 4
            ),
            "full_right_finbert_wrong": round(
                float(
                    np.mean((predicted["R-full"] == actual) & (predicted["S-finbert"] != actual))
                ),
                4,
            ),
            "finbert_right_full_wrong": round(
                float(
                    np.mean((predicted["S-finbert"] == actual) & (predicted["R-full"] != actual))
                ),
                4,
            ),
        },
        "by_report_type": mismatch,
        "top_types": top,
        "cases": cases,
        "earnings_operating_income_yoy": {
            name: {"labels": dict(crosstab[name]), "S-finbert": dict(finbert_by_bin[name])}
            for name in ("le_-50", "-50_-10", "-10_10", "10_50", "ge_50", "missing")
            if name in crosstab
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps({k: report[k] for k in ("overall", "top_types")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
