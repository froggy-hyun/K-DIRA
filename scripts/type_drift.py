"""2차 로드맵 2단계 보조: 공시 유형별 방향 점수가 해마다 얼마나 바뀌는가.

유형 방향 점수 = (POSITIVE 비율 − NEGATIVE 비율). 유형만 쓴 모델의 계수 대신 이 값을 쓴다.
8개 연도 모두 30건 이상인 유형만 보고, 인접 연도 사이 순위 상관(Spearman)을 낸다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_PER_YEAR = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2/rows.jsonl"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2/type_drift.json"
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()]
    years = sorted({row["year"] for row in rows})
    labels: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for row in rows:
        labels[(row["report_type"], row["year"])][row["label"]] += 1
    types = sorted(
        {row["report_type"] for row in rows},
    )
    kept = [
        name
        for name in types
        if all(sum(labels[(name, year)].values()) >= MIN_PER_YEAR for year in years)
    ]
    score = {
        year: {
            name: (labels[(name, year)]["POSITIVE"] - labels[(name, year)]["NEGATIVE"])
            / sum(labels[(name, year)].values())
            for name in kept
        }
        for year in years
    }

    def rank_corr(first: int, second: int) -> float:
        value = spearmanr([score[first][n] for n in kept], [score[second][n] for n in kept])
        return round(float(value.correlation), 4)

    report = {
        "types": len(kept),
        "row_coverage": round(sum(1 for row in rows if row["report_type"] in kept) / len(rows), 4),
        "adjacent_spearman": {
            f"{first}-{second}": rank_corr(first, second)
            for first, second in zip(years, years[1:], strict=False)
        },
        "first_last_spearman": rank_corr(years[0], years[-1]),
        "scores": {name: {str(y): round(score[y][name], 4) for y in years} for name in kept},
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "scores"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
