"""2차 로드맵 4단계: 3분류 대신 SCAR 순위로 보면 원문·반응 라벨의 정보량이 드러나는가(H6·H7).

2단계 순차 평가(학습 기간 전체)에서 저장한 분류 점수와, 같은 특징으로 SCAR를 직접 맞히는
릿지 회귀 점수를 연도별 Spearman 평균으로 비교한다.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from scripts.dira_feasibility import SCAR_THRESHOLD
from scripts.dira_main import DEFAULT_DATASET, LinearModel, in_window, load_rows
from scripts.earnings_features import is_earnings
from scripts.walk_forward import YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPAN = "all"
SCAR_CLIP = 5.0
RIDGE_ALPHA = 1.0
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261208
CLASS_SCORES = {"C-type": "R-type", "C-title": "R-title", "C-full": "R-full"}
REGRESSIONS = {"G-title": "title+type+meta", "G-full": "full+type+meta"}
COMPARISONS = {
    "H6_G-full_vs_G-title": ("G-title", "G-full"),
    "H7_C-full_vs_S-finbert": ("S-finbert", "C-full"),
    "C-full_vs_C-title": ("C-title", "C-full"),
    "G-full_vs_C-full": ("C-full", "G-full"),
}
MIN_GROUP_ROWS = 1000


class RidgeModel(LinearModel):
    """LinearModel과 같은 특징으로 잘라 낸 SCAR를 회귀한다."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.regressor = Ridge(alpha=RIDGE_ALPHA)

    def fit_scar(self, rows: list[dict[str, Any]]) -> RidgeModel:
        target = np.clip([float(row["scar"]) for row in rows], -SCAR_CLIP, SCAR_CLIP)
        self.regressor.fit(self._features(rows, fit=True), target)
        return self

    def score(self, rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(self.regressor.predict(self._features(rows, fit=False)), float)


def class_score(probabilities: np.ndarray) -> np.ndarray:
    return np.asarray(probabilities[:, 2] - probabilities[:, 0], float)


def metrics(scar: np.ndarray, score: np.ndarray) -> dict[str, float]:
    order = np.argsort(score)
    tenth = max(1, len(score) // 10)
    directional = np.abs(scar) >= SCAR_THRESHOLD
    return {
        "spearman": float(spearmanr(score, scar).statistic),
        "top_minus_bottom_decile_scar": float(
            scar[order[-tenth:]].mean() - scar[order[:tenth]].mean()
        ),
        "direction_accuracy": float(
            np.mean(np.sign(score[directional]) == np.sign(scar[directional]))
        ),
    }


def averaged(groups: dict[Any, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """구간(연도)마다 지표를 구해 평균한다."""
    values = [metrics(scar, score) for scar, score in groups.values()]
    return {key: round(float(np.mean([v[key] for v in values])), 4) for key in values[0]}


def mean_spearman(scar: np.ndarray, score: np.ndarray, year_index: list[np.ndarray]) -> float:
    return float(np.mean([spearmanr(score[index], scar[index]).statistic for index in year_index]))


def bootstrap(
    rows: list[dict[str, Any]], scores: dict[str, np.ndarray], group_key: str
) -> dict[str, Any]:
    """거래일 복원 추출로 연도별 Spearman 평균 차이(second − first)의 구간을 낸다.

    거래일은 자기 연도 안에서만 뽑아 연도별 행 수 구성을 유지한다.
    """
    scar = np.array([float(row["scar"]) for row in rows])
    groups = sorted({row[group_key] for row in rows})
    by_day: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_day[row["effective_trade_date"]].append(index)
    days_of_group: dict[Any, list[str]] = defaultdict(list)
    for day in sorted(by_day):
        days_of_group[rows[by_day[day][0]][group_key]].append(day)
    names = {
        name: pair for name, pair in COMPARISONS.items() if pair[0] in scores and pair[1] in scores
    }
    used = sorted({model for pair in names.values() for model in pair})

    def differences(picked: np.ndarray, bounds: list[np.ndarray]) -> dict[str, float]:
        target = scar[picked]
        value = {model: mean_spearman(target, scores[model][picked], bounds) for model in used}
        return {name: value[second] - value[first] for name, (first, second) in names.items()}

    def sample(choose: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        picked: list[int] = []
        bounds = []
        for group in groups:
            start = len(picked)
            for day in choose(days_of_group[group]):
                picked += by_day[day]
            bounds.append(np.arange(start, len(picked)))
        return np.array(picked), bounds

    point = differences(*sample(lambda days: days))
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311  # 재현용 고정 표본추출
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        drawn = differences(*sample(lambda days: [rng.choice(days) for _ in days]))
        for name, value in drawn.items():
            samples[name].append(value)
    return {
        name: {
            "spearman_difference": round(value, 4),
            "ci95": [round(float(np.quantile(samples[name], q)), 4) for q in (0.025, 0.975)],
            "ci97_5_bonferroni": [
                round(float(np.quantile(samples[name], q)), 4) for q in (0.0125, 0.9875)
            ],
            "trading_days": len(by_day),
        }
        for name, value in point.items()
    }


def by_group(rows: list[dict[str, Any]], scores: dict[str, np.ndarray]) -> dict[str, Any]:
    """공시 유형 묶음별 Spearman(모든 연도를 합쳐서)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["report_type"]].append(index)
        if is_earnings(row["report_type"]):
            groups["[실적 공시 전체]"].append(index)
        if "유상증자" in row["report_type"]:
            groups["[유상증자 전체]"].append(index)
    scar = np.array([float(row["scar"]) for row in rows])
    output = {}
    for name, indices in sorted(groups.items(), key=lambda item: -len(item[1])):
        if len(indices) < MIN_GROUP_ROWS and not name.startswith("["):
            continue
        picked = np.array(indices)
        output[name] = {"n": len(picked)} | {
            model: round(float(spearmanr(values[picked], scar[picked]).statistic), 4)
            for model, values in scores.items()
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument(
        "--test-predictions",
        type=Path,
        default=PROJECT_ROOT / "reports/dira-main/test-predictions.jsonl",
    )
    parser.add_argument(
        "--selection", type=Path, default=PROJECT_ROOT / "reports/dira-main/validation.json"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step4/report.json"
    )
    args = parser.parse_args()

    rows = load_rows(args.dataset_dir, drop_test=False)
    train_rows = [row for row in rows if row["split"] == "TRAIN"]
    saved = np.load(args.step2_dir / "predictions.npz")
    saved_rows = [
        json.loads(line)
        for line in (args.step2_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    evaluated: list[dict[str, Any]] = []
    pieces: dict[str, list[np.ndarray]] = defaultdict(list)
    for year in YEARS:
        test = [row for row in train_rows if int(row["effective_trade_date"][:4]) == year]
        if [row["rcept_no"] for row in saved_rows if row["year"] == year] != [
            row["rcept_no"] for row in test
        ]:
            raise SystemExit(f"{year}: 2단계 저장 행 순서가 다릅니다.")
        cutoff = f"{year - 1}-12-24"
        train = [row for row in train_rows if row["effective_trade_date"] <= cutoff]
        for name, model in CLASS_SCORES.items():
            pieces[name].append(class_score(saved[f"{year}/{SPAN}/{model}"]))
        pieces["S-finbert"].append(class_score(saved[f"{year}/{SPAN}/S-finbert"]))
        for name, kind in REGRESSIONS.items():
            pieces[name].append(RidgeModel(kind).fit_scar(train).score(test))
        evaluated += [row | {"year": year} for row in test]
        log(f"{year} n={len(test)} train={len(train)}")
    scores = {name: np.concatenate(values) for name, values in pieces.items()}

    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    window_train = [row for row in train_rows if in_window(row, window)]
    saved_test = [
        json.loads(line) for line in args.test_predictions.read_text(encoding="utf-8").splitlines()
    ]
    by_rcept = {row["rcept_no"]: row for row in rows if row["split"] == "TEST"}
    test_rows = [by_rcept[row["rcept_no"]] | {"year": 2026} for row in saved_test]
    test_scores = {
        name: class_score(np.array([row[model] for row in saved_test]))
        for name, model in (CLASS_SCORES | {"S-finbert": "S-finbert"}).items()
    }
    for name, kind in REGRESSIONS.items():
        test_scores[name] = RidgeModel(kind).fit_scar(window_train).score(test_rows)
    log("test done")

    report = {
        "schema_version": "k-dira-roadmap2-step4/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "span": SPAN,
        "scar_clip": SCAR_CLIP,
        "ridge_alpha": RIDGE_ALPHA,
        "walk_forward": summarize(evaluated, scores),
        "auxiliary_test_2026": summarize(test_rows, test_scores) | {"window": window},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    log("done")


def summarize(rows: list[dict[str, Any]], scores: dict[str, np.ndarray]) -> dict[str, Any]:
    scar = np.array([float(row["scar"]) for row in rows])
    years = sorted({row["year"] for row in rows})
    index = {
        year: np.array([i for i, row in enumerate(rows) if row["year"] == year]) for year in years
    }
    return {
        "n": len(rows),
        "models": {
            name: averaged({year: (scar[index[year]], values[index[year]]) for year in years})
            for name, values in scores.items()
        },
        "by_year_spearman": {
            str(year): {
                name: round(float(spearmanr(values[index[year]], scar[index[year]]).statistic), 4)
                for name, values in scores.items()
            }
            for year in years
        },
        "comparisons": bootstrap(rows, scores, "year"),
        "by_report_type": by_group(rows, scores),
    }


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
