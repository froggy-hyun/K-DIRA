"""3차 로드맵 4단계: 본문 기준 LLM 감성 라벨로 H4(R-same-n > S-llm)를 다시 검정한다.

S-llm과 R-same-n은 같은 공시(LLM 라벨링 표본 중 학습 구간에 든 것), 같은 건수, 같은 모델
(TF-IDF 원문 + 로지스틱 회귀)이고 정답만 다르다(LLM 감성 / SCAR 반응).
- first: 1차 설정(2023-01 이후 학습 구간), Validation과 Test
- walk_forward: 2018 ~ 2025년 순차 평가(학습 기간 1년·3년·전체), 연도별과 합친 결과
- confound: 순차 평가(3년)에서 교란 제외 부분집합(3차 2단계와 같은 정의)
- factor: 규모·업종 조정 라벨(3차 1단계와 같은 정의)로 반응 라벨을 바꿨을 때, Test
- agreement: TEST 표본 600건에서 LLM 감성과 반응 라벨의 일치
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from kdira.jsonl import load_jsonl_payloads
from scripts.confound_sensitivity import (
    BUSY_SHARE,
    MOVE_SHARE,
    event_confounded,
    market_moves,
    top_days,
)
from scripts.dira_feasibility import evaluate
from scripts.dira_main import DEFAULT_DATASET, LinearModel, in_window, load_rows, paired_bootstrap
from scripts.factor_labels import (
    DEFINITIONS,
    group_mean_adjusted,
    industry_groups,
    price_arrays,
    size_groups,
)
from scripts.human_check import agreement_block
from scripts.label_robustness import event_reactions, relabel
from scripts.sentiment_llm import OUT_DIR as LLM_DIR
from scripts.walk_forward import SPANS, YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIRST, SECOND = "S-llm", "R-same-n"
H4 = "H4_R-same-n_vs_S-llm"


def key(row: dict[str, Any]) -> str:
    return f"{row['rcept_no']}-{row['stock_code']}"


def fit_pair(pool: list[dict[str, Any]], llm: dict[str, str]) -> tuple[LinearModel, LinearModel]:
    """같은 공시로 감성 정답(S-llm)과 반응 정답(R-same-n) 모델을 따로 학습한다."""
    s_llm = LinearModel("full").fit(pool, [llm[key(row)] for row in pool])
    r_same = LinearModel("full").fit(pool, [row["label"] for row in pool])
    return s_llm, r_same


def compare(rows: list[dict[str, Any]], s_pred: np.ndarray, r_pred: np.ndarray) -> dict[str, Any]:
    return {
        "n": len(rows),
        "macro_f1": {
            FIRST: round(evaluate(rows, s_pred)["macro_f1"], 4),
            SECOND: round(evaluate(rows, r_pred)["macro_f1"], 4),
        },
        H4: paired_bootstrap(rows, s_pred, r_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--krx-root", type=Path, default=PROJECT_ROOT / "data/raw/krx/daily")
    parser.add_argument(
        "--industry", type=Path, default=PROJECT_ROOT / "data/reference/company_industry.csv"
    )
    parser.add_argument(
        "--selection", type=Path, default=PROJECT_ROOT / "reports/dira-main/validation.json"
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step4")
    args = parser.parse_args()

    llm = {
        row["custom_id"]: row["sentiment"]
        for row in load_jsonl_payloads(LLM_DIR / "labels.jsonl")
        if row.get("sentiment")
    }
    sample = {
        row["custom_id"]: row["split"] for row in load_jsonl_payloads(LLM_DIR / "sample.jsonl")
    }
    rows = load_rows(args.dataset_dir, drop_test=False)
    pool_all = [row for row in rows if sample.get(key(row)) == "TRAIN" and key(row) in llm]
    log(f"rows {len(rows)}, labeled train pool {len(pool_all)}, missing {len(sample) - len(llm)}")

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap3-step4/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "labels": {
            "sample": len(sample),
            "labeled": sum(1 for k in sample if k in llm),
            "train_pool": len(pool_all),
            "pool_label_counts": dict(Counter(llm[key(row)] for row in pool_all)),
        },
    }

    # 1차 설정
    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    pool_first = [row for row in pool_all if in_window(row, window)]
    s_llm, r_same = fit_pair(pool_first, llm)
    report["first"] = {"window": window, "train_count": len(pool_first)}
    for part in ("VALIDATION", "TEST"):
        subset = [row for row in rows if row["split"] == part]
        report["first"][part.lower()] = compare(
            subset, s_llm.predict(subset), r_same.predict(subset)
        )
    log(f"first test {report['first']['test'][H4]['ci95']}")

    # 순차 평가
    train_rows = [row for row in rows if row["split"] == "TRAIN"]
    by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        by_year[int(row["effective_trade_date"][:4])].append(row)
    predictions: dict[str, dict[str, np.ndarray]] = {}
    walk: dict[str, Any] = {"years": {}, "pooled": {}}
    for year in YEARS:
        test = by_year[year]
        cutoff = f"{year - 1}-12-24"
        walk["years"][str(year)] = {}
        for span, length in SPANS.items():
            start = f"{year - length}-01-01" if length else "0000"
            pool = [r for r in pool_all if start <= r["effective_trade_date"] <= cutoff]
            s_model, r_model = fit_pair(pool, llm)
            predictions[f"{year}/{span}"] = {
                FIRST: s_model.predict(test),
                SECOND: r_model.predict(test),
            }
            entry = compare(test, *predictions[f"{year}/{span}"].values())
            walk["years"][str(year)][span] = entry | {"train_count": len(pool)}
        log(f"{year}: 3y {walk['years'][str(year)]['3y'][H4]['macro_f1_difference']}")
    stacked = [row for year in YEARS for row in by_year[year]]
    for span in SPANS:
        merged = {
            name: np.concatenate([predictions[f"{year}/{span}"][name] for year in YEARS])
            for name in (FIRST, SECOND)
        }
        walk["pooled"][span] = compare(stacked, merged[FIRST], merged[SECOND]) | {
            "years_positive": sum(
                walk["years"][str(year)][span][H4]["macro_f1_difference"] > 0 for year in YEARS
            )
        }
    report["walk_forward"] = walk
    log(f"walk-forward 3y {walk['pooled']['3y'][H4]['ci95']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        f"{k}/{name}": v for k, values in predictions.items() for name, v in values.items()
    }
    np.savez_compressed(args.output_dir / "walk_forward_predictions.npz", **arrays)

    # 교란 제외 부분집합(3년)
    confounded, _ = event_confounded(args.dataset_dir)
    moves = market_moves(args.dataset_dir)
    busy: set[str] = set()
    moving: set[tuple[str, str]] = set()
    for year in YEARS:
        counts = Counter(row["effective_trade_date"] for row in by_year[year])
        busy |= top_days(dict(counts), BUSY_SHARE)
        by_market: dict[str, dict[str, float]] = defaultdict(dict)
        for (market, day), value in moves.items():
            if day[:4] == str(year):
                by_market[market][day] = abs(value)
        for market, values in by_market.items():
            moving |= {(market, day) for day in top_days(values, MOVE_SHARE)}
    masks = {
        "no_strict_confounded": [not row["strict_confounded"] for row in stacked],
        "no_busy_days": [row["effective_trade_date"] not in busy for row in stacked],
        "no_market_move_days": [
            (row["market"], row["effective_trade_date"]) not in moving for row in stacked
        ],
        "no_event_confounded": [
            (row["rcept_no"], row["stock_code"]) not in confounded for row in stacked
        ],
    }
    merged3 = {
        name: np.concatenate([predictions[f"{year}/3y"][name] for year in YEARS])
        for name in (FIRST, SECOND)
    }
    report["confound"] = {}
    for name, mask in masks.items():
        keep = np.array(mask)
        picked = [row for row, flag in zip(stacked, keep, strict=True) if flag]
        report["confound"][name] = compare(picked, merged3[FIRST][keep], merged3[SECOND][keep])
        log(f"confound {name} {report['confound'][name][H4]['ci95']}")

    # 규모·업종 조정 라벨(1차 설정, Test)
    arrays = price_arrays(args.dataset_dir / "prices_daily.parquet")
    starts = np.flatnonzero(~arrays["same_stock"])
    ends = np.append(starts[1:], len(arrays["codes"]))
    bounds = {str(arrays["codes"][s]): (int(s), int(e)) for s, e in zip(starts, ends, strict=True)}
    groups = {
        "market": None,
        "size5": size_groups(arrays, args.krx_root),
        "industry2": industry_groups(arrays, args.industry),
    }
    test_rows = [row for row in rows if row["split"] == "TEST"]
    needed = pool_first + test_rows
    for name in DEFINITIONS:
        abnormal, _ = group_mean_adjusted(arrays, groups[name])
        panel = SimpleNamespace(bounds=bounds, days=arrays["days"], abnormal=abnormal)
        for row in needed:
            reaction = event_reactions(
                panel,  # type: ignore[arg-type]  # bounds·days·abnormal만 쓴다
                row["stock_code"],
                row["effective_trade_date"],
            )
            row.setdefault("by_definition", {})[name] = reaction.get(1)
    s_test = s_llm.predict(test_rows)
    report["factor"] = {}
    for name in DEFINITIONS:
        for row in needed:
            row["reactions"] = {1: row["by_definition"][name]} if row["by_definition"][name] else {}
        pool = relabel(pool_first, 1, 1.0, True)
        r_model = LinearModel("full").fit(pool, [row["label"] for row in pool])
        kept = [i for i, row in enumerate(test_rows) if row["reactions"]]
        subset = relabel([test_rows[i] for i in kept], 1, 1.0, True)
        report["factor"][name] = compare(subset, s_test[kept], r_model.predict(subset)) | {
            "train_count": len(pool)
        }
        log(f"factor {name} {report['factor'][name][H4]['ci95']}")

    # TEST 표본에서 LLM 감성과 반응 라벨의 일치
    test_pool = [row for row in test_rows if sample.get(key(row)) == "TEST" and key(row) in llm]
    report["agreement_test_sample"] = agreement_block(
        [(llm[key(row)], row["label"]) for row in test_pool], seed=20261213
    ) | {"llm_label_counts": dict(Counter(llm[key(row)] for row in test_pool))}
    report["agreement_test_sample"]["directional_precision"] = {
        label: round(
            float(np.mean([row["label"] == label for row in test_pool if llm[key(row)] == label])),
            4,
        )
        for label in ("NEGATIVE", "POSITIVE")
        if any(llm[key(row)] == label for row in test_pool)
    }

    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    log("done")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
