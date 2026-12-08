"""2차 로드맵 1단계: 라벨 정의를 바꿔도 H1·H4 결론이 유지되는지 본다.

표본·분할·학습 기간(1차 6단계에서 고른 기간)·모델 설정은 1차와 같고, 라벨 정의만 바꾼다.
감성 모델(S-finbert, S-silver) 예측은 라벨과 무관하므로 한 번만 계산하고,
반응 라벨 모델(R-full, R-same-n)만 정의마다 다시 학습한다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_feasibility import MIN_PRE_OBSERVATIONS, PRE_WINDOW, PricePanel, evaluate
from scripts.dira_main import (
    _RCEPT_NO,
    DEFAULT_DATASET,
    DEFAULT_FINBERT,
    DEFAULT_SILVER,
    DEFAULT_SILVER_FULL,
    SAME_N_SEED,
    LinearModel,
    finbert_sentiment,
    in_window,
    load_rows,
    paired_bootstrap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 이름: (반응 구간 끝 t+k의 k, 임계, 표준화 여부)
DEFINITIONS: dict[str, tuple[int, float, bool]] = {
    "base_k1_t1.0": (1, 1.0, True),
    "k1_t0.5": (1, 0.5, True),
    "k1_t1.5": (1, 1.5, True),
    "k0_t1.0": (0, 1.0, True),
    "k2_t1.0": (2, 1.0, True),
    "k5_t1.0": (5, 1.0, True),
    "raw_k1_2pct": (1, 0.02, False),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--selection", type=Path, default=PROJECT_ROOT / "reports/dira-main/validation.json"
    )
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    parser.add_argument("--silver-full", type=Path, default=DEFAULT_SILVER_FULL)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step1/report.json"
    )
    args = parser.parse_args()

    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    rows = load_rows(args.dataset_dir, drop_test=False)
    panel = PricePanel(args.dataset_dir / "prices_daily.parquet")
    for row in rows:
        row["reactions"] = event_reactions(panel, row["stock_code"], row["effective_trade_date"])
    train_all = [row for row in rows if row["split"] == "TRAIN" and in_window(row, window)]
    evaluation = {
        "validation": [row for row in rows if row["split"] == "VALIDATION"],
        "test": [row for row in rows if row["split"] == "TEST"],
    }
    log(f"window {window} train {len(train_all)}")

    silver = load_jsonl_payloads(args.silver)
    silver_body = {
        str(row["rcept_no"]): str(row["full_content"])
        for row in load_jsonl_payloads(args.silver_full)
    }
    silver_rows = []
    for row in silver:
        match = _RCEPT_NO.search(str(row.get("source_url") or row.get("canonical_url")))
        body = silver_body.get(match.group(1) if match else "", "")
        silver_rows.append({"heading": f"{row['title']} {row['snippet']}", "body": body})
    silver_model = LinearModel("full").fit(silver_rows, [str(row["sentiment"]) for row in silver])
    sentiment = {
        name: {
            "S-silver": silver_model.predict(part),
            "S-finbert": finbert_sentiment(part, args.finbert_dir),
        }
        for name, part in evaluation.items()
    }
    log("sentiment predictions done")

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap2-step1/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "window": window,
        "definitions": {},
    }
    for name, (k, threshold, standardized) in DEFINITIONS.items():
        train = relabel(train_all, k, threshold, standardized)
        labels = [row["label"] for row in train]
        full = LinearModel("full+type+meta").fit(train, labels)
        matched = random.Random(SAME_N_SEED).sample(train, len(silver))  # noqa: S311
        same_n = LinearModel("full").fit(matched, [row["label"] for row in matched])
        entry: dict[str, Any] = {
            "k": k,
            "threshold": threshold,
            "standardized": standardized,
            "train_count": len(train),
            "train_label_distribution": dict(Counter(labels)),
        }
        for part_name, part in evaluation.items():
            kept = [i for i, row in enumerate(part) if row["reactions"].get(k) is not None]
            subset = relabel([part[i] for i in kept], k, threshold, standardized)
            probabilities = {
                "R-full": full.predict(subset),
                "R-same-n": same_n.predict(subset),
                "S-finbert": sentiment[part_name]["S-finbert"][kept],
                "S-silver": sentiment[part_name]["S-silver"][kept],
            }
            entry[part_name] = {
                "n": len(subset),
                "label_distribution": dict(Counter(row["label"] for row in subset)),
                "models": {
                    model: {
                        key: value
                        for key, value in evaluate(subset, values).items()
                        if key in {"macro_f1", "spearman_score_vs_scar"}
                    }
                    for model, values in probabilities.items()
                },
                "H1_R-full_vs_S-finbert": paired_bootstrap(
                    subset, probabilities["S-finbert"], probabilities["R-full"]
                ),
                "H4_R-same-n_vs_S-silver": paired_bootstrap(
                    subset, probabilities["S-silver"], probabilities["R-same-n"]
                ),
            }
        report["definitions"][name] = entry
        log(
            f"{name}: test H1 {entry['test']['H1_R-full_vs_S-finbert']['ci95']} "
            f"H4 {entry['test']['H4_R-same-n_vs_S-silver']['ci95']}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


def event_reactions(
    panel: PricePanel, stock_code: str, trade_date: str
) -> dict[int, dict[str, float]]:
    """k마다 CAR[t,t+k]와 SCAR. σ_pre는 1차와 같이 t-61..t-2 초과수익의 표준편차."""
    bounds = panel.bounds.get(stock_code)
    if bounds is None:
        return {}
    start, end = bounds
    target = (date.fromisoformat(trade_date) - date(1970, 1, 1)).days
    index = start + int(np.searchsorted(panel.days[start:end], target))
    if index >= end or panel.days[index] != target or index - PRE_WINDOW - 1 < start:
        return {}
    pre = panel.abnormal[index - PRE_WINDOW - 1 : index - 1]
    pre = pre[np.isfinite(pre)]
    if len(pre) < MIN_PRE_OBSERVATIONS:
        return {}
    sigma = float(np.std(pre, ddof=1))
    if sigma <= 0:
        return {}
    output = {}
    for k in sorted({k for k, _, _ in DEFINITIONS.values()}):
        if index + k >= end:
            continue
        window = panel.abnormal[index : index + k + 1]
        if not np.all(np.isfinite(window)):
            continue
        car = float(window.sum())
        output[k] = {"car": car, "scar": car / (sigma * math.sqrt(k + 1))}
    return output


def relabel(
    rows: list[dict[str, Any]], k: int, threshold: float, standardized: bool
) -> list[dict[str, Any]]:
    """정의에 맞춘 라벨과 반응 값(scar 자리)을 넣은 사본. 반응 값이 없는 행은 뺀다."""
    output = []
    for row in rows:
        reaction = row["reactions"].get(k)
        if reaction is None:
            continue
        value = reaction["scar"] if standardized else reaction["car"]
        label = (
            "NEGATIVE" if value <= -threshold else "POSITIVE" if value >= threshold else "NEUTRAL"
        )
        output.append(row | {"scar": value, "label": label})
    return output


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
