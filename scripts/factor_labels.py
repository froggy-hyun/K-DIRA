"""3차 로드맵 1단계: 규모·업종이 같은 종목으로 조정한 반응 라벨에서도 H1·H4가 유지되는가.

1차 PricePanel과 같은 수익률(수정종가, |수익률| > 35%는 제외)에서 빼는 기준만 바꾼다.
- market: 같은 시장 동일가중(1차 기준, 재현 확인용)
- size5: 같은 시장에서 전 거래일 시가총액 5분위가 같은 종목의 동일가중
- industry2: 같은 시장·같은 업종(KSIC 앞 2자리) 종목의 동일가중
묶음 종목이 그날 MIN_GROUP 미만이면 시장 동일가중을 쓴다. 평가 틀은 2차 1단계와 같다.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kdira.jsonl import load_jsonl_payloads
from kdira.krx import KRX_MARKET_ENDPOINTS, read_krx_daily
from scripts.dira_feasibility import evaluate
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
from scripts.label_robustness import event_reactions, relabel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_GROUP = 10
SIZE_BINS = 5
RETURN_CAP = 0.35
DEFINITIONS = ("market", "size5", "industry2")


def price_arrays(path: Path) -> dict[str, np.ndarray]:
    """PricePanel과 같은 정렬·수익률 계산."""
    table = pq.read_table(path, columns=["stock_code", "trade_date", "market", "adjusted_close"])
    table = table.set_column(
        1,
        "trade_date",
        pc.cast(pc.strptime(table.column("trade_date"), format="%Y-%m-%d", unit="s"), pa.date32()),
    )
    table = table.sort_by([("stock_code", "ascending"), ("trade_date", "ascending")])
    codes = table.column("stock_code").to_numpy(zero_copy_only=False).astype(str)
    days = table.column("trade_date").cast(pa.int32()).to_numpy()
    adjusted = table.column("adjusted_close").to_numpy(zero_copy_only=False).astype(float)
    markets = table.column("market").to_numpy(zero_copy_only=False).astype(str)
    same_stock = np.zeros(len(codes), dtype=bool)
    same_stock[1:] = codes[1:] == codes[:-1]
    previous = np.roll(adjusted, 1)
    valid = same_stock & (adjusted > 0) & (previous > 0)
    returns = np.full(len(codes), np.nan)
    returns[valid] = adjusted[valid] / previous[valid] - 1
    returns[np.abs(returns) > RETURN_CAP] = np.nan
    return {
        "codes": codes,
        "days": days,
        "markets": np.unique(markets, return_inverse=True)[1],
        "market_names": np.unique(markets),
        "returns": returns,
        "same_stock": same_stock,
    }


def group_mean_adjusted(
    arrays: dict[str, np.ndarray], group: np.ndarray | None
) -> tuple[np.ndarray, float]:
    """returns − 묶음 평균. group이 None이면 시장 평균. 시장 평균으로 대신한 비율도 돌려준다."""
    returns, markets = arrays["returns"], arrays["markets"]
    day = arrays["days"] - arrays["days"].min()
    span = int(day.max()) + 1
    finite = np.isfinite(returns)

    def means(key: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = int(key.max()) + 1
        sums = np.bincount(key[use], weights=returns[use], minlength=size)
        counts = np.bincount(key[use], minlength=size)
        mean = np.divide(sums, counts, out=np.full(size, np.nan), where=counts > 0)
        return mean, counts

    market_key = markets * span + day
    market_mean, _ = means(market_key, finite)
    benchmark = market_mean[market_key]
    if group is None:
        return returns - benchmark, 0.0
    has_group = group >= 0
    groups = int(group.max()) + 1
    key = (markets * groups + np.where(has_group, group, 0)) * span + day
    group_mean, counts = means(key, finite & has_group)
    usable = has_group & (counts[key] >= MIN_GROUP)
    benchmark = np.where(usable, group_mean[key], benchmark)
    fallback = float(np.mean(~usable[finite]))
    return returns - benchmark, fallback


def size_groups(arrays: dict[str, np.ndarray], krx_root: Path) -> np.ndarray:
    """전 거래일 시가총액의 시장·일자 안 5분위(0 ~ 4). 없으면 −1."""
    cap_codes, cap_days, cap_values = [], [], []
    for market in KRX_MARKET_ENDPOINTS:
        for bas_dd, rows in read_krx_daily(krx_root, market):
            day = (datetime.strptime(bas_dd, "%Y%m%d").date().toordinal()) - 719163
            for row in rows:
                value = str(row.get("MKTCAP", "")).replace(",", "").strip()
                if value and value != "-" and float(value) > 0:
                    cap_codes.append(str(row.get("ISU_CD", "")).strip())
                    cap_days.append(day)
                    cap_values.append(float(value))
    codes = np.concatenate([arrays["codes"], np.array(cap_codes)])
    code_id = np.unique(codes, return_inverse=True)[1]
    panel_key = code_id[: len(arrays["codes"])].astype(np.int64) * 100000 + arrays["days"]
    cap_key = code_id[len(arrays["codes"]) :].astype(np.int64) * 100000 + np.array(cap_days)
    order = np.argsort(cap_key)
    cap_key, cap_sorted = cap_key[order], np.array(cap_values)[order]
    position = np.clip(np.searchsorted(cap_key, panel_key), 0, len(cap_key) - 1)
    cap = np.where(cap_key[position] == panel_key, cap_sorted[position], np.nan)
    prior = np.where(arrays["same_stock"], np.roll(cap, 1), np.nan)

    day = arrays["days"] - arrays["days"].min()
    key = arrays["markets"] * (int(day.max()) + 1) + day
    valid = np.flatnonzero(np.isfinite(prior))
    ranked = valid[np.lexsort((prior[valid], key[valid]))]
    sorted_key = key[ranked]
    starts = np.searchsorted(sorted_key, sorted_key, side="left")
    ends = np.searchsorted(sorted_key, sorted_key, side="right")
    rank = np.arange(len(ranked)) - starts
    group = np.full(len(prior), -1, dtype=np.int64)
    group[ranked] = (rank * SIZE_BINS) // (ends - starts)
    return group


def industry_groups(arrays: dict[str, np.ndarray], industry_csv: Path) -> np.ndarray:
    with industry_csv.open(encoding="utf-8") as handle:
        industry = {
            row["stock_code"]: row["induty_code"][:2]
            for row in csv.DictReader(handle)
            if len(row["induty_code"]) >= 2
        }
    names = sorted(set(industry.values()))
    index = {name: i for i, name in enumerate(names)}
    unique_codes, inverse = np.unique(arrays["codes"], return_inverse=True)
    per_code = np.array([index.get(industry.get(str(code), ""), -1) for code in unique_codes])
    return np.asarray(per_code[inverse], dtype=np.int64)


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
    parser.add_argument("--finbert-dir", type=Path, default=DEFAULT_FINBERT)
    parser.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    parser.add_argument("--silver-full", type=Path, default=DEFAULT_SILVER_FULL)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step1/report.json"
    )
    args = parser.parse_args()

    arrays = price_arrays(args.dataset_dir / "prices_daily.parquet")
    starts = np.flatnonzero(~arrays["same_stock"])
    ends = np.append(starts[1:], len(arrays["codes"]))
    bounds = {str(arrays["codes"][s]): (int(s), int(e)) for s, e in zip(starts, ends, strict=True)}
    groups = {
        "market": None,
        "size5": size_groups(arrays, args.krx_root),
        "industry2": industry_groups(arrays, args.industry),
    }
    log("price arrays ready")

    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    rows = load_rows(args.dataset_dir, drop_test=False)
    rows = [
        row
        for row in rows
        if row["split"] in {"VALIDATION", "TEST"}
        or (row["split"] == "TRAIN" and in_window(row, window))
    ]
    fallback: dict[str, float] = {}
    for name in DEFINITIONS:
        abnormal, fallback[name] = group_mean_adjusted(arrays, groups[name])
        panel = SimpleNamespace(bounds=bounds, days=arrays["days"], abnormal=abnormal)
        for row in rows:
            reaction = event_reactions(
                panel,  # type: ignore[arg-type]  # bounds·days·abnormal만 쓴다
                row["stock_code"],
                row["effective_trade_date"],
            )
            row.setdefault("by_definition", {})[name] = reaction.get(1)
        log(f"{name}: reactions done, fallback {fallback[name]:.4f}")
    mismatched = sum(
        1
        for row in rows
        if row["by_definition"]["market"] is None
        or not np.isclose(row["by_definition"]["market"]["scar"], float(row["scar"]), atol=1e-4)
    )
    if mismatched:
        raise SystemExit(f"market 정의가 1차 SCAR와 다른 행 {mismatched}건")

    train_all = [row for row in rows if row["split"] == "TRAIN"]
    evaluation = {
        "validation": [row for row in rows if row["split"] == "VALIDATION"],
        "test": [row for row in rows if row["split"] == "TEST"],
    }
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
        "schema_version": "k-dira-roadmap3-step1/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "window": window,
        "min_group": MIN_GROUP,
        "benchmark_fallback_share": {k: round(v, 4) for k, v in fallback.items()},
        "definitions": {},
    }
    for name in DEFINITIONS:
        for row in rows:
            row["reactions"] = {1: row["by_definition"][name]} if row["by_definition"][name] else {}
        train = relabel(train_all, 1, 1.0, True)
        labels = [row["label"] for row in train]
        full = LinearModel("full+type+meta").fit(train, labels)
        matched = random.Random(SAME_N_SEED).sample(train, len(silver))  # noqa: S311
        same_n = LinearModel("full").fit(matched, [row["label"] for row in matched])
        entry: dict[str, Any] = {
            "train_count": len(train),
            "train_label_distribution": dict(Counter(labels)),
        }
        for part_name, part in evaluation.items():
            kept = [i for i, row in enumerate(part) if row["reactions"]]
            subset = relabel([part[i] for i in kept], 1, 1.0, True)
            base_labels = [part[i]["label"] for i in kept]
            probabilities = {
                "R-full": full.predict(subset),
                "R-same-n": same_n.predict(subset),
                "S-finbert": sentiment[part_name]["S-finbert"][kept],
                "S-silver": sentiment[part_name]["S-silver"][kept],
            }
            entry[part_name] = {
                "n": len(subset),
                "label_distribution": dict(Counter(row["label"] for row in subset)),
                "agreement_with_base_label": round(
                    float(
                        np.mean([r["label"] == b for r, b in zip(subset, base_labels, strict=True)])
                    ),
                    4,
                ),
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


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
