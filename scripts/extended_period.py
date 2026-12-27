"""6차 로드맵: 표본 기간 확장(2010 ~ 2014년)의 확인 규칙과 요약.

check: 확장 데이터셋이 기존 표본과 맞는지 확인하고 표본 구성을 적는다(1단계).
summary: 확장 순차 평가(2011 ~ 2017년)의 판정과 보조 값을 낸다(2단계).
설계는 docs/ROADMAP6.md에 있다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.dira_feasibility import (
    PricePanel,
    build_events,
    evaluate,
    is_material,
    normalize_report_type,
)
from scripts.dira_main import DEFAULT_DATASET, paired_bootstrap
from scripts.event_time import DEFAULT_TIMES, attach_event_reactions, load_times

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXT_DATASET = PROJECT_ROOT / "data/k_dira/ext2010"
EXT_UNTIL = "20141231"
OVERLAP = ("20150201", "20150531")
RECHECK_YEARS = ("2015", "2016", "2017")
REACTION_KEYS = ("car", "scar", "sigma_pre", "ar_prev", "momentum_20", "log_liquidity_20")
TOLERANCE = 1e-9
RULES = ("rule2_reactions_2015_2017_on_ext_panel", "rule3_overlap_2015")
SPAN = "3y"
COMPARISONS = {
    "H1_R-full_vs_S-finbert": ("S-finbert", "R-full"),
    "H2_R-full_vs_R-title": ("R-title", "R-full"),
}
MODELS = ("R-full", "R-title", "R-type", "S-finbert")
EXT_YEARS = tuple(range(2011, 2018))
NEAR_FULL_YEARS = tuple(range(2013, 2018))
MAIN_YEARS = tuple(range(2018, 2026))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    check.add_argument("--ext-dataset-dir", type=Path, default=EXT_DATASET)
    check.add_argument("--times-dir", type=Path, default=DEFAULT_TIMES)
    check.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap6/step1")
    summary = commands.add_parser("summary")
    summary.add_argument("--ext-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap6/step2")
    summary.add_argument("--main-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    args = parser.parse_args()
    if args.command == "check":
        run_check(args)
    else:
        run_summary(args)


# --- 1단계: 확인 규칙과 표본 구성 ---


def labelled(
    dataset_dir: Path, panel: PricePanel, times: dict[str, tuple[str, str]]
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    """본문 없이 사건일 기준 라벨만 붙인 표본. 분석 표본과 같은 공시가 남는다."""
    events, funnel = build_events(dataset_dir)
    events = [event for event in events if event["split"] in {"TRAIN", "VALIDATION"}]
    for event in events:
        event.pop("text", None)
    rows, dropped = attach_event_reactions(events, panel, times)
    return rows, dropped, funnel


def recheck_reactions(rows: list[dict[str, Any]], panel: PricePanel) -> dict[str, Any]:
    """기존 표본의 반응을 다른 시세 패널로 다시 계산해 견준다(확인 규칙 2)."""
    missing = label_changed = 0
    worst = dict.fromkeys(REACTION_KEYS, 0.0)
    for row in rows:
        again = panel.event(row["stock_code"], row["effective_trade_date"])
        if again is None:
            missing += 1
            continue
        for key in REACTION_KEYS:
            worst[key] = max(worst[key], abs(float(again[key]) - float(row[key])))
        if (again["scar"] >= 1) != (row["scar"] >= 1) or (again["scar"] <= -1) != (
            row["scar"] <= -1
        ):
            label_changed += 1
    return {
        "n": len(rows),
        "missing_in_ext_panel": missing,
        "label_changed": label_changed,
        "max_abs_difference": worst,
        "passed": missing == 0 and label_changed == 0 and max(worst.values()) <= TOLERANCE,
    }


def overlap_check(
    main_rows: list[dict[str, Any]], ext_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """겹치는 접수 기간의 표본과 라벨이 같은지 본다(확인 규칙 3)."""

    def inside(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            row["rcept_no"]: row for row in rows if OVERLAP[0] <= row["rcept_no"][:8] <= OVERLAP[1]
        }

    first, second = inside(main_rows), inside(ext_rows)
    common = sorted(set(first) & set(second))
    label_changed = [key for key in common if first[key]["label"] != second[key]["label"]]
    worst = max((abs(first[key]["scar"] - second[key]["scar"]) for key in common), default=0.0)
    only_main, only_ext = sorted(set(first) - set(second)), sorted(set(second) - set(first))
    return {
        "filing_range": list(OVERLAP),
        "main_n": len(first),
        "ext_n": len(second),
        "common": len(common),
        "only_in_main": only_main[:20],
        "only_in_main_count": len(only_main),
        "only_in_ext": only_ext[:20],
        "only_in_ext_count": len(only_ext),
        "label_changed": len(label_changed),
        "max_abs_scar_difference": worst,
        "passed": not only_main and not only_ext and not label_changed and worst <= TOLERANCE,
    }


def composition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_year: dict[str, Counter[str]] = {}
    for row in rows:
        by_year.setdefault(row["effective_trade_date"][:4], Counter())[row["label"]] += 1
    return {
        "n": len(rows),
        "stocks": len({row["stock_code"] for row in rows}),
        "label_share": _share(Counter(row["label"] for row in rows)),
        "session_share": _share(Counter(row["session"] for row in rows)),
        "market_share": _share(Counter(row["market"] for row in rows)),
        "has_full_text_share": round(float(np.mean([row["has_full_text"] for row in rows])), 4),
        "by_event_year": {
            year: {"n": sum(count.values()), "label_share": _share(count)}
            for year, count in sorted(by_year.items())
        },
    }


def type_table(early: list[dict[str, Any]], later: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """두 기간의 유형 비중. 어느 한쪽에서 비중 순위 25위 안에 드는 유형만 적는다."""
    first, second = (Counter(row["report_type"] for row in rows) for rows in (early, later))
    names = {name for count in (first, second) for name, _ in count.most_common(25)}
    table = [
        {
            "report_type": name,
            "early_n": first[name],
            "early_share": round(first[name] / len(early), 4),
            "later_n": second[name],
            "later_share": round(second[name] / len(later), 4),
        }
        for name in names
    ]
    return sorted(table, key=lambda row: -row["early_n"])


def unmatched_types(dataset_dir: Path, until: str, top: int = 40) -> list[dict[str, Any]]:
    """중요 공시 규칙에 걸리지 않은 유형 가운데 건수가 많은 것. 옛 서식명 점검용이다."""
    documents = pq.read_table(
        dataset_dir / "documents.parquet", columns=["document_id", "snippet", "source_url"]
    ).to_pylist()
    primary = set(
        pq.read_table(
            dataset_dir / "document_entities.parquet",
            columns=["document_id"],
            filters=pc.field("relation") == "PRIMARY",
        )
        .column("document_id")
        .to_pylist()
    )
    counts: Counter[str] = Counter()
    for document in documents:
        if document["document_id"] not in primary:
            continue
        if str(document["source_url"])[-14:-6] > until:
            continue
        report_type, corrected = normalize_report_type(str(document["snippet"]))
        if corrected or is_material(report_type):
            continue
        counts[report_type] += 1
    return [{"report_type": name, "n": count} for name, count in counts.most_common(top)]


def run_check(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    times = load_times(args.times_dir)
    log(f"times loaded {len(times)}")
    ext_panel = PricePanel(args.ext_dataset_dir / "prices_daily.parquet")
    main_panel = PricePanel(args.dataset_dir / "prices_daily.parquet")
    log("panels loaded")
    main_rows, _, _ = labelled(args.dataset_dir, main_panel, times)
    del main_panel
    ext_rows, _, ext_funnel = labelled(args.ext_dataset_dir, ext_panel, times)
    log(f"rows main {len(main_rows)}, ext {len(ext_rows)}")

    early_events, _ = build_events(args.ext_dataset_dir)
    early_events = [event for event in early_events if event["rcept_no"][:8] <= EXT_UNTIL]
    for event in early_events:
        event.pop("text", None)
    early, dropped = attach_event_reactions(early_events, ext_panel, times)
    later = [row for row in main_rows if row["effective_trade_date"][:4] in RECHECK_YEARS]

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap6-step1/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "rule2_reactions_2015_2017_on_ext_panel": recheck_reactions(later, ext_panel),
        "rule3_overlap_2015": overlap_check(main_rows, ext_rows),
        "ext_funnel": ext_funnel,
        "early_events_before_labels": len(early_events),
        "early_dropped": dropped,
        "early_sample": composition(early),
        "later_sample_2015_2017": composition(later),
        "types_early_vs_2015_2017": type_table(early, later),
        "unmatched_types_early": unmatched_types(args.ext_dataset_dir, EXT_UNTIL),
    }
    _write(args.output_dir / "report.json", report)
    for name in RULES:
        log(f"{name}: passed={report[name]['passed']}")
    log(f"early sample {len(early)}, dropped {dropped}")
    if not all(report[name]["passed"] for name in RULES):
        raise SystemExit("확인 규칙이 어긋났습니다. report.json을 보고 원인을 찾습니다.")


# --- 2단계: 판정과 보조 값 ---


def stacked(
    directory: Path, years: tuple[int, ...]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows = [row for row in _read_jsonl(directory / "rows.jsonl") if row["year"] in years]
    saved = np.load(directory / "predictions.npz")
    predictions = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in years]) for name in MODELS
    }
    if any(len(values) != len(rows) for values in predictions.values()):
        raise SystemExit(f"{directory}: 예측과 표본의 건수가 다릅니다.")
    return rows, predictions


def pooled_entry(rows: list[dict[str, Any]], predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "trading_days": len({row["effective_trade_date"] for row in rows}),
        "models": {
            name: {
                key: evaluate(rows, values)[key] for key in ("macro_f1", "spearman_score_vs_scar")
            }
            for name, values in predictions.items()
        },
        "comparisons": {
            name: paired_bootstrap(rows, predictions[first], predictions[second])
            for name, (first, second) in COMPARISONS.items()
        },
    }


def year_counts(report: dict[str, Any], comparison: str) -> dict[str, Any]:
    entries = {
        year: entry["spans"][SPAN]["comparisons"][comparison]
        for year, entry in report["years"].items()
    }
    return {
        "by_year": {
            year: {"difference": entry["macro_f1_difference"], "ci95": entry["ci95"]}
            for year, entry in entries.items()
        },
        "positive_years": sum(entry["macro_f1_difference"] > 0 for entry in entries.values()),
        "supported_years": sum(entry["ci95"][0] > 0 for entry in entries.values()),
        "years": len(entries),
    }


def run_summary(args: argparse.Namespace) -> None:
    ext_report = json.loads((args.ext_dir / "report.json").read_text("utf-8"))
    ext_rows, ext_predictions = stacked(args.ext_dir, EXT_YEARS)
    main_rows, main_predictions = stacked(args.main_dir, MAIN_YEARS)
    near_rows, near_predictions = stacked(args.ext_dir, NEAR_FULL_YEARS)
    log("predictions loaded")
    whole = pooled_entry(ext_rows, ext_predictions)
    log("2011-2017 done")
    near = pooled_entry(near_rows, near_predictions)
    log("2013-2017 done")
    combined = pooled_entry(
        ext_rows + main_rows,
        {name: np.concatenate([ext_predictions[name], main_predictions[name]]) for name in MODELS},
    )
    log("2011-2025 done")
    summary: dict[str, Any] = {
        "schema_version": "k-dira-roadmap6-step2-summary/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "span": SPAN,
        "train_counts": {
            year: entry["spans"][SPAN]["train_count"] for year, entry in ext_report["years"].items()
        },
        "main_2011_2017": whole,
        "near_full_2013_2017": near,
        "combined_2011_2025": combined,
        "years": {name: year_counts(ext_report, name) for name in COMPARISONS},
        "verdict": {
            name: {
                "difference": whole["comparisons"][name]["macro_f1_difference"],
                "ci95": whole["comparisons"][name]["ci95"],
                "supported": whole["comparisons"][name]["ci95"][0] > 0,
            }
            for name in COMPARISONS
        },
    }
    _write(args.ext_dir / "summary.json", summary)
    for name, entry in summary["verdict"].items():
        log(f"{name}: {entry['difference']} {entry['ci95']} supported={entry['supported']}")


def _share(count: Counter[str]) -> dict[str, float]:
    total = sum(count.values())
    return {name: round(value / total, 4) for name, value in sorted(count.items())}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", "utf-8")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
