"""3차 로드맵 5단계: 공시 접수 시각으로 t를 보정한 라벨로 같은 예측을 다시 채점한다.

장 마감 뒤(또는 휴장일)에 나온 공시는 다음 거래일을 t로 둔다. 예측값은 그대로 두고
정답만 기존 라벨(접수일 = t)과 보정 라벨로 바꿔 모델 간 차이가 얼마나 달라지는지 본다.

    uv run python -m scripts.time_correction            # 1차: Validation·Test
    uv run python -m scripts.time_correction --stage 2  # 2차: 순차 평가 2018 ~ 2025년

1차(저장한 예측, 재학습 없음)
- H1 ~ H3: reports/dira-main/test-predictions.jsonl에 저장한 예측
- H4: 4단계와 같은 방법으로 다시 맞춘 S-llm·R-same-n(TF-IDF라 결과가 같다)
2차
- 순차 평가에서 저장한 예측(2차 2단계, 3차 4단계)을 보정 라벨로 채점
- 보정 라벨로 다시 가르친 R-full, R-same-n을 보정 라벨로 채점(학습 기간 3년)
"""

from __future__ import annotations

import argparse
import json
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from kdira.jsonl import load_jsonl_payloads
from scripts.dira_feasibility import LABELS, PricePanel, evaluate, reaction_label
from scripts.dira_main import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    DEFAULT_DATASET,
    HYPOTHESES,
    LinearModel,
    in_window,
    load_rows,
    paired_bootstrap,
)
from scripts.sentiment_llm import OUT_DIR as LLM_DIR
from scripts.sentiment_llm_eval import FIRST, H4, SECOND, fit_pair, key
from scripts.walk_forward import SPANS, YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMES = PROJECT_ROOT / "data/raw/dart_times"
MARKET_OPEN = time(9, 0)
MARKET_CLOSE = time(15, 30)
# 민감도: 종가 단일가 매매가 시작하는 15:20 이후를 장후로 본다.
EARLY_CLOSE = time(15, 20)
SAVED_MODELS = ("R-type", "R-title", "R-full", "R-bert", "S-finbert")
PAIRS = dict(HYPOTHESES) | {H4: (FIRST, SECOND)}
H1 = "H1_reaction_full_vs_finbert"
RETRAIN_SPAN = "3y"


def load_times(root: Path) -> dict[str, tuple[str, str]]:
    """접수번호 → (화면 날짜, 시각). 접수일 이하인 화면 가운데 가장 이른 것."""
    best: dict[str, tuple[str, str]] = {}
    for path in sorted(root.glob("*/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["listed"] > row["rcept_dt"]:
                continue
            candidate = (row["listed"], row["time"])
            if row["rcept_no"] not in best or candidate < best[row["rcept_no"]]:
                best[row["rcept_no"]] = candidate
    return best


def trading_calendar(panel: PricePanel) -> list[date]:
    return [date(1970, 1, 1) + timedelta(days=int(day)) for day in np.unique(panel.days)]


def corrected_date(listed: str, clock: str, close: time, trading: list[date]) -> tuple[str, str]:
    """시각 구분과 보정한 t. 장전·장중은 그날, 장후·휴장일은 다음 거래일."""
    day = date.fromisoformat(listed)
    moment = time.fromisoformat(clock)
    position = bisect_right(trading, day)
    is_trading = position > 0 and trading[position - 1] == day
    if not is_trading:
        session = "NON_TRADING"
    elif moment < MARKET_OPEN:
        session = "PRE_MARKET"
    elif moment <= close:
        session = "REGULAR"
    else:
        session = "AFTER_CLOSE"
    if session in {"PRE_MARKET", "REGULAR"}:
        return session, listed
    return session, trading[position].isoformat() if position < len(trading) else ""


def correct_rows(
    rows: list[dict[str, Any]],
    times: dict[str, tuple[str, str]],
    panel: PricePanel,
    trading: list[date],
    close: time,
) -> tuple[list[int], list[dict[str, Any]], dict[str, int]]:
    """채점에 쓸 행의 위치, 보정 라벨을 넣은 사본, 빠진 건수."""
    kept: list[int] = []
    corrected: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for index, row in enumerate(rows):
        found = times.get(row["rcept_no"])
        if found is None:
            dropped["time_not_found"] += 1
            continue
        session, new_date = corrected_date(*found, close, trading)
        reaction = panel.event(row["stock_code"], new_date) if new_date else None
        if reaction is None:
            dropped["no_corrected_reaction"] += 1
            continue
        kept.append(index)
        # 붓스트랩 묶음은 기존 t(effective_trade_date) 그대로 둔다.
        # 반응 값과 함께 t 기준 메타 특성(직전 수익률 등)도 보정한 t 기준으로 바뀐다.
        corrected.append(
            row
            | reaction
            | {
                "label": reaction_label(reaction["scar"]),
                "session": session,
                "clock": found[1],
                "listed": found[0],
                "corrected_trade_date": new_date,
            }
        )
    return kept, corrected, dict(dropped)


def change_bootstrap(
    original: list[dict[str, Any]],
    corrected: list[dict[str, Any]],
    first: np.ndarray,
    second: np.ndarray,
) -> dict[str, Any]:
    """(보정 라벨에서의 차이) − (기존 라벨에서의 차이). paired_bootstrap과 같은 추출."""
    expected = {
        "original": np.array([LABELS.index(row["label"]) for row in original]),
        "corrected": np.array([LABELS.index(row["label"]) for row in corrected]),
    }
    classes = (first.argmax(axis=1), second.argmax(axis=1))

    def gap(indices: np.ndarray, name: str) -> float:
        scores = [
            f1_score(
                expected[name][indices],
                predicted[indices],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
            for predicted in classes
        ]
        return float(scores[1] - scores[0])

    everything = np.arange(len(original))
    point = gap(everything, "corrected") - gap(everything, "original")
    by_day: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(original):
        by_day[row["effective_trade_date"]].append(index)
    days = sorted(by_day)
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311  # 재현용 고정 표본추출
    values = []
    for _ in range(BOOTSTRAP_SAMPLES):
        picked = np.array([i for _ in days for i in by_day[rng.choice(days)]])
        values.append(gap(picked, "corrected") - gap(picked, "original"))
    return {
        "change": round(point, 4),
        "ci95": [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)],
    }


def summarize(original: list[dict[str, Any]], corrected: list[dict[str, Any]]) -> dict[str, Any]:
    after = [i for i, row in enumerate(corrected) if row["session"] == "AFTER_CLOSE"]
    changed = [i for i in range(len(original)) if original[i]["label"] != corrected[i]["label"]]
    shift = Counter(
        "same"
        if new["corrected_trade_date"] == old["effective_trade_date"]
        else "later"
        if new["corrected_trade_date"] > old["effective_trade_date"]
        else "earlier"
        for old, new in zip(original, corrected, strict=True)
    )
    return {
        "sessions": dict(Counter(row["session"] for row in corrected)),
        "t_shift": dict(shift),
        "label_changed": len(changed),
        "label_changed_share": round(len(changed) / len(original), 4),
        "label_changed_after_close": sum(1 for i in changed if i in set(after)),
        "label_distribution": {
            "original": dict(Counter(row["label"] for row in original)),
            "corrected": dict(Counter(row["label"] for row in corrected)),
        },
        "transitions": dict(
            Counter(
                f"{old['label']}->{new['label']}"
                for old, new in zip(original, corrected, strict=True)
            )
        ),
    }


def score(
    original: list[dict[str, Any]],
    corrected: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
    pairs: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    models = {}
    for name, values in predictions.items():
        models[name] = {
            part: {
                metric: evaluate(rows, values)[metric]
                for metric in (
                    "macro_f1",
                    "spearman_score_vs_scar",
                    "direction_accuracy_on_directional",
                )
            }
            for part, rows in (("original", original), ("corrected", corrected))
        }
    sessions = np.array([row["session"] for row in corrected])
    subsets = {
        "after_close": np.flatnonzero(sessions == "AFTER_CLOSE"),
        "pre_or_regular": np.flatnonzero(np.isin(sessions, ["PRE_MARKET", "REGULAR"])),
    }
    hypotheses = {}
    for name, (first, second) in pairs.items():
        if first not in predictions or second not in predictions:
            continue
        a, b = predictions[first], predictions[second]
        entry: dict[str, Any] = {
            "first": first,
            "second": second,
            "original": paired_bootstrap(original, a, b),
            "corrected": paired_bootstrap(corrected, a, b),
            "change": change_bootstrap(original, corrected, a, b),
        }
        for subset, indices in subsets.items():
            old = [original[i] for i in indices]
            new = [corrected[i] for i in indices]
            entry[subset] = {
                "n": len(indices),
                "original": paired_bootstrap(old, a[indices], b[indices]),
                "corrected": paired_bootstrap(new, a[indices], b[indices]),
            }
        hypotheses[name] = entry
    return {"models": models, "hypotheses": hypotheses}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--times-dir", type=Path, default=DEFAULT_TIMES)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PROJECT_ROOT / "reports/dira-main/test-predictions.jsonl",
    )
    parser.add_argument(
        "--selection", type=Path, default=PROJECT_ROOT / "reports/dira-main/validation.json"
    )
    parser.add_argument(
        "--walk-forward", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2/predictions.npz"
    )
    parser.add_argument(
        "--walk-forward-llm",
        type=Path,
        default=PROJECT_ROOT / "reports/roadmap3/step4/walk_forward_predictions.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap3/step5")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == 1:
        first_stage(args)
    else:
        second_stage(args)


def llm_labels() -> tuple[dict[str, str], dict[str, str]]:
    labels = {
        row["custom_id"]: row["sentiment"]
        for row in load_jsonl_payloads(LLM_DIR / "labels.jsonl")
        if row.get("sentiment")
    }
    sample = {
        row["custom_id"]: row["split"] for row in load_jsonl_payloads(LLM_DIR / "sample.jsonl")
    }
    return labels, sample


def first_stage(args: argparse.Namespace) -> None:
    times = load_times(args.times_dir)
    log(f"times {len(times)}")
    rows = load_rows(args.dataset_dir, drop_test=False)
    parts = {part: [row for row in rows if row["split"] == part] for part in ("VALIDATION", "TEST")}

    # H4 모델(4단계 1차 설정과 같다)
    llm, sample = llm_labels()
    window = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_window"]
    pool = [
        row
        for row in rows
        if sample.get(key(row)) == "TRAIN" and key(row) in llm and in_window(row, window)
    ]
    s_llm, r_same = fit_pair(pool, llm)
    predictions: dict[str, dict[str, np.ndarray]] = {
        part: {FIRST: s_llm.predict(subset), SECOND: r_same.predict(subset)}
        for part, subset in parts.items()
    }
    saved = {
        f"{row['rcept_no']}-{row['stock_code']}": row
        for row in load_jsonl_payloads(args.predictions)
    }
    for name in SAVED_MODELS:
        predictions["TEST"][name] = np.array([saved[key(row)][name] for row in parts["TEST"]])
    mismatched = sum(saved[key(row)]["label"] != row["label"] for row in parts["TEST"])
    log(f"pool {len(pool)}, saved predictions label mismatch {mismatched}")
    del rows

    panel = PricePanel(args.dataset_dir / "prices_daily.parquet")
    trading = trading_calendar(panel)
    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap3-step5/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "times": {"records": len(times), "saved_prediction_label_mismatch": mismatched},
    }
    for close_name, close in (("close_1530", MARKET_CLOSE), ("close_1520", EARLY_CLOSE)):
        report[close_name] = {}
        for part, subset in parts.items():
            kept, corrected, dropped = correct_rows(subset, times, panel, trading, close)
            original = [subset[i] for i in kept]
            chosen = {name: values[kept] for name, values in predictions[part].items()}
            report[close_name][part.lower()] = (
                {"n_total": len(subset), "n_scored": len(kept), "dropped": dropped}
                | summarize(original, corrected)
                | score(original, corrected, chosen, PAIRS)
            )
            log(f"{close_name} {part}: scored {len(kept)}/{len(subset)}, dropped {dropped}")
            for name, entry in report[close_name][part.lower()]["hypotheses"].items():
                log(
                    f"  {name}: {entry['original']['macro_f1_difference']} "
                    f"-> {entry['corrected']['macro_f1_difference']} "
                    f"{entry['corrected']['ci95']} change {entry['change']}"
                )
            if close_name == "close_1530":
                with (args.output_dir / f"{part.lower()}-timing.jsonl").open(
                    "w", encoding="utf-8"
                ) as file:
                    for old, new in zip(original, corrected, strict=True):
                        payload = {
                            "rcept_no": old["rcept_no"],
                            "stock_code": old["stock_code"],
                            "report_type": old["report_type"],
                            "listed": new["listed"],
                            "clock": new["clock"],
                            "session": new["session"],
                            "t_original": old["effective_trade_date"],
                            "t_corrected": new["corrected_trade_date"],
                            "label_original": old["label"],
                            "label_corrected": new["label"],
                            "scar_original": round(float(old["scar"]), 6),
                            "scar_corrected": round(float(new["scar"]), 6),
                        }
                        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _write(args.output_dir / "report.json", report)
    log("report written")


def second_stage(args: argparse.Namespace) -> None:
    times = load_times(args.times_dir)
    llm, sample = llm_labels()
    rows = [row for row in load_rows(args.dataset_dir, drop_test=False) if row["split"] == "TRAIN"]
    panel = PricePanel(args.dataset_dir / "prices_daily.parquet")
    trading = trading_calendar(panel)
    kept, corrected, dropped = correct_rows(rows, times, panel, trading, MARKET_CLOSE)
    del panel
    fixed = dict(zip(kept, corrected, strict=True))
    log(f"times {len(times)}, train rows {len(rows)}, corrected {len(kept)}, dropped {dropped}")

    by_year: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_year[int(row["effective_trade_date"][:4])].append(index)
    saved = {**np.load(args.walk_forward), **np.load(args.walk_forward_llm)}
    # 저장한 예측은 행 순서로만 맞춰져 있으므로 그때의 행 목록과 순서가 같은지 확인한다.
    listed = [
        (row["rcept_no"], row["stock_code"], row["label"])
        for row in load_jsonl_payloads(args.walk_forward.with_name("rows.jsonl"))
    ]
    current = [
        (rows[index]["rcept_no"], rows[index]["stock_code"], rows[index]["label"])
        for year in YEARS
        for index in by_year[year]
    ]
    if listed != current:
        raise RuntimeError("저장한 순차 평가 예측과 지금 행 순서가 다릅니다")
    names = ("S-finbert", "R-title", "R-full", FIRST, SECOND)
    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap3-step5-walk-forward/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "times": {"records": len(times)},
        "train_rows": {"n_total": len(rows), "n_corrected": len(kept), "dropped": dropped},
        "coverage_by_year": {
            str(year): {
                "n": len(by_year[year]),
                "scored": sum(1 for index in by_year[year] if index in fixed),
            }
            for year in sorted(by_year)
        },
    }

    # 저장한 예측을 보정 라벨로 채점
    positions = {
        year: [place for place, index in enumerate(by_year[year]) if index in fixed]
        for year in YEARS
    }
    original = [rows[by_year[year][place]] for year in YEARS for place in positions[year]]
    relabeled = [fixed[by_year[year][place]] for year in YEARS for place in positions[year]]
    report["saved_predictions"] = {
        "n_total": sum(len(by_year[year]) for year in YEARS),
        "n_scored": len(original),
    } | summarize(original, relabeled)
    for span in SPANS:
        for year in YEARS:
            for name in names:
                if len(saved[f"{year}/{span}/{name}"]) != len(by_year[year]):
                    raise RuntimeError(f"{year}/{span}/{name}: 저장한 예측과 행 수가 다릅니다")
        stacked = {
            name: np.concatenate(
                [saved[f"{year}/{span}/{name}"][positions[year]] for year in YEARS]
            )
            for name in names
        }
        entry = score(original, relabeled, stacked, PAIRS)
        entry["years"] = {}
        start = 0
        for year in YEARS:
            stop = start + len(positions[year])
            entry["years"][str(year)] = {
                name: {
                    "original": gap(original[start:stop], stacked, pair, start, stop),
                    "corrected": gap(relabeled[start:stop], stacked, pair, start, stop),
                }
                for name, pair in PAIRS.items()
                if pair[0] in stacked and pair[1] in stacked
            }
            start = stop
        report["saved_predictions"][span] = entry
        for name, item in entry["hypotheses"].items():
            log(
                f"saved {span} {name}: {item['original']['macro_f1_difference']} "
                f"-> {item['corrected']['macro_f1_difference']} {item['corrected']['ci95']} "
                f"change {item['change']}"
            )
    _write(args.output_dir / "walk_forward.json", report)

    # 보정 라벨로 다시 가르친 모델(학습 기간 3년)
    length = SPANS[RETRAIN_SPAN]
    assert length is not None
    pool = [row for row in corrected if sample.get(key(row)) == "TRAIN" and key(row) in llm]
    retrained: dict[str, list[np.ndarray]] = defaultdict(list)
    years: dict[str, Any] = {}
    for year in YEARS:
        test = [fixed[by_year[year][place]] for place in positions[year]]
        cutoff = f"{year - 1}-12-24"
        begin = f"{year - length}-01-01"
        train = [row for row in corrected if begin <= row["corrected_trade_date"] <= cutoff]
        model = LinearModel("full+type+meta").fit(train, [row["label"] for row in train])
        retrained["R-full*"].append(model.predict(test))
        del model
        subset = [row for row in pool if begin <= row["corrected_trade_date"] <= cutoff]
        s_model, r_model = fit_pair(subset, llm)
        retrained["S-llm*"].append(s_model.predict(test))
        retrained["R-same-n*"].append(r_model.predict(test))
        for name in ("S-finbert", "R-full"):
            retrained[name].append(saved[f"{year}/{RETRAIN_SPAN}/{name}"][positions[year]])
        latest = {name: values[-1] for name, values in retrained.items()}
        years[str(year)] = {
            "n": len(test),
            "train_count": len(train),
            "pool_count": len(subset),
            "H1": gap(test, latest, ("S-finbert", "R-full*"), 0, len(test)),
            "H4": gap(test, latest, ("S-llm*", "R-same-n*"), 0, len(test)),
        }
        log(f"retrain {year}: train {len(train)} pool {len(subset)} {years[str(year)]}")
    merged = {name: np.concatenate(values) for name, values in retrained.items()}
    report["retrained"] = {
        "span": RETRAIN_SPAN,
        "n": len(relabeled),
        "macro_f1": {
            name: round(evaluate(relabeled, values)["macro_f1"], 4)
            for name, values in merged.items()
        },
        "H1_R-full*_vs_S-finbert": paired_bootstrap(
            relabeled, merged["S-finbert"], merged["R-full*"]
        ),
        "H4_R-same-n*_vs_S-llm*": paired_bootstrap(
            relabeled, merged["S-llm*"], merged["R-same-n*"]
        ),
        "R-full*_vs_R-full": paired_bootstrap(relabeled, merged["R-full"], merged["R-full*"]),
        "years": years,
    }
    for name in ("H1_R-full*_vs_S-finbert", "H4_R-same-n*_vs_S-llm*", "R-full*_vs_R-full"):
        log(f"retrained {name}: {report['retrained'][name]}")
    _write(args.output_dir / "walk_forward.json", report)
    log("walk-forward report written")


def gap(
    rows: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
    pair: tuple[str, str],
    start: int,
    stop: int,
) -> float:
    """macro-F1 차이(둘째 − 첫째)의 점추정."""
    scores = [evaluate(rows, predictions[name][start:stop])["macro_f1"] for name in pair]
    return round(float(scores[1] - scores[0]), 4)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
