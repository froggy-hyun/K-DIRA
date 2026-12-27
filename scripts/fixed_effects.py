"""5차 로드맵 2단계: 공시 유형·시기·종목 특성을 고정하고도 모델 신호가 진입 뒤 수익을 설명하는가.

4차 1단계(scripts/tradable_returns.py)와 같은 표본·진입 규칙으로 구간 수익을 구하고,
모델 점수에 대한 최소제곱 회귀를 통제 변수와 고정효과를 늘려 가며 돌린다. 새 학습은 없다.
변수·사양·판정 규칙은 docs/ROADMAP5.md 2단계에 실행 전에 적어 두었다.

    uv run python -m scripts.fixed_effects
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_main import DEFAULT_DATASET
from scripts.event_time import DEFAULT_TIMES, load_times
from scripts.tradable_returns import (
    EPOCH,
    LIMIT_MOVE,
    MIN_LIQUIDITY,
    PROJECT_ROOT,
    SPAN,
    TradePanel,
    _read_jsonl,
    event_windows,
    limit_of,
    log,
    signals,
)
from scripts.walk_forward import YEARS

REACTION_MODEL = "R-full"
SENTIMENT_MODEL = "S-finbert"
OUTCOMES = ("w1", "w2", "l5", "w0")
MAIN_OUTCOME = "w1"
CONTROLS = ("sigma_pre", "ar_prev", "momentum_20", "log_liquidity_20")
BASE_MARKET = "KOSPI"
BASE_MODE = "close"
WINSOR = 0.01
Z95 = 1.96
TOLERANCE = 1e-10
MAX_SWEEPS = 2000


# --- 추정 ---


def keep_non_singletons(groups: list[np.ndarray]) -> np.ndarray:
    """관측이 하나뿐인 고정효과 집단의 행을 뺀다. 빼고 나서 새로 생기는 것도 뺀다."""
    keep = np.ones(len(groups[0]) if groups else 0, dtype=bool)
    changed = bool(groups)
    while changed:
        changed = False
        for codes in groups:
            counts = np.bincount(codes[keep], minlength=int(codes.max()) + 1)
            alone = keep & (counts[codes] == 1)
            if alone.any():
                keep &= ~alone
                changed = True
    return keep


def absorb(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """집단 평균을 번갈아 빼서 고정효과를 흡수한다. values는 (N, K)."""
    out = np.array(values, dtype=float)
    if not groups:
        return out
    counts = [np.bincount(codes).astype(float) for codes in groups]
    for _ in range(MAX_SWEEPS):
        before = out.copy()
        for codes, count in zip(groups, counts, strict=True):
            for column in range(out.shape[1]):
                sums = np.bincount(codes, weights=out[:, column], minlength=len(count))
                out[:, column] -= (sums / count)[codes]
        if len(groups) == 1 or np.abs(out - before).max() < TOLERANCE:
            break
    return out


def fit(
    outcome: np.ndarray,
    regressors: np.ndarray,
    names: list[str],
    groups: list[np.ndarray],
    cluster: np.ndarray,
) -> dict[str, Any]:
    """고정효과를 흡수한 최소제곱과 군집 표준오차.

    고정효과가 없으면 절편을 넣는다. 흡수하고 나서 변동이 없는 설명 변수는 뺀다.
    보정은 G/(G − 1) × (N − 1)/(N − K)이고 K에는 흡수한 고정효과 수를 넣는다.
    """
    keep = np.isfinite(outcome) & np.all(np.isfinite(regressors), axis=1)
    outcome, regressors, cluster = outcome[keep], regressors[keep], cluster[keep]
    groups = [np.unique(codes[keep], return_inverse=True)[1] for codes in groups]
    kept = keep_non_singletons(groups) if groups else np.ones(len(outcome), dtype=bool)
    singletons = int((~kept).sum())
    outcome, regressors, cluster = outcome[kept], regressors[kept], cluster[kept]
    groups = [np.unique(codes[kept], return_inverse=True)[1] for codes in groups]

    if groups:
        design = absorb(regressors, groups)
        target = absorb(outcome[:, None], groups)[:, 0]
        absorbed = sum(int(codes.max()) + 1 for codes in groups) - (len(groups) - 1)
    else:
        design = np.column_stack([regressors, np.ones(len(outcome))])
        names = [*names, "const"]
        target = outcome - 0.0
        absorbed = 0
    # 고정효과와 겹쳐 변동이 사라진 설명 변수(예: 종목 고정효과 아래의 시장 더미)는 뺀다.
    varying = np.ones(design.shape[1], dtype=bool)
    if groups:
        varying = design.std(axis=0) > 1e-8 * np.maximum(regressors.std(axis=0), 1e-12)
    dropped = [name for name, ok in zip(names, varying, strict=True) if not ok]
    design = design[:, varying]
    used = [name for name, ok in zip(names, varying, strict=True) if ok]

    bread = np.linalg.inv(design.T @ design)
    beta = bread @ (design.T @ target)
    residual = target - design @ beta
    _, cluster_index = np.unique(cluster, return_inverse=True)
    cluster_count = int(cluster_index.max()) + 1
    scores = np.zeros((cluster_count, design.shape[1]))
    np.add.at(scores, cluster_index, design * residual[:, None])
    count = len(target)
    parameters = design.shape[1] + absorbed
    correction = cluster_count / (cluster_count - 1) * (count - 1) / (count - parameters)
    covariance = correction * bread @ (scores.T @ scores) @ bread
    total = float(((target - target.mean()) ** 2).sum())
    return {
        "names": used,
        "beta": beta,
        "covariance": covariance,
        "n": count,
        "clusters": cluster_count,
        "absorbed": absorbed,
        "singletons_dropped": singletons,
        "dropped_regressors": dropped,
        "r2_within": 1 - float((residual**2).sum()) / total if total > 0 else float("nan"),
    }


def coefficient(result: dict[str, Any], name: str) -> dict[str, Any]:
    index = result["names"].index(name)
    return _estimate(float(result["beta"][index]), float(result["covariance"][index, index]))


def contrast(result: dict[str, Any], first: str, second: str) -> dict[str, Any]:
    """first 계수 − second 계수."""
    i, j = result["names"].index(first), result["names"].index(second)
    covariance = result["covariance"]
    variance = float(covariance[i, i] + covariance[j, j] - 2 * covariance[i, j])
    return _estimate(float(result["beta"][i] - result["beta"][j]), variance)


def _estimate(value: float, variance: float) -> dict[str, Any]:
    error = float(np.sqrt(variance))
    return {
        "coef": _r(value),
        "se": _r(error),
        "t": _r(value / error, 2) if error > 0 else None,
        "ci95": [_r(value - Z95 * error), _r(value + Z95 * error)],
    }


# --- 변수 ---


def standardize(values: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """평균 0, 표준편차 1. groups를 주면 집단 안에서 표준화한다."""
    out = np.full(len(values), np.nan)
    for group in [None] if groups is None else np.unique(groups):
        mask = np.isfinite(values) if group is None else (groups == group) & np.isfinite(values)
        if mask.sum() > 1 and values[mask].std() > 0:
            out[mask] = (values[mask] - values[mask].mean()) / values[mask].std()
    return out


def winsorize(values: np.ndarray, groups: np.ndarray, tail: float = WINSOR) -> np.ndarray:
    """집단 안에서 상·하위 tail 분위 밖의 값을 분위 값으로 줄인다."""
    out = np.array(values, dtype=float)
    for group in np.unique(groups):
        mask = (groups == group) & np.isfinite(values)
        if mask.any():
            low, high = np.quantile(values[mask], [tail, 1 - tail])
            out[mask] = np.clip(values[mask], low, high)
    return out


def tradable(windows: dict[str, np.ndarray]) -> np.ndarray:
    """신호와 관계없이 첫 거래 가능 가격에 사거나 팔 수 있었던 공시."""
    move = windows["limit_move"]
    priced = np.isfinite(move) & np.isfinite(windows["w1"])
    return np.asarray(windows["traded"] & priced & (np.abs(move) < limit_of(windows)), dtype=bool)


def codes_of(values: list[Any] | np.ndarray) -> np.ndarray:
    return np.asarray(np.unique(np.asarray(values), return_inverse=True)[1], dtype=np.int64)


def build(
    panel: TradePanel,
    rows: list[dict[str, Any]],
    clocks: list[str],
    probabilities: dict[str, np.ndarray],
) -> dict[str, Any]:
    """회귀에 쓰는 종속·설명·통제 변수와 고정효과 코드."""
    windows = event_windows(panel, rows, clocks)
    years = np.array([row["year"] for row in rows])
    meta = np.full((len(rows), len(CONTROLS)), np.nan)
    for position, row in enumerate(rows):
        reaction = panel.event(row["stock_code"], row["effective_trade_date"])
        if reaction is not None:
            meta[position] = [reaction[name] for name in CONTROLS]
    entry = [EPOCH + timedelta(days=int(day)) for day in windows["entry_day"]]
    data: dict[str, Any] = {
        "outcomes": {
            "w0": windows["w0"],
            "w1": windows["w1"],
            "w2": windows["w2"],
            "l5": windows["w1"] + windows["w2"],
        },
        "base": tradable(windows),
        "years": years,
        "liquidity": windows["liquidity"],
        "entry_day": windows["entry_day"],
        "scores": {},
        "signals": {},
        "fixed": {
            "type": codes_of([row["report_type"] for row in rows]),
            "month": codes_of([day.year * 100 + day.month for day in entry]),
            "stock": codes_of([row["stock_code"] for row in rows]),
            "day": codes_of(windows["entry_day"]),
        },
    }
    for name, values in probabilities.items():
        data["scores"][name] = standardize(values[:, 2] - values[:, 0], years)
        data["signals"][name] = signals(values)
    controls = {name: standardize(meta[:, index]) for index, name in enumerate(CONTROLS)}
    for market in sorted(set(windows["market"]) - {BASE_MARKET, ""}):
        controls[f"market_{market}"] = (windows["market"] == market).astype(float)
    for mode in sorted(set(windows["mode"]) - {BASE_MODE, ""}):
        controls[f"entry_{mode}"] = (windows["mode"] == mode).astype(float)
    data["controls"] = controls
    return data


# --- 사양 ---


def specifications(model: str) -> dict[str, dict[str, Any]]:
    """사양 이름 → 설명 변수, 통제 여부, 고정효과."""
    return {
        "M1": {"scores": [model], "controls": False, "fixed": []},
        "M2": {"scores": [model], "controls": True, "fixed": []},
        "M3": {"scores": [model], "controls": True, "fixed": ["type", "month"]},
        "M4": {"scores": [model], "controls": True, "fixed": ["type", "month", "stock"]},
        "M5": {"scores": [model], "controls": True, "fixed": ["type", "day"]},
    }


def run(
    data: dict[str, Any],
    outcome: np.ndarray,
    mask: np.ndarray,
    spec: dict[str, Any],
    *,
    grades: str | None = None,
) -> dict[str, Any]:
    """사양 하나를 추정한다. grades를 주면 그 모델의 매수·매도 신호 더미를 점수 대신 넣는다."""
    columns: dict[str, np.ndarray] = {}
    if grades is None:
        for name in spec["scores"]:
            columns[name] = data["scores"][name]
    else:
        columns["buy"] = (data["signals"][grades] > 0).astype(float)
        columns["sell"] = (data["signals"][grades] < 0).astype(float)
    if spec["controls"]:
        columns |= data["controls"]
    names = list(columns)
    regressors = np.column_stack([columns[name][mask] for name in names])
    groups = [data["fixed"][name][mask] for name in spec["fixed"]]
    result = fit(outcome[mask], regressors, names, groups, data["entry_day"][mask])
    out: dict[str, Any] = {
        "n": result["n"],
        "clusters": result["clusters"],
        "fixed_effects": spec["fixed"],
        "absorbed": result["absorbed"],
        "singletons_dropped": result["singletons_dropped"],
        "dropped_regressors": result["dropped_regressors"],
        "r2_within": _r(result["r2_within"], 5),
    }
    focus = ["buy", "sell"] if grades else spec["scores"]
    out["coefficients"] = {name: coefficient(result, name) for name in focus}
    out["controls"] = {
        name: coefficient(result, name)
        for name in result["names"]
        if name not in focus and name != "const"
    }
    if grades:
        out["buy_minus_sell"] = contrast(result, "buy", "sell")
    elif len(spec["scores"]) == 2:
        out["difference"] = contrast(result, spec["scores"][0], spec["scores"][1])
    return out


def analyze(
    data: dict[str, Any], mask: np.ndarray, outcomes: dict[str, np.ndarray]
) -> dict[str, Any]:
    report: dict[str, Any] = {"n_sample": int(mask.sum())}
    both = {
        "scores": [REACTION_MODEL, SENTIMENT_MODEL],
        "controls": True,
        "fixed": ["type", "month"],
    }
    for outcome_name in OUTCOMES:
        outcome = outcomes[outcome_name]
        entry: dict[str, Any] = {}
        for model in (REACTION_MODEL, SENTIMENT_MODEL):
            specs = specifications(model)
            entry[model] = {name: run(data, outcome, mask, spec) for name, spec in specs.items()}
            entry[model]["M3-grade"] = run(data, outcome, mask, specs["M3"], grades=model)
        entry["M6"] = run(data, outcome, mask, both)
        report[outcome_name] = entry
    return report


def verdict(report: dict[str, Any]) -> dict[str, Any]:
    """docs/ROADMAP5.md 2단계의 판정 규칙."""
    main = report[MAIN_OUTCOME]
    signal = main[REACTION_MODEL]["M3"]["coefficients"][REACTION_MODEL]
    against = main["M6"]["difference"]
    return {
        "signal_survives_controls": bool(signal["ci95"][0] > 0),
        "signal": signal,
        "reaction_beats_sentiment_after_controls": bool(against["ci95"][0] > 0),
        "reaction_minus_sentiment": against,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--times-dir", type=Path, default=DEFAULT_TIMES)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap5/step2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panel = TradePanel(args.dataset_dir / "prices_daily.parquet")
    log("prices loaded")
    times = load_times(args.times_dir)
    rows = _read_jsonl(args.step2_dir / "rows.jsonl")
    saved = np.load(args.step2_dir / "predictions.npz")
    probabilities = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS])
        for name in (REACTION_MODEL, SENTIMENT_MODEL)
    }
    clocks = [times[row["rcept_no"]][1] for row in rows]
    data = build(panel, rows, clocks, probabilities)
    log(f"variables built: rows {len(rows)}, tradable {int(data['base'].sum())}")

    base, years = data["base"], data["years"]
    main_report = analyze(data, base, data["outcomes"])
    log("main done")
    trimmed = {name: winsorize(values, years) for name, values in data["outcomes"].items()}
    liquid = base & (data["liquidity"] >= MIN_LIQUIDITY)
    report = {
        "schema_version": "k-dira-roadmap5-step2/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "settings": {
            "span": SPAN,
            "reaction_model": REACTION_MODEL,
            "sentiment_model": SENTIMENT_MODEL,
            "controls": list(CONTROLS),
            "base_market": BASE_MARKET,
            "base_entry_mode": BASE_MODE,
            "cluster": "entry_day",
            "winsor_tail": WINSOR,
            "min_liquidity": MIN_LIQUIDITY,
            "limit_move": LIMIT_MOVE,
        },
        "n_rows": len(rows),
        "main": main_report,
        "verdict": verdict(main_report),
        "sensitivity": {
            "winsorized": analyze(data, base, trimmed),
            "liquid": analyze(data, liquid, data["outcomes"]),
        },
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    log("done")


def _r(value: float, digits: int = 6) -> float | None:
    return round(float(value), digits) if np.isfinite(value) else None


if __name__ == "__main__":
    main()
