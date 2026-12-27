"""4차 로드맵 2단계: 악재 예측을 경보로 썼을 때의 수치.

1단계(scripts/tradable_returns.py)와 같은 표본·진입 규칙으로, 경보가 켜진 공시의 진입 뒤 손실,
큰 하락을 가려내는 정도(정밀도·배수·재현율), 거래일당 경보 건수를 낸다. 새 학습은 없다.
정의와 문장을 고르는 규칙은 docs/ROADMAP4.md 2단계에 실행 전에 적어 두었다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.dira_main import DEFAULT_DATASET
from scripts.event_time import DEFAULT_TIMES, load_times
from scripts.tradable_returns import (
    LIMIT_MOVE,
    MIN_LIQUIDITY,
    PROJECT_ROOT,
    SPAN,
    DayBootstrap,
    TradePanel,
    _r,
    _read_jsonl,
    event_windows,
    limit_of,
    log,
    signals,
    strong_signals,
)
from scripts.walk_forward import YEARS

ALERT_MODEL = "R-full"
SENTIMENT_MODEL = "S-finbert"
TYPE_MODEL = "R-type"
MODELS = (ALERT_MODEL, SENTIMENT_MODEL, TYPE_MODEL)
HORIZONS = ("l1", "l5", "l20")
MAIN_HORIZON = "l5"
BIG_DROPS = (-0.05, -0.10)
MAIN_DROP = -0.05
HOLDER_COSTS = (0.003, 0.006)
BASE_COST = 0.003
TOP_TYPES = 10
STABLE_YEARS = 6
HALT_RELEASE = "거래정지해제"
SENTIMENT_NAMES = {-1: "negative", 0: "neutral", 1: "positive"}


def sellable(windows: dict[str, np.ndarray]) -> np.ndarray:
    """경보 여부와 관계없이, 첫 거래 가능 가격에 팔 수 있었던 공시."""
    move = windows["limit_move"]
    priced = np.isfinite(move) & np.isfinite(windows["w1"])
    return np.asarray(windows["traded"] & priced & (move > -limit_of(windows)), dtype=bool)


def losses(windows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """진입 가격에서 t+1, t+5, t+20 종가까지의 비정상수익."""
    return {
        "l1": windows["w1"],
        "l5": windows["w1"] + windows["w2"],
        "l20": windows["w1"] + windows["w3"],
    }


def band(
    point: float, drawn: np.ndarray, *, sign: float = 1.0, shift: float = 0.0
) -> dict[str, Any]:
    """점 추정과 95% 구간. sign이 −1이면 부호를 뒤집어 구간의 위아래도 바꾼다."""
    if not np.isfinite(point) or not np.isfinite(drawn).any():
        return {"value": None, "ci95": [None, None]}
    low, high = (float(np.nanquantile(drawn, q)) for q in (0.025, 0.975))
    ends = sorted((sign * low + shift, sign * high + shift))
    return {"value": _r(sign * point + shift), "ci95": [_r(ends[0]), _r(ends[1])]}


def lift(
    precision: float, precision_drawn: np.ndarray, rate: float, rate_drawn: np.ndarray
) -> dict[str, Any]:
    """정밀도 / 기저율. 기저율이 0이면 값이 없다."""
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn = np.where(rate_drawn > 0, precision_drawn / rate_drawn, np.nan)
    return band(precision / rate if rate > 0 else float("nan"), drawn)


def big_drop(loss: np.ndarray, threshold: float) -> np.ndarray:
    """큰 하락이면 1, 아니면 0, 계산할 수 없으면 NaN."""
    return np.where(np.isfinite(loss), (loss <= threshold).astype(float), np.nan)


def daily_load(entry_day: np.ndarray, alert: np.ndarray, calendar: np.ndarray) -> dict[str, Any]:
    """진입일 기준 거래일당 경보 건수. calendar는 대상 기간의 모든 거래일이다."""
    position = np.searchsorted(calendar, entry_day[alert])
    counts = np.bincount(position, minlength=len(calendar))
    return {
        "trading_days": len(calendar),
        "alerts": int(alert.sum()),
        "mean": _r(float(counts.mean()), 2),
        "median": float(np.median(counts)),
        "p95": float(np.quantile(counts, 0.95)),
        "max": int(counts.max()),
        "no_alert_day_share": _r(float((counts == 0).mean()), 4),
    }


def quality(
    boot: DayBootstrap,
    loss: dict[str, np.ndarray],
    alert: np.ndarray,
    base: np.ndarray,
) -> dict[str, Any]:
    """경보 하나의 평균 손실, 큰 하락 정밀도·배수·재현율. alert는 base 안에서만 센다."""
    alert = alert & base
    out: dict[str, Any] = {
        "n": int(alert.sum()),
        "alert_share": band(*boot.mean(alert.astype(float), base)),
        "mean_loss": {name: band(*boot.mean(loss[name], alert)) for name in HORIZONS},
    }
    for threshold in BIG_DROPS:
        dropped = big_drop(loss[MAIN_HORIZON], threshold)
        precision, precision_drawn = boot.mean(dropped, alert)
        rate, rate_drawn = boot.mean(dropped, base)
        out[f"drop{int(-threshold * 100)}"] = {
            "precision": band(precision, precision_drawn),
            "base_rate": band(rate, rate_drawn),
            "lift": lift(precision, precision_drawn, rate, rate_drawn),
            "recall": band(*boot.mean(alert.astype(float), base & (dropped == 1))),
            "caught": int((alert & (dropped == 1)).sum()),
            "big_drops": int((base & (dropped == 1)).sum()),
        }
    return out


def cross_table(
    boot: DayBootstrap,
    loss: np.ndarray,
    alert: np.ndarray,
    sentiment: np.ndarray,
    base: np.ndarray,
) -> dict[str, Any]:
    """R-full 경보 여부 × 감성 모델의 예측(부정·중립·긍정)."""
    dropped = big_drop(loss, MAIN_DROP)
    table: dict[str, Any] = {}
    for alert_name, alert_mask in (("alert", alert), ("no_alert", ~alert)):
        for value, name in SENTIMENT_NAMES.items():
            cell = base & alert_mask & (sentiment == value)
            table[f"{alert_name}/{name}"] = {
                "n": int(cell.sum()),
                "mean_l5": band(*boot.mean(loss, cell)),
                "drop5_rate": band(*boot.mean(dropped, cell)),
            }
    return table


def by_type(
    rows: list[dict[str, Any]], loss: np.ndarray, alert: np.ndarray, base: np.ndarray
) -> list[dict[str, Any]]:
    """경보 건수가 많은 공시 유형(점 추정만)."""
    types = np.array([row["report_type"] for row in rows])
    dropped = big_drop(loss, MAIN_DROP)
    top = Counter(types[alert & base].tolist()).most_common(TOP_TYPES)
    table = []
    for name, count in top:
        of_type = base & (types == name)
        picked = of_type & alert
        table.append(
            {
                "report_type": name,
                "alerts": count,
                "alert_share_in_type": _r(count / int(of_type.sum()), 4),
                "mean_l5": _r(float(np.nanmean(loss[picked]))),
                "drop5_rate": _r(float(np.nanmean(dropped[picked])), 4),
                "type_mean_l5": _r(float(np.nanmean(loss[of_type]))),
                "type_drop5_rate": _r(float(np.nanmean(dropped[of_type])), 4),
            }
        )
    return table


def stability(
    boot: DayBootstrap,
    loss: np.ndarray,
    alert: np.ndarray,
    base: np.ndarray,
    parts: dict[str, np.ndarray],
) -> dict[str, Any]:
    """조건별 경보의 L5 평균과 큰 하락 배수."""
    dropped = big_drop(loss, MAIN_DROP)
    out = {}
    for key, mask in parts.items():
        picked, within = alert & base & mask, base & mask
        precision, precision_drawn = boot.mean(dropped, picked)
        rate, rate_drawn = boot.mean(dropped, within)
        out[key] = {
            "n": int(picked.sum()),
            "mean_l5": band(*boot.mean(loss, picked)),
            "precision": _r(precision, 4),
            "base_rate": _r(rate, 4),
            "lift": lift(precision, precision_drawn, rate, rate_drawn),
        }
    return out


def analyze(
    panel: TradePanel,
    rows: list[dict[str, Any]],
    clocks: list[str],
    probabilities: dict[str, np.ndarray],
) -> dict[str, Any]:
    windows = event_windows(panel, rows, clocks)
    boot = DayBootstrap([row["effective_trade_date"] for row in rows])
    years = np.array([row["year"] for row in rows])
    loss = losses(windows)
    main = loss[MAIN_HORIZON]
    base = sellable(windows)
    signal = {name: signals(values) for name, values in probabilities.items()}
    alerts = {
        "alert": signal[ALERT_MODEL] < 0,
        "sentiment_negative": signal[SENTIMENT_MODEL] < 0,
        "type_rule": signal[TYPE_MODEL] < 0,
    }
    alert = alerts["alert"] & base

    report: dict[str, Any] = {
        "n": len(rows),
        "sellable": int(base.sum()),
        "l5_available": int((base & np.isfinite(main)).sum()),
        "base": {
            "mean_loss": {name: band(*boot.mean(loss[name], base)) for name in HORIZONS},
        },
        "no_alert": {
            "n": int((base & ~alert).sum()),
            "mean_loss": {name: band(*boot.mean(loss[name], base & ~alert)) for name in HORIZONS},
        },
        "alerts": {name: quality(boot, loss, mask, base) for name, mask in alerts.items()},
    }

    # 경보 − 경보 없음, 경보 − 감성 표시
    gaps = {}
    for name in HORIZONS:
        on_point, on_drawn = boot.mean(loss[name], alert)
        off_point, off_drawn = boot.mean(loss[name], base & ~alert)
        gaps[name] = band(on_point - off_point, on_drawn - off_drawn)
    report["alert_minus_no_alert"] = gaps
    dropped = big_drop(main, MAIN_DROP)
    ours, ours_drawn = boot.mean(dropped, alert)
    theirs, theirs_drawn = boot.mean(dropped, alerts["sentiment_negative"] & base)
    report["precision_minus_sentiment"] = band(ours - theirs, ours_drawn - theirs_drawn)
    report["cross_sentiment"] = cross_table(boot, main, alert, signal[SENTIMENT_MODEL], base)

    # 쓰는 사람별 값
    mean_point, mean_drawn = boot.mean(main, alert)
    report["user_value"] = {
        "holder_avoided_loss": {
            f"{cost:.4f}": band(mean_point, mean_drawn, sign=-1.0, shift=-cost)
            for cost in HOLDER_COSTS
        },
        "buyer_delay_gain": band(mean_point, mean_drawn, sign=-1.0),
    }

    entry_days = windows["entry_day"][base]
    low = int(np.searchsorted(panel.calendar, entry_days.min()))
    high = int(np.searchsorted(panel.calendar, entry_days.max())) + 1
    calendar = panel.calendar[low:high]
    report["daily_load"] = {"alert": daily_load(windows["entry_day"], alert, calendar)}
    report["by_type"] = by_type(rows, main, alert, base)

    by_year = stability(
        boot, main, alert, base, {str(year): years == year for year in np.unique(years)}
    )
    report["by_year"] = by_year
    report["by_market"] = stability(
        boot,
        main,
        alert,
        base,
        {str(m): windows["market"] == m for m in np.unique(windows["market"]) if m},
    )
    report["liquid_only"] = stability(
        boot, main, alert, base, {"liquid": windows["liquidity"] >= MIN_LIQUIDITY}
    )["liquid"]

    if len(np.unique(years)) > 1:
        score = np.asarray(probabilities[ALERT_MODEL][:, 2] - probabilities[ALERT_MODEL][:, 0])
        strong = strong_signals(score, years) < 0
        later = base & (years > years.min())
        report["alerts"]["strong_alert"] = quality(boot, loss, strong, later)
        report["alerts"]["alert_same_years"] = quality(boot, loss, alerts["alert"], later)
        strong_days = windows["entry_day"][later]
        first = int(np.searchsorted(panel.calendar, strong_days.min()))
        report["daily_load"]["strong_alert"] = daily_load(
            windows["entry_day"], strong & later, panel.calendar[first:high]
        )
        strong_point, strong_drawn = boot.mean(main, strong & later)
        report["user_value"]["strong_holder_avoided_loss"] = {
            f"{cost:.4f}": band(strong_point, strong_drawn, sign=-1.0, shift=-cost)
            for cost in HOLDER_COSTS
        }

    report["sentences"] = sentences(report)
    return report


def sentences(report: dict[str, Any]) -> dict[str, Any]:
    """미리 적어 둔 규칙으로 논문에 쓸 문장을 고른다."""
    main = report["alerts"]["alert"][f"drop{int(-MAIN_DROP * 100)}"]
    years_above = sum(1 for item in report["by_year"].values() if (item["lift"]["value"] or 0) > 1)
    year_count = len(report["by_year"])
    needed = min(STABLE_YEARS, year_count)
    frequent = main["lift"]["ci95"][0] > 1 and years_above >= needed
    better = report["precision_minus_sentiment"]["ci95"][0] > 0
    holder = report["user_value"]["holder_avoided_loss"][f"{BASE_COST:.4f}"]["ci95"][0] > 0
    return {
        "years_with_lift_above_1": f"{years_above}/{year_count}",
        "big_drops_more_frequent": {
            "met": bool(frequent),
            "text": "경보가 켜진 공시는 큰 하락이 기저보다 잦다"
            if frequent
            else "평균 손실은 크지만 큰 하락을 가려낸다고는 쓰지 않는다",
        },
        "better_than_sentiment": {
            "met": bool(better),
            "text": "감성 표시보다 큰 하락을 잘 가려낸다"
            if better
            else "감성 표시와의 차이는 평균 손실(1단계 H10)로만 말한다",
        },
        "holder_keeps_value": {
            "met": bool(holder),
            "text": "보유자는 왕복 비용을 내고도 피한 손실이 남는다"
            if holder
            else "쓰임새는 매수 연기와 점검 우선순위로만 적는다",
        },
        "use_case_claimed": bool(frequent or better or holder),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--times-dir", type=Path, default=DEFAULT_TIMES)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument(
        "--test-predictions",
        type=Path,
        default=PROJECT_ROOT / "reports/dira-main/test-predictions.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap4/step2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panel = TradePanel(args.dataset_dir / "prices_daily.parquet")
    log("prices loaded")
    times = load_times(args.times_dir)

    rows = _read_jsonl(args.step2_dir / "rows.jsonl")
    saved = np.load(args.step2_dir / "predictions.npz")
    stacked = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS]) for name in MODELS
    }
    clocks = [times[row["rcept_no"]][1] for row in rows]
    walk = analyze(panel, rows, clocks, stacked)
    log("walk-forward done")

    test_rows = [row | {"year": 2026} for row in _read_jsonl(args.test_predictions)]
    test = {}
    for label, kept in (
        ("all", test_rows),
        ("without_halt_release", [r for r in test_rows if HALT_RELEASE not in r["report_type"]]),
    ):
        probabilities = {name: np.array([row[name] for row in kept]) for name in MODELS}
        test[label] = analyze(
            panel, kept, [times[row["rcept_no"]][1] for row in kept], probabilities
        )
    log("test done")

    report = {
        "schema_version": "k-dira-roadmap4-step2/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "settings": {
            "span": SPAN,
            "alert_model": ALERT_MODEL,
            "main_horizon": MAIN_HORIZON,
            "big_drops": list(BIG_DROPS),
            "holder_costs_round_trip": list(HOLDER_COSTS),
            "limit_move": LIMIT_MOVE,
            "min_liquidity": MIN_LIQUIDITY,
        },
        "walk_forward": walk,
        "auxiliary_test_2026": test,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    log("done")


if __name__ == "__main__":
    main()
