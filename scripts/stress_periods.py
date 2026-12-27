"""5차 로드맵 3단계: 시장 급락기를 떼어 봐도 결론이 같은가.

사건일 직전 20거래일의 시장 수익률로 급락기를 정하고, 급락기와 평시에서 주 결과
(H1의 macro-F1 차이, H8·H10의 W1 차이, 악재 경보)를 따로 낸다. 새 학습은 없다.
시기 구분과 판정 규칙은 docs/ROADMAP5.md 3단계에 실행 전에 적어 두었다.

    uv run python -m scripts.stress_periods
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from scripts.alert_use import MAIN_DROP, band, big_drop, losses, sellable
from scripts.dira_feasibility import LABELS
from scripts.dira_main import DEFAULT_DATASET
from scripts.event_time import DEFAULT_TIMES, load_times
from scripts.tradable_returns import (
    EPOCH,
    PROJECT_ROOT,
    SPAN,
    DayBootstrap,
    TradePanel,
    _r,
    _read_jsonl,
    eligible,
    event_windows,
    log,
    signals,
)
from scripts.walk_forward import YEARS

REACTION_MODEL = "R-full"
SENTIMENT_MODEL = "S-finbert"
MODELS = (REACTION_MODEL, SENTIMENT_MODEL)
INDEX_MARKETS = ("KOSPI", "KOSDAQ")
LOOKBACK = 20
MAIN_REGIME = "crash10"
# 이름 → (기준 값, 분위, 아래쪽이면 True)
REGIMES: dict[str, tuple[str, float, bool]] = {
    "crash10": ("return", 0.10, True),
    "crash5": ("return", 0.05, True),
    "crash20": ("return", 0.20, True),
    "volatile10": ("volatility", 0.90, False),
}
Drawn = tuple[float, np.ndarray]


# --- 시기 구분 ---


def market_returns(days: np.ndarray, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """날짜별 동일가중 평균 수익률. (거래일, 평균)."""
    finite = np.isfinite(returns)
    calendar, position = np.unique(days[finite], return_inverse=True)
    sums = np.bincount(position, weights=returns[finite], minlength=len(calendar))
    counts = np.bincount(position, minlength=len(calendar))
    return calendar, sums / counts


def trailing(market: np.ndarray, lookback: int = LOOKBACK) -> tuple[np.ndarray, np.ndarray]:
    """각 거래일의 직전 lookback 거래일 누적 수익률과 일별 수익률 표준편차. 그날은 넣지 않는다."""
    cumulative = np.full(len(market), np.nan)
    volatility = np.full(len(market), np.nan)
    for index in range(lookback, len(market)):
        window = market[index - lookback : index]
        cumulative[index] = float(np.prod(1 + window) - 1)
        volatility[index] = float(np.std(window, ddof=1))
    return cumulative, volatility


def regime_days(
    calendar: np.ndarray,
    measures: dict[str, np.ndarray],
    first_day: int,
    last_day: int,
) -> dict[str, dict[str, Any]]:
    """기준 기간(first_day ~ last_day) 거래일의 분위로 시기를 정한다."""
    inside = (calendar >= first_day) & (calendar <= last_day)
    out: dict[str, dict[str, Any]] = {}
    for name, (measure, quantile, below) in REGIMES.items():
        values = measures[measure]
        threshold = float(np.quantile(values[inside & np.isfinite(values)], quantile))
        flagged = np.isfinite(values) & ((values <= threshold) if below else (values >= threshold))
        out[name] = {
            "measure": measure,
            "quantile": quantile,
            "threshold": threshold,
            "days": calendar[flagged & inside],
        }
    return out


# --- 추출별 통계 ---


def macro_f1_draws(
    boot: DayBootstrap, truth: np.ndarray, predicted: np.ndarray, mask: np.ndarray
) -> Drawn:
    """mask 안의 macro-F1 점 추정과 추출별 값. truth·predicted는 0 ~ 2의 등급."""
    classes = len(LABELS)
    cells = classes * classes
    key = boot.day_index[mask] * cells + truth[mask] * classes + predicted[mask]
    table = np.bincount(key, minlength=boot.day_count * cells).reshape(boot.day_count, cells)
    drawn_tables = table[boot.draws].sum(axis=1).reshape(-1, classes, classes).astype(float)
    point = _macro_f1(table.sum(axis=0).reshape(1, classes, classes).astype(float))
    return float(point[0]), _macro_f1(drawn_tables)


def _macro_f1(tables: np.ndarray) -> np.ndarray:
    """(추출, 실제, 예측) 건수 표에서 macro-F1."""
    hit = np.einsum("nii->ni", tables)
    denominator = tables.sum(axis=1) + tables.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(denominator > 0, 2 * hit / denominator, 0.0)
    empty = tables.sum(axis=(1, 2)) == 0
    return np.where(empty, np.nan, scores.mean(axis=1))


def lift_draws(
    boot: DayBootstrap, dropped: np.ndarray, alert: np.ndarray, base: np.ndarray
) -> Drawn:
    """경보가 켜진 공시의 큰 하락 비율 / 대상 전체의 큰 하락 비율."""
    precision, precision_drawn = boot.mean(dropped, alert & base)
    rate, rate_drawn = boot.mean(dropped, base)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn = np.where(rate_drawn > 0, precision_drawn / rate_drawn, np.nan)
    return (precision / rate if rate > 0 else float("nan")), drawn


def split(statistic: Callable[[np.ndarray], Drawn], stress: np.ndarray) -> dict[str, Any]:
    """급락기, 평시, 급락기 − 평시. 같은 추출을 쓰므로 차이도 짝지어진다."""
    stress_point, stress_drawn = statistic(stress)
    calm_point, calm_drawn = statistic(~stress)
    return {
        "stress": band(stress_point, stress_drawn),
        "calm": band(calm_point, calm_drawn),
        "stress_minus_calm": band(stress_point - calm_point, stress_drawn - calm_drawn),
    }


def minus(first: Callable[[np.ndarray], Drawn], second: Callable[[np.ndarray], Drawn]) -> Any:
    def statistic(mask: np.ndarray) -> Drawn:
        a_point, a_drawn = first(mask)
        b_point, b_drawn = second(mask)
        return a_point - b_point, a_drawn - b_drawn

    return statistic


# --- 분석 ---


def compare(
    boot: DayBootstrap,
    stress: np.ndarray,
    truth: np.ndarray,
    predicted: dict[str, np.ndarray],
    windows: dict[str, np.ndarray],
) -> dict[str, Any]:
    """시기 하나에 대해 급락기·평시·차이를 낸다. stress는 공시별 급락기 여부."""
    everything = np.ones(len(truth), dtype=bool)
    out: dict[str, Any] = {"macro_f1": {}, "w1_buy_minus_sell": {}}

    def f1_of(name: str) -> Callable[[np.ndarray], Drawn]:
        return lambda mask: macro_f1_draws(boot, truth, predicted[name], everything & mask)

    for name in MODELS:
        out["macro_f1"][name] = split(f1_of(name), stress)
    out["h1_macro_f1_difference"] = split(
        minus(f1_of(REACTION_MODEL), f1_of(SENTIMENT_MODEL)), stress
    )

    w1 = windows["w1"]

    def spread_of(name: str) -> Callable[[np.ndarray], Drawn]:
        signal = predicted[name] - 1
        usable, _ = eligible(signal, windows)
        return lambda mask: boot.spread(
            w1, usable & (signal > 0) & mask, usable & (signal < 0) & mask
        )

    for name in MODELS:
        out["w1_buy_minus_sell"][name] = split(spread_of(name), stress)
    out["h10_w1_difference"] = split(
        minus(spread_of(REACTION_MODEL), spread_of(SENTIMENT_MODEL)), stress
    )

    base = sellable(windows)
    l5 = losses(windows)["l5"]
    alert = (predicted[REACTION_MODEL] == 0) & base
    dropped = big_drop(l5, MAIN_DROP)
    out["alert"] = {
        "l5_alert": split(lambda mask: boot.mean(l5, alert & mask), stress),
        "l5_no_alert": split(lambda mask: boot.mean(l5, base & ~alert & mask), stress),
        "l5_alert_minus_no_alert": split(
            minus(
                lambda mask: boot.mean(l5, alert & mask),
                lambda mask: boot.mean(l5, base & ~alert & mask),
            ),
            stress,
        ),
        "drop5_base_rate": split(lambda mask: boot.mean(dropped, base & mask), stress),
        "drop5_lift": split(
            lambda mask: lift_draws(boot, dropped, alert & mask, base & mask), stress
        ),
    }
    return out


def counts(
    stress: np.ndarray, truth: np.ndarray, windows: dict[str, np.ndarray], signal: np.ndarray
) -> dict[str, Any]:
    usable, _ = eligible(signal, windows)
    base = sellable(windows)
    out: dict[str, Any] = {}
    for name, mask in (("stress", stress), ("calm", ~stress)):
        total = int(mask.sum())
        labels = Counter(LABELS[value] for value in truth[mask])
        out[name] = {
            "n": total,
            "label_share": {label: _r(labels[label] / total, 4) for label in LABELS},
            "buy_trades": int((usable & (signal > 0) & mask).sum()),
            "sell_trades": int((usable & (signal < 0) & mask).sum()),
            "alerts": int((base & (signal < 0) & mask).sum()),
        }
    return out


def verdict(entry: dict[str, Any], *, negative: bool = False) -> dict[str, Any]:
    """docs/ROADMAP5.md 3단계의 판정 규칙을 값 하나에 적용한다.

    negative이면 값이 0보다 작아야 유지다(경보가 켜진 공시의 손실 − 꺼진 공시의 손실).
    """
    low, high = entry["stress"]["ci95"]
    gap_low, gap_high = entry["stress_minus_calm"]["ci95"]
    if low is None or gap_low is None:
        return {"holds_in_stress": None, "differs_between_periods": None}
    return {
        "holds_in_stress": bool(high < 0 if negative else low > 0),
        "differs_between_periods": bool(gap_low > 0 or gap_high < 0),
    }


VERDICT_TARGETS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "h1": lambda cluster: cluster["h1_macro_f1_difference"],
    "h8": lambda cluster: cluster["w1_buy_minus_sell"][REACTION_MODEL],
    "h10": lambda cluster: cluster["h10_w1_difference"],
    "alert": lambda cluster: cluster["alert"]["l5_alert_minus_no_alert"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--times-dir", type=Path, default=DEFAULT_TIMES)
    parser.add_argument("--step2-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap2/step2")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap5/step3")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panel = TradePanel(args.dataset_dir / "prices_daily.parquet")
    log("prices loaded")
    times = load_times(args.times_dir)
    rows = _read_jsonl(args.step2_dir / "rows.jsonl")
    saved = np.load(args.step2_dir / "predictions.npz")
    predicted = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS]).argmax(axis=1)
        for name in MODELS
    }
    truth = np.array([LABELS.index(row["label"]) for row in rows])
    clocks = [times[row["rcept_no"]][1] for row in rows]
    windows = event_windows(panel, rows, clocks)

    in_index = np.isin(panel.markets, INDEX_MARKETS)
    calendar, market = market_returns(panel.days[in_index], panel.close_raw[in_index])
    cumulative, volatility = trailing(market)
    event_day = np.array(
        [(datetime.fromisoformat(row["effective_trade_date"]).date() - EPOCH).days for row in rows]
    )
    regimes = regime_days(
        calendar,
        {"return": cumulative, "volatility": volatility},
        int(event_day.min()),
        int(event_day.max()),
    )
    period_days = int(((calendar >= event_day.min()) & (calendar <= event_day.max())).sum())
    log(f"market days {len(calendar)}, period days {period_days}")

    dates = [row["effective_trade_date"] for row in rows]
    by_day = DayBootstrap(dates)
    by_month = DayBootstrap([day[:7] for day in dates])
    signal = signals(np.concatenate([saved[f"{year}/{SPAN}/{REACTION_MODEL}"] for year in YEARS]))

    report: dict[str, Any] = {
        "schema_version": "k-dira-roadmap5-step3/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "settings": {
            "span": SPAN,
            "lookback": LOOKBACK,
            "index_markets": list(INDEX_MARKETS),
            "main_regime": MAIN_REGIME,
            "big_drop": MAIN_DROP,
        },
        "n_rows": len(rows),
        "period_trading_days": period_days,
        "regimes": {},
    }
    for name, regime in regimes.items():
        stress = np.isin(event_day, regime["days"])
        months = Counter(
            (EPOCH + timedelta(days=int(day))).strftime("%Y-%m") for day in regime["days"]
        )
        entry = {
            "measure": regime["measure"],
            "quantile": regime["quantile"],
            "threshold": _r(regime["threshold"], 5),
            "stress_days": len(regime["days"]),
            "stress_days_by_month": dict(sorted(months.items())),
            "counts": counts(stress, truth, windows, signal),
            "day_cluster": compare(by_day, stress, truth, predicted, windows),
            "month_cluster": compare(by_month, stress, truth, predicted, windows),
        }
        entry["verdict"] = {
            target: {
                cluster: verdict(pick(entry[cluster]), negative=target == "alert")
                for cluster in ("day_cluster", "month_cluster")
            }
            for target, pick in VERDICT_TARGETS.items()
        }
        report["regimes"][name] = entry
        log(f"{name}: stress days {len(regime['days'])}, rows {int(stress.sum())}")

    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    log("done")


if __name__ == "__main__":
    main()
