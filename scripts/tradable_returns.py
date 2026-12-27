"""4차 로드맵 1단계: 공시를 보고 처음 거래할 수 있는 가격에 들어갔을 때의 수익(H8 ~ H10).

저장해 둔 순차 평가 예측(2018 ~ 2025)의 등급을 신호로 삼아 진입 전 반영분(W0),
거래 가능한 구간(W1), 지연 반응(W2·W3)의 비정상수익을 낸다. 새 학습은 없다.
설계와 판정 규칙은 docs/ROADMAP4.md 1단계에 실행 전에 적어 두었다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from scripts.dira_feasibility import PricePanel
from scripts.dira_main import DEFAULT_DATASET
from scripts.event_time import DEFAULT_TIMES, EARLY_CLOSE, close_on, load_times
from scripts.walk_forward import YEARS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EPOCH = date(1970, 1, 1)
OPEN_SESSIONS = frozenset({"AFTER_CLOSE", "NON_TRADING", "PRE_MARKET"})
LIMIT_MOVE = 0.29
# 가격제한폭은 2015-06-15에 ±15%에서 ±30%로 넓어졌다. 기준은 둘 다 제한폭 − 1%p다.
LIMIT_MOVE_NARROW = 0.14
LIMIT_WIDENED_FROM = (date(2015, 6, 15) - EPOCH).days
EXTREME_RETURN = 0.35
# 가격제한폭 ±30% 안에서 시가와 종가가 가질 수 있는 비율의 범위
INTRADAY_BOUNDS = (0.7 / 1.3 - 1, 1.3 / 0.7 - 1)
SPAN = "3y"
SENSITIVITY_SPAN = "all"
SIGNAL_MODELS = ("R-full", "S-finbert", "R-type", "R-title")
COSTS = (0.0, 0.003, 0.006)
BASE_COST = 0.003
MIN_LIQUIDITY = 1e9
STRONG_QUANTILE = 0.1
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261208
HYPOTHESES = 3
WINDOWS = ("w0", "w1", "w2", "w3")


class TradePanel(PricePanel):
    """PricePanel에 시가를 더해 시가 → 종가, 직전 종가 → 시가 수익을 낸다."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        table = pq.read_table(
            path,
            columns=[
                "stock_code",
                "trade_date",
                "open_price",
                "close_price",
                "adjusted_close",
                "volume",
            ],
        ).sort_by([("stock_code", "ascending"), ("trade_date", "ascending")])
        codes = table.column("stock_code").to_numpy(zero_copy_only=False).astype(str)
        dates = table.column("trade_date").to_numpy(zero_copy_only=False).astype("datetime64[D]")
        if not np.array_equal(dates.astype(np.int64), self.days.astype(np.int64)):
            raise SystemExit("시세 행의 정렬이 PricePanel과 다릅니다.")
        opened = table.column("open_price").to_numpy(zero_copy_only=False).astype(float)
        close = table.column("close_price").to_numpy(zero_copy_only=False).astype(float)
        adjusted = table.column("adjusted_close").to_numpy(zero_copy_only=False).astype(float)
        volume = table.column("volume").to_numpy(zero_copy_only=False).astype(float)
        same_stock = np.zeros(len(codes), dtype=bool)
        same_stock[1:] = codes[1:] == codes[:-1]
        previous = np.roll(adjusted, 1)
        linked = same_stock & (adjusted > 0) & (previous > 0)
        self.traded = (opened > 0) & (close > 0) & (volume > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            intraday = np.where(self.traded, close / opened - 1, np.nan)
            overnight = np.where(
                self.traded & linked, opened * adjusted / close / previous - 1, np.nan
            )
            closing = np.where(linked, adjusted / previous - 1, np.nan)
        intraday[(intraday < INTRADAY_BOUNDS[0]) | (intraday > INTRADAY_BOUNDS[1])] = np.nan
        overnight[np.abs(overnight) > EXTREME_RETURN] = np.nan
        closing[np.abs(closing) > EXTREME_RETURN] = np.nan
        _, market_index = np.unique(self.markets, return_inverse=True)
        offset = self.days - self.days.min()
        self._market_day = market_index * (int(offset.max()) + 1) + offset
        self.intraday_raw = intraday
        self.overnight_raw = overnight
        self.close_raw = closing
        self.intraday = self._market_adjusted(intraday)
        self.overnight = self._market_adjusted(overnight)
        self.calendar = np.unique(self.days)

    def _market_adjusted(self, values: np.ndarray) -> np.ndarray:
        """같은 시장·같은 날 동일가중 평균을 뺀 값."""
        finite = np.isfinite(values)
        size = int(self._market_day.max()) + 1
        sums = np.bincount(self._market_day[finite], weights=values[finite], minlength=size)
        counts = np.bincount(self._market_day[finite], minlength=size)
        mean = np.divide(sums, counts, out=np.full(size, np.nan), where=counts > 0)
        return np.asarray(values - mean[self._market_day], float)

    def index_of(self, stock_code: str, trade_date: str) -> int | None:
        bounds = self.bounds.get(stock_code)
        if bounds is None:
            return None
        start, end = bounds
        target = (date.fromisoformat(trade_date) - EPOCH).days
        index = start + int(np.searchsorted(self.days[start:end], target))
        return index if index < end and self.days[index] == target else None


def entry_mode(
    session: str, clock: str, *, all_next_open: bool = False, listed: str | None = None
) -> str:
    """open: 사건일 시가, close: 공시 당일 종가, next_open: 다음 거래일 시가.

    listed(공시 날짜)를 주면 2016-08-01 전에는 종가 단일가 시작을 14:50으로 본다.
    """
    if session in OPEN_SESSIONS:
        return "open"
    auction = close_on(date.fromisoformat(listed), EARLY_CLOSE) if listed else EARLY_CLOSE
    if all_next_open or time.fromisoformat(clock) > auction:
        return "next_open"
    return "close"


def event_windows(
    panel: TradePanel,
    rows: list[dict[str, Any]],
    clocks: list[str],
    *,
    all_next_open: bool = False,
) -> dict[str, np.ndarray]:
    """공시마다 구간별 비정상수익과 진입 정보를 낸다. 계산할 수 없는 값은 NaN이다."""
    count = len(rows)
    names = (*WINDOWS, "limit_move", "limit", "r1", "r2", "liquidity")
    out: dict[str, np.ndarray] = {name: np.full(count, np.nan) for name in names}
    out["entry_day"] = np.full(count, -1, dtype=np.int64)
    out["traded"] = np.zeros(count, dtype=bool)
    out["mode"] = np.full(count, "", dtype="U9")
    out["market"] = np.full(count, "", dtype="U8")
    for position, (row, clock) in enumerate(zip(rows, clocks, strict=True)):
        index = panel.index_of(row["stock_code"], row["effective_trade_date"])
        if index is None:
            continue
        start, end = panel.bounds[row["stock_code"]]
        following = index + 1
        if following >= end:
            continue
        # 장중 공시는 사건일이 곧 공시 날짜다.
        mode = entry_mode(
            row["session"], clock, all_next_open=all_next_open, listed=row["effective_trade_date"]
        )
        if mode == "open":
            entry = index
            before, move = panel.overnight[index], panel.overnight_raw[index]
            first, second = panel.intraday[index], panel.abnormal[following]
            raw_first, raw_second = panel.intraday_raw[index], panel.close_raw[following]
        elif mode == "close":
            entry = index
            before, move = panel.abnormal[index], panel.close_raw[index]
            first, second = 0.0, panel.abnormal[following]
            raw_first, raw_second = 0.0, panel.close_raw[following]
        else:
            entry = following
            before = panel.abnormal[index] + panel.overnight[following]
            move = panel.overnight_raw[following]
            first, second = panel.intraday[following], 0.0
            raw_first, raw_second = panel.intraday_raw[following], 0.0
        out["mode"][position] = mode
        out["market"][position] = panel.markets[index]
        out["entry_day"][position] = panel.days[entry]
        out["traded"][position] = panel.traded[entry]
        out["limit_move"][position] = move
        out["limit"][position] = limit_on(int(panel.days[entry]))
        out["w0"][position] = before
        out["w1"][position] = first + second
        out["r1"][position] = raw_first
        out["r2"][position] = raw_second
        recent = panel.liquidity[max(start, index - 21) : index - 1]
        if np.isfinite(recent).any():
            out["liquidity"][position] = np.nanmean(recent)
        for name, last in (("w2", 5), ("w3", 20)):
            if index + last < end:
                drift = panel.abnormal[index + 2 : index + last + 1]
                if np.all(np.isfinite(drift)):
                    out[name][position] = drift.sum()
    return out


def limit_on(day: int) -> float:
    """그 진입일에 상·하한가로 보는 등락률 기준. day는 1970-01-01부터의 일수다."""
    return LIMIT_MOVE if day >= LIMIT_WIDENED_FROM else LIMIT_MOVE_NARROW


def limit_of(windows: dict[str, np.ndarray]) -> np.ndarray:
    """공시별 상·하한가 기준. 진입일을 알 수 없는 공시는 지금의 기준을 쓴다."""
    limit = windows.get("limit")
    if limit is None:
        return np.full(len(windows["limit_move"]), LIMIT_MOVE)
    return np.where(np.isfinite(limit), limit, LIMIT_MOVE)


def signals(probabilities: np.ndarray) -> np.ndarray:
    """예측 등급을 신호로 바꾼다. 호재 +1(매수), 악재 −1(매도), 중립 0."""
    return np.asarray(probabilities.argmax(axis=1) - 1, dtype=np.int64)


def eligible(
    signal: np.ndarray, windows: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, int]]:
    """신호대로 거래할 수 있는 공시와, 못 하는 까닭별 건수."""
    has_signal = signal != 0
    halted = has_signal & ~windows["traded"]
    move = windows["limit_move"]
    bound = limit_of(windows)
    limit = (
        has_signal
        & ~halted
        & (((signal > 0) & (move >= bound)) | ((signal < 0) & (move <= -bound)))
    )
    missing = has_signal & ~halted & ~limit & ~(np.isfinite(move) & np.isfinite(windows["w1"]))
    usable = has_signal & ~halted & ~limit & ~missing
    return usable, {
        "buy_signals": int((signal > 0).sum()),
        "sell_signals": int((signal < 0).sum()),
        "halted": int(halted.sum()),
        "limit_locked": int(limit.sum()),
        "missing_price": int(missing.sum()),
        "buy_trades": int((usable & (signal > 0)).sum()),
        "sell_trades": int((usable & (signal < 0)).sum()),
    }


class DayBootstrap:
    """사건일 단위 복원 추출. 모든 통계가 같은 추출을 쓰므로 차이의 차이도 짝지어진다."""

    def __init__(self, days: list[str], samples: int = BOOTSTRAP_SAMPLES) -> None:
        unique = sorted(set(days))
        lookup = {day: index for index, day in enumerate(unique)}
        self.day_index = np.array([lookup[day] for day in days])
        self.day_count = len(unique)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.draws = rng.integers(0, self.day_count, size=(samples, self.day_count))

    def mean(self, values: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
        """mask 안 평균의 점 추정과 추출별 값."""
        mask = mask & np.isfinite(values)
        sums = np.bincount(self.day_index[mask], weights=values[mask], minlength=self.day_count)
        counts = np.bincount(self.day_index[mask], minlength=self.day_count)
        with np.errstate(divide="ignore", invalid="ignore"):
            drawn = sums[self.draws].sum(axis=1) / counts[self.draws].sum(axis=1)
        point = float(values[mask].mean()) if mask.any() else float("nan")
        return point, drawn

    def spread(
        self, values: np.ndarray, buy: np.ndarray, sell: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """매수 신호 평균 − 매도 신호 평균."""
        buy_point, buy_drawn = self.mean(values, buy)
        sell_point, sell_drawn = self.mean(values, sell)
        return buy_point - sell_point, buy_drawn - sell_drawn


def interval(point: float, drawn: np.ndarray, shift: float = 0.0) -> dict[str, Any]:
    tail = 0.05 / HYPOTHESES / 2
    return {
        "value": _r(point + shift),
        "ci95": [_r(float(np.nanquantile(drawn, q)) + shift) for q in (0.025, 0.975)],
        "ci_bonferroni": [_r(float(np.nanquantile(drawn, q)) + shift) for q in (tail, 1 - tail)],
    }


def calendar_portfolio(
    entry_position: np.ndarray, first: np.ndarray, second: np.ndarray, days: int, cost: float
) -> np.ndarray:
    """진입일 묶음을 동일가중하고 자본을 절반씩 오늘·어제 묶음에 둔 일별 수익.

    first는 진입일 수익, second는 그다음 거래일 수익이다. 묶음마다 왕복 비용을 진입일에 뺀다.
    """
    counts = np.bincount(entry_position, minlength=days).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        today = np.nan_to_num(np.bincount(entry_position, weights=first, minlength=days) / counts)
        later = np.nan_to_num(np.bincount(entry_position, weights=second, minlength=days) / counts)
    daily = 0.5 * (today - cost * (counts > 0))
    daily[1:] += 0.5 * later[:-1]
    return np.asarray(daily, float)


def portfolio_stats(daily: np.ndarray, dates: list[date]) -> dict[str, Any]:
    per_year = len(daily) / ((dates[-1] - dates[0]).days / 365.25)
    curve = np.cumprod(1 + daily)
    peak = np.maximum.accumulate(np.concatenate([[1.0], curve]))[1:]
    deviation = float(daily.std(ddof=1))
    years = np.array([day.year for day in dates])
    return {
        "annual_return": _r(float(daily.mean()) * per_year, 4),
        "annual_volatility": _r(deviation * float(np.sqrt(per_year)), 4),
        "sharpe": _r(float(daily.mean()) / deviation * float(np.sqrt(per_year)), 2),
        "total_return": _r(float(curve[-1]) - 1, 4),
        "max_drawdown": _r(float((curve / peak - 1).min()), 4),
        "by_year": {
            str(year): _r(float(np.prod(1 + daily[years == year])) - 1, 4)
            for year in sorted(set(years.tolist()))
        },
    }


def portfolios(
    panel: TradePanel, signal: np.ndarray, usable: np.ndarray, windows: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """매수 − 매도 달력 시간 포트폴리오의 요약과 일별 수익."""
    traded_days = windows["entry_day"][usable]
    low = int(np.searchsorted(panel.calendar, traded_days.min()))
    high = int(np.searchsorted(panel.calendar, traded_days.max())) + 2
    calendar = panel.calendar[low : min(high, len(panel.calendar))]
    dates = [EPOCH + timedelta(days=int(day)) for day in calendar]
    series: dict[str, Any] = {"dates": [day.isoformat() for day in dates]}
    summary: dict[str, Any] = {}
    for cost in COSTS:
        legs = {}
        for name, direction in (("buy", 1), ("sell", -1)):
            picked = usable & (signal == direction)
            position = np.searchsorted(calendar, windows["entry_day"][picked])
            legs[name] = calendar_portfolio(
                position, windows["r1"][picked], windows["r2"][picked], len(calendar), 0.0
            )
            active = np.bincount(position, minlength=len(calendar)) > 0
            # 매수는 수익에서, 매도는 (−수익)에서 비용을 뺀다.
            legs[name] = legs[name] - direction * 0.5 * cost * active
        daily = legs["buy"] - legs["sell"]
        key = f"{cost:.4f}"
        summary[key] = portfolio_stats(daily, dates)
        series[key] = [round(float(value), 6) for value in daily]
    return summary, series


def deciles(
    score: np.ndarray, years: np.ndarray, windows: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """연도 안에서 점수를 10분위로 나눈 구간별 평균(그림용, 거래 규칙 아님)."""
    group = np.zeros(len(score), dtype=np.int64)
    for year in np.unique(years):
        index = np.flatnonzero(years == year)
        order = index[np.argsort(score[index], kind="stable")]
        group[order] = np.arange(len(order)) * 10 // len(order)
    return [
        {"decile": decile + 1, "n": int((group == decile).sum())}
        | {name: _r(float(np.nanmean(windows[name][group == decile]))) for name in WINDOWS}
        for decile in range(10)
    ]


def strong_signals(score: np.ndarray, years: np.ndarray) -> np.ndarray:
    """전년도 점수의 상·하위 10% 기준값으로 정한 신호. 첫 해는 신호가 없다."""
    signal = np.zeros(len(score), dtype=np.int64)
    for year in np.unique(years)[1:]:
        low, high = np.quantile(score[years == year - 1], [STRONG_QUANTILE, 1 - STRONG_QUANTILE])
        current = years == year
        signal[current & (score >= high)] = 1
        signal[current & (score <= low)] = -1
    return signal


def spread_table(
    boot: DayBootstrap, values: np.ndarray, signal: np.ndarray, usable: np.ndarray
) -> dict[str, Any]:
    buy, sell = usable & (signal > 0), usable & (signal < 0)
    return interval(*boot.spread(values, buy, sell)) | {
        "buy_n": int((buy & np.isfinite(values)).sum()),
        "sell_n": int((sell & np.isfinite(values)).sum()),
    }


def analyze(
    panel: TradePanel,
    rows: list[dict[str, Any]],
    clocks: list[str],
    probabilities: dict[str, np.ndarray],
    *,
    main_model: str = "R-full",
    baseline: str = "S-finbert",
) -> tuple[dict[str, Any], dict[str, Any]]:
    windows = event_windows(panel, rows, clocks)
    boot = DayBootstrap([row["effective_trade_date"] for row in rows])
    years = np.array([row["year"] for row in rows])
    signal = {name: signals(values) for name, values in probabilities.items()}
    usable: dict[str, np.ndarray] = {}
    exclusions = {}
    for name in signal:
        usable[name], exclusions[name] = eligible(signal[name], windows)

    def groups(name: str) -> tuple[np.ndarray, np.ndarray]:
        return usable[name] & (signal[name] > 0), usable[name] & (signal[name] < 0)

    buy, sell = groups(main_model)
    h8_point, h8_drawn = boot.spread(windows["w1"], buy, sell)
    h9_point, h9_drawn = boot.spread(windows["w2"], buy, sell)
    base_point, base_drawn = boot.spread(windows["w1"], *groups(baseline))
    h8 = interval(h8_point, h8_drawn)
    net = interval(h8_point, h8_drawn, -2 * BASE_COST)
    if h8["ci95"][0] <= 0:
        verdict = "H8 지지 안 됨: 반응은 진입 전에 가격에 반영된다"
    elif net["ci95"][0] > 0:
        verdict = "H8 지지, 비용을 빼도 수익이 남는다"
    else:
        verdict = "H8 지지, 방향은 맞지만 비용을 넘지 못한다"

    legs: dict[str, Any] = {}
    for name in signal:
        legs[name] = {}
        for side, mask in zip(("buy", "sell"), groups(name), strict=True):
            means = {window: boot.mean(windows[window], mask) for window in WINDOWS}
            before, tradable = means["w0"][0], means["w1"][0]
            legs[name][side] = {
                "n": int(mask.sum()),
                "pre_reflected_share": _r(before / (before + tradable), 3),
            } | {window: interval(*pair) for window, pair in means.items()}

    main_signal, main_usable = signal[main_model], usable[main_model]
    breakdown: dict[str, Any] = {}
    cuts = {
        "by_year": {str(year): years == year for year in np.unique(years)},
        "by_market": {str(m): windows["market"] == m for m in np.unique(windows["market"]) if m},
        "by_entry": {
            "open": windows["mode"] == "open",
            "close": windows["mode"] == "close",
            "next_open": windows["mode"] == "next_open",
        },
        "liquid_only": {f"liquidity>={MIN_LIQUIDITY:.0e}": windows["liquidity"] >= MIN_LIQUIDITY},
    }
    for label, parts in cuts.items():
        breakdown[label] = {
            key: spread_table(boot, windows["w1"], main_signal, main_usable & mask)
            for key, mask in parts.items()
        }

    score = np.asarray(probabilities[main_model][:, 2] - probabilities[main_model][:, 0], float)
    summary, series = portfolios(panel, main_signal, main_usable, windows)
    report = {
        "n": len(rows),
        "event_days": boot.day_count,
        "sessions": dict(Counter(row["session"] for row in rows)),
        "entry_modes": dict(Counter(windows["mode"].tolist())),
        "missing_windows": {name: int(np.isnan(windows[name]).sum()) for name in WINDOWS},
        "exclusions": exclusions,
        "hypotheses": {
            "H8_tradable_spread": h8,
            "H9_drift_spread": interval(h9_point, h9_drawn),
            "H10_reaction_minus_sentiment": interval(h8_point - base_point, h8_drawn - base_drawn),
        },
        "economic_value": {
            "gross_spread": h8,
            "net_spread": {
                f"{cost:.4f}": interval(h8_point, h8_drawn, -2 * cost) for cost in COSTS
            },
            "breakeven_round_trip_cost": _r(h8_point / 2),
            "verdict": verdict,
        },
        "h9_without_entry_filter": spread_table(boot, windows["w2"], main_signal, main_signal != 0),
        "w3_spread": spread_table(boot, windows["w3"], main_signal, main_usable),
        "model_spreads_w1": {
            name: spread_table(boot, windows["w1"], signal[name], usable[name]) for name in signal
        },
        "legs": legs,
        "breakdown": breakdown,
        "deciles": deciles(score, years, windows),
        "portfolio": summary,
    }
    if len(np.unique(years)) > 1:
        strong = strong_signals(score, years)
        strong_usable, strong_exclusions = eligible(strong, windows)
        report["strong_signal"] = {
            "exclusions": strong_exclusions,
            "w1": spread_table(boot, windows["w1"], strong, strong_usable),
            "w2": spread_table(boot, windows["w2"], strong, strong_usable),
            "net_w1": {
                f"{cost:.4f}": interval(
                    *boot.spread(
                        windows["w1"], strong_usable & (strong > 0), strong_usable & (strong < 0)
                    ),
                    -2 * cost,
                )
                for cost in COSTS
            },
            "portfolio": portfolios(panel, strong, strong_usable, windows)[0],
        }
    late = event_windows(panel, rows, clocks, all_next_open=True)
    late_usable, _ = eligible(main_signal, late)
    report["sensitivity_all_next_open"] = spread_table(boot, late["w1"], main_signal, late_usable)
    return report, series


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
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/roadmap4/step1")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panel = TradePanel(args.dataset_dir / "prices_daily.parquet")
    log("prices loaded")
    times = load_times(args.times_dir)
    log(f"times loaded {len(times)}")

    rows = _read_jsonl(args.step2_dir / "rows.jsonl")
    saved = np.load(args.step2_dir / "predictions.npz")
    stacked = {
        name: np.concatenate([saved[f"{year}/{SPAN}/{name}"] for year in YEARS])
        for name in SIGNAL_MODELS
    }
    clocks = [times[row["rcept_no"]][1] for row in rows]
    walk, series = analyze(panel, rows, clocks, stacked)
    log("walk-forward done")

    whole = np.concatenate([saved[f"{year}/{SENSITIVITY_SPAN}/R-full"] for year in YEARS])
    windows = event_windows(panel, rows, clocks)
    whole_signal = signals(whole)
    whole_usable, _ = eligible(whole_signal, windows)
    boot = DayBootstrap([row["effective_trade_date"] for row in rows])
    walk["sensitivity_span_all"] = spread_table(boot, windows["w1"], whole_signal, whole_usable)

    test_rows = [row | {"year": 2026} for row in _read_jsonl(args.test_predictions)]
    test_probabilities = {
        name: np.array([row[name] for row in test_rows]) for name in SIGNAL_MODELS
    }
    test_clocks = [times[row["rcept_no"]][1] for row in test_rows]
    test, test_series = analyze(panel, test_rows, test_clocks, test_probabilities)
    log("test done")

    report = {
        "schema_version": "k-dira-roadmap4-step1/v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "settings": {
            "span": SPAN,
            "limit_move": LIMIT_MOVE,
            "costs_round_trip": list(COSTS),
            "base_cost": BASE_COST,
            "min_liquidity": MIN_LIQUIDITY,
            "strong_quantile": STRONG_QUANTILE,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "walk_forward": walk,
        "auxiliary_test_2026": test,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    (args.output_dir / "portfolio.json").write_text(
        json.dumps({"walk_forward": series, "auxiliary_test_2026": test_series}) + "\n", "utf-8"
    )
    log("done")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _r(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


if __name__ == "__main__":
    main()
