from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from scripts.stress_periods import (
    macro_f1_draws,
    market_returns,
    minus,
    regime_days,
    split,
    trailing,
    verdict,
)
from scripts.tradable_returns import DayBootstrap


def test_market_returns_average_by_day_and_skip_missing() -> None:
    days = np.array([10, 10, 10, 11, 11])
    returns = np.array([0.01, 0.03, np.nan, -0.02, 0.0])
    calendar, market = market_returns(days, returns)
    assert calendar.tolist() == [10, 11]
    assert np.allclose(market, [0.02, -0.01])


def test_trailing_uses_only_earlier_days() -> None:
    market = np.array([0.10, -0.10, 0.05, 0.50])
    cumulative, volatility = trailing(market, lookback=2)
    assert np.isnan(cumulative[:2]).all()
    assert np.isclose(cumulative[2], 1.10 * 0.90 - 1)
    assert np.isclose(cumulative[3], 0.90 * 1.05 - 1)  # 그날(0.50)은 들어가지 않는다
    assert np.isclose(volatility[3], np.std([-0.10, 0.05], ddof=1))


def test_regime_days_take_quantiles_inside_the_period() -> None:
    calendar = np.arange(100, 220)
    values = np.linspace(-1.0, 1.0, 120)
    regimes = regime_days(calendar, {"return": values, "volatility": values}, 120, 219)
    crash, volatile = regimes["crash10"], regimes["volatile10"]
    # 기준 기간 100일의 하위 10%는 앞의 10일, 상위 10%는 뒤의 10일이다.
    assert crash["days"].tolist() == list(range(120, 130))
    assert volatile["days"].tolist() == list(range(210, 220))
    assert len(regimes["crash5"]["days"]) == 5
    assert len(regimes["crash20"]["days"]) == 20


def test_macro_f1_draws_match_sklearn_and_split_is_paired() -> None:
    rng = np.random.default_rng(4)
    count = 900
    days = [f"2020-01-{1 + index % 30:02d}" for index in range(count)]
    truth = rng.integers(0, 3, count)
    good = np.where(rng.random(count) < 0.6, truth, rng.integers(0, 3, count))
    poor = rng.integers(0, 3, count)
    boot = DayBootstrap(days, samples=200)
    everything = np.ones(count, dtype=bool)
    point, drawn = macro_f1_draws(boot, truth, good, everything)
    assert np.isclose(point, f1_score(truth, good, average="macro"))
    assert drawn.shape == (200,)
    assert abs(float(drawn.mean()) - point) < 0.02

    stress = np.array([int(day[-2:]) <= 10 for day in days])
    stress_point, _ = macro_f1_draws(boot, truth, good, stress)
    assert np.isclose(stress_point, f1_score(truth[stress], good[stress], average="macro"))

    def of(predicted: np.ndarray):  # type: ignore[no-untyped-def]
        return lambda mask: macro_f1_draws(boot, truth, predicted, mask)

    gap = split(minus(of(good), of(poor)), stress)
    assert gap["stress"]["ci95"][0] > 0
    assert gap["calm"]["ci95"][0] > 0
    expected = gap["stress"]["value"] - gap["calm"]["value"]
    assert abs(gap["stress_minus_calm"]["value"] - expected) < 1e-4
    judged = verdict(gap)
    assert judged["holds_in_stress"] is True
    assert judged["differs_between_periods"] is False


def test_verdict_for_negative_targets() -> None:
    entry = {
        "stress": {"value": -0.02, "ci95": [-0.03, -0.01]},
        "calm": {"value": -0.004, "ci95": [-0.005, -0.003]},
        "stress_minus_calm": {"value": -0.016, "ci95": [-0.026, -0.006]},
    }
    assert verdict(entry, negative=True) == {
        "holds_in_stress": True,
        "differs_between_periods": True,
    }
    assert verdict(entry)["holds_in_stress"] is False
