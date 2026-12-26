from __future__ import annotations

import numpy as np
import pytest

from scripts.alert_use import (
    band,
    big_drop,
    cross_table,
    daily_load,
    losses,
    quality,
    sellable,
    sentences,
)
from scripts.tradable_returns import DayBootstrap


def _windows() -> dict[str, np.ndarray]:
    return {
        "traded": np.array([True, True, False, True]),
        "limit_move": np.array([0.0, -0.295, 0.0, np.nan]),
        "w1": np.array([-0.02, -0.01, -0.01, -0.01]),
        "w2": np.array([-0.04, 0.0, 0.0, 0.0]),
        "w3": np.array([np.nan, 0.0, 0.0, 0.0]),
    }


def test_sellable_applies_the_same_rule_to_every_filing() -> None:
    # 하한가로 시작한 종목, 거래 정지 종목, 가격을 알 수 없는 종목은 팔 수 없다.
    assert sellable(_windows()).tolist() == [True, False, False, False]


def test_losses_run_from_the_entry_price() -> None:
    loss = losses(_windows())
    assert loss["l1"][0] == pytest.approx(-0.02)
    assert loss["l5"][0] == pytest.approx(-0.06)
    assert np.isnan(loss["l20"][0])


def test_big_drop_keeps_missing_values_missing() -> None:
    dropped = big_drop(np.array([-0.06, -0.05, -0.049, np.nan]), -0.05)
    assert dropped[:3].tolist() == [1.0, 1.0, 0.0]
    assert np.isnan(dropped[3])


def test_band_flips_the_interval_with_the_sign() -> None:
    drawn = np.linspace(-0.010, -0.006, 101)
    avoided = band(-0.008, drawn, sign=-1.0, shift=-0.003)
    assert avoided["value"] == pytest.approx(0.005)
    assert avoided["ci95"][0] < avoided["value"] < avoided["ci95"][1]
    assert avoided["ci95"] == pytest.approx([0.0031, 0.0069], abs=1e-4)


def test_daily_load_counts_days_without_alerts() -> None:
    calendar = np.array([10, 11, 12, 13])
    entry_day = np.array([10, 10, 12, 13])
    alert = np.array([True, True, True, False])
    load = daily_load(entry_day, alert, calendar)
    assert load["alerts"] == 3
    assert load["mean"] == pytest.approx(0.75)
    assert load["max"] == 2
    assert load["no_alert_day_share"] == pytest.approx(0.5)


def test_quality_reports_precision_lift_and_recall() -> None:
    days = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    boot = DayBootstrap(days, samples=200)
    main = np.array([-0.08, 0.0, -0.06, 0.0, -0.01, 0.0, 0.0, -0.07])
    loss = {"l1": main / 2, "l5": main, "l20": main}
    alert = np.array([True, False, True, False, True, False, False, False])
    base = np.ones(8, dtype=bool)
    result = quality(boot, loss, alert, base)
    drop = result["drop5"]
    assert result["n"] == 3
    assert drop["precision"]["value"] == pytest.approx(2 / 3, abs=1e-4)
    assert drop["base_rate"]["value"] == pytest.approx(3 / 8)
    assert drop["lift"]["value"] == pytest.approx((2 / 3) / (3 / 8), abs=1e-4)
    assert drop["recall"]["value"] == pytest.approx(2 / 3, abs=1e-4)
    assert (drop["caught"], drop["big_drops"]) == (2, 3)
    assert result["mean_loss"]["l5"]["value"] == pytest.approx(-0.05)


def test_quality_ignores_alerts_outside_the_base() -> None:
    boot = DayBootstrap(["d1", "d2"], samples=50)
    main = np.array([-0.10, -0.10])
    loss = {"l1": main, "l5": main, "l20": main}
    result = quality(boot, loss, np.array([True, True]), np.array([True, False]))
    assert result["n"] == 1


def test_cross_table_splits_alerts_by_sentiment() -> None:
    boot = DayBootstrap(["d1", "d1", "d2", "d2"], samples=50)
    loss = np.array([-0.06, -0.01, -0.02, 0.01])
    alert = np.array([True, True, False, False])
    sentiment = np.array([1, -1, 1, 0])
    table = cross_table(boot, loss, alert, sentiment, np.ones(4, dtype=bool))
    assert table["alert/positive"]["n"] == 1
    assert table["alert/positive"]["drop5_rate"]["value"] == pytest.approx(1.0)
    assert table["alert/negative"]["mean_l5"]["value"] == pytest.approx(-0.01)
    assert table["no_alert/neutral"]["n"] == 1
    assert table["alert/neutral"]["n"] == 0
    assert table["alert/neutral"]["mean_l5"] == {"value": None, "ci95": [None, None]}


def _report(lift_low: float, lifts: list[float], gap_low: float, holder_low: float) -> dict:
    return {
        "alerts": {"alert": {"drop5": {"lift": {"value": 1.5, "ci95": [lift_low, 2.0]}}}},
        "by_year": {str(2018 + i): {"lift": {"value": v}} for i, v in enumerate(lifts)},
        "precision_minus_sentiment": {"ci95": [gap_low, 0.1]},
        "user_value": {"holder_avoided_loss": {"0.0030": {"ci95": [holder_low, 0.01]}}},
    }


def test_sentences_follow_the_rules_written_in_advance() -> None:
    good = sentences(_report(1.2, [1.3] * 6 + [0.9] * 2, 0.01, 0.001))
    assert good["big_drops_more_frequent"]["met"]
    assert good["better_than_sentiment"]["met"]
    assert good["holder_keeps_value"]["met"]
    assert good["years_with_lift_above_1"] == "6/8"

    # 배수의 구간이 1을 넘어도 연도가 5개뿐이면 쓰지 않는다.
    unstable = sentences(_report(1.2, [1.3] * 5 + [0.9] * 3, -0.01, -0.001))
    assert not unstable["big_drops_more_frequent"]["met"]
    assert not unstable["better_than_sentiment"]["met"]
    assert not unstable["holder_keeps_value"]["met"]
    assert not unstable["use_case_claimed"]
