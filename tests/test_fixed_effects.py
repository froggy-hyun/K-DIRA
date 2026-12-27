from __future__ import annotations

import numpy as np

from scripts.fixed_effects import (
    absorb,
    coefficient,
    contrast,
    fit,
    keep_non_singletons,
    standardize,
    winsorize,
)


def _sample(seed: int = 7, count: int = 600) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 8, count)
    month = rng.integers(0, 12, count)
    day = month * 20 + rng.integers(0, 20, count)
    first = rng.normal(size=count) + 0.5 * kind
    second = rng.normal(size=count) + 0.3 * month
    outcome = 0.7 * first - 0.2 * second + 0.4 * kind - 0.1 * month + rng.normal(size=count)
    return {
        "kind": kind,
        "month": month,
        "day": day,
        "x": np.column_stack([first, second]),
        "y": outcome,
    }


def _dummies(codes: np.ndarray, *, drop_first: bool) -> np.ndarray:
    levels = np.unique(codes)[1 if drop_first else 0 :]
    return (codes[:, None] == levels[None, :]).astype(float)


def test_absorb_removes_group_means() -> None:
    data = _sample()
    swept = absorb(data["x"], [data["kind"], data["month"]])
    for codes in (data["kind"], data["month"]):
        for level in np.unique(codes):
            assert np.allclose(swept[codes == level].mean(axis=0), 0, atol=1e-8)


def test_fixed_effect_fit_matches_dummy_regression() -> None:
    data = _sample()
    result = fit(data["y"], data["x"], ["a", "b"], [data["kind"], data["month"]], data["day"])
    full = np.column_stack(
        [
            data["x"],
            _dummies(data["kind"], drop_first=False),
            _dummies(data["month"], drop_first=True),
        ]
    )
    beta, *_ = np.linalg.lstsq(full, data["y"], rcond=None)
    assert np.allclose(result["beta"], beta[:2], atol=1e-8)
    assert result["absorbed"] == 8 + 12 - 1
    assert result["n"] == 600

    # 같은 보정으로 더미 회귀에서 직접 계산한 군집 표준오차와 같아야 한다.
    residual = data["y"] - full @ beta
    bread = np.linalg.inv(full.T @ full)
    clusters = np.unique(data["day"])
    meat = np.zeros((full.shape[1], full.shape[1]))
    for cluster in clusters:
        picked = data["day"] == cluster
        score = full[picked].T @ residual[picked]
        meat += np.outer(score, score)
    count, groups = len(residual), len(clusters)
    correction = groups / (groups - 1) * (count - 1) / (count - full.shape[1])
    expected = correction * (bread @ meat @ bread)[:2, :2]
    assert np.allclose(result["covariance"], expected, rtol=1e-6)

    first = coefficient(result, "a")
    assert first["ci95"][0] < 0.7 < first["ci95"][1]
    gap = contrast(result, "a", "b")
    assert abs(gap["coef"] - (result["beta"][0] - result["beta"][1])) < 1e-6
    assert gap["se"] > 0


def test_fit_without_fixed_effects_adds_intercept() -> None:
    data = _sample()
    result = fit(data["y"] + 3.0, data["x"], ["a", "b"], [], data["day"])
    assert result["names"] == ["a", "b", "const"]
    full = np.column_stack([data["x"], np.ones(len(data["y"]))])
    beta, *_ = np.linalg.lstsq(full, data["y"] + 3.0, rcond=None)
    assert np.allclose(result["beta"], beta)
    assert result["absorbed"] == 0


def test_fit_drops_missing_rows_singletons_and_absorbed_regressors() -> None:
    data = _sample()
    outcome = data["y"].copy()
    outcome[:5] = np.nan
    kind = data["kind"].copy()
    kind[10] = 99  # 관측이 하나뿐인 유형
    same_as_kind = (kind == 3).astype(float)  # 유형 고정효과와 완전히 겹친다
    regressors = np.column_stack([data["x"], same_as_kind])
    result = fit(outcome, regressors, ["a", "b", "kind3"], [kind, data["month"]], data["day"])
    assert result["n"] == 600 - 5 - 1
    assert result["singletons_dropped"] == 1
    assert result["dropped_regressors"] == ["kind3"]
    assert result["names"] == ["a", "b"]


def test_keep_non_singletons_repeats_until_stable() -> None:
    first = np.array([0, 0, 1, 1, 2, 3])
    second = np.array([0, 0, 0, 1, 1, 1])
    # 행 4·5는 first에서 혼자다. 빼면 second의 1에 행 3만 남아 빠지고,
    # 이어서 first의 1에 행 2만 남아 빠진다.
    kept = keep_non_singletons([first, second])
    assert kept.tolist() == [True, True, False, False, False, False]


def test_standardize_and_winsorize_within_groups() -> None:
    values = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, np.nan])
    groups = np.array([0, 0, 0, 1, 1, 1, 1])
    scaled = standardize(values, groups)
    assert np.allclose(scaled[:3], scaled[3:6])
    assert np.isnan(scaled[6])
    assert abs(float(np.nanmean(standardize(values)))) < 1e-12

    wide = np.concatenate([np.arange(100.0), np.arange(100.0) * 10])
    halves = np.repeat([0, 1], 100)
    trimmed = winsorize(wide, halves, tail=0.1)
    assert trimmed[:100].min() == np.quantile(np.arange(100.0), 0.1)
    assert trimmed[100:].max() == np.quantile(np.arange(100.0) * 10, 0.9)
