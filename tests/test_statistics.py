import pytest

from src.bio_toolkit.statistics import compare_groups


def test_welch_test():
    result = compare_groups([20, 22, 24, 23], [35, 37, 39, 36])

    assert result["test"] == "Welch's t-test"
    assert result["group_a_mean"] == 22.25
    assert result["group_b_mean"] == 36.75
    assert result["p_value"] < 0.05


def test_mann_whitney():
    result = compare_groups([10, 11, 12, 13], [20, 21, 22, 23], method="mann_whitney")

    assert result["test"] == "Mann-Whitney U test"
    assert result["p_value"] < 0.05


def test_invalid_method():
    with pytest.raises(ValueError):
        compare_groups([1, 2, 3], [4, 5, 6], method="invalid")


def test_insufficient_data():
    with pytest.raises(ValueError):
        compare_groups([1], [2, 3])


def test_non_finite_values():
    with pytest.raises(ValueError):
        compare_groups([1, float("nan")], [2, 3])


def test_welch_returns_effect_size():
    result = compare_groups([20, 22, 24, 23], [35, 37, 39, 36])

    assert result["effect_size_name"] == "Cohen's d"
    assert result["effect_size"] is not None
    assert result["hedges_g"] is not None


def test_welch_confidence_interval():
    result = compare_groups([20, 22, 24, 23], [35, 37, 39, 36])

    lower, upper = result["confidence_interval_95"]

    assert lower < result["mean_difference"] < upper
    assert result["confidence_interval_method"] == "Welch's t interval"


def test_descriptive_statistics():
    result = compare_groups([1, 2, 3], [4, 5, 6])

    assert result["group_a_size"] == 3
    assert result["group_b_size"] == 3
    assert result["group_a_mean"] == 2.0
    assert result["group_b_mean"] == 5.0
    assert result["group_a_std"] == 1.0


def test_mann_whitney_effect_size():
    result = compare_groups(
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        method="mann_whitney"
    )

    assert result["effect_size_name"] == "Rank-biserial correlation"
    assert result["effect_size"] == -1.0
    assert result["hedges_g"] is None


def test_mann_whitney_confidence_interval():
    result = compare_groups(
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        method="mann_whitney"
    )

    lower, upper = result["confidence_interval_95"]

    assert -1.0 <= lower <= upper <= 1.0


def test_mann_whitney_reproducibility():
    first = compare_groups(
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        method="mann_whitney"
    )

    second = compare_groups(
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        method="mann_whitney"
    )

    assert first["confidence_interval_95"] == (
        second["confidence_interval_95"]
    )


def test_invalid_bootstrap_samples():
    with pytest.raises(ValueError):
        compare_groups(
            [1, 2, 3],
            [4, 5, 6],
            method="mann_whitney",
            bootstrap_samples=10
        )


def test_non_numeric_values():
    with pytest.raises(ValueError):
        compare_groups(["a", "b"], [1, 2])
