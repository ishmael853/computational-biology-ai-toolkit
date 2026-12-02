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
