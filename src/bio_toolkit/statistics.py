import numpy as np
from scipy import stats


def compare_groups(group_a, group_b, method="welch"):
    """
    Compare two independent groups of numerical observations.

    Supported methods:
    - welch: Welch's independent-samples t-test
    - mann_whitney: Mann-Whitney U test
    """

    group_a = np.asarray(group_a, dtype=float)
    group_b = np.asarray(group_b, dtype=float)

    if group_a.ndim != 1 or group_b.ndim != 1:
        raise ValueError("Both groups must be one-dimensional.")

    if len(group_a) < 2 or len(group_b) < 2:
        raise ValueError("Each group must contain at least two values.")

    if not np.all(np.isfinite(group_a)) or not np.all(np.isfinite(group_b)):
        raise ValueError("Groups cannot contain NaN or infinite values.")

    if method == "welch":
        result = stats.ttest_ind(group_a, group_b, equal_var=False)

        test_name = "Welch's t-test"

    elif method == "mann_whitney":
        result = stats.mannwhitneyu(group_a, group_b, alternative="two-sided")

        test_name = "Mann-Whitney U test"

    else:
        raise ValueError("Unsupported statistical method.")

    return {
        "test": test_name,
        "group_a_mean": round(float(np.mean(group_a)), 2),
        "group_b_mean": round(float(np.mean(group_b)), 2),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "significant_at_0.05": bool(result.pvalue < 0.05),
    }
