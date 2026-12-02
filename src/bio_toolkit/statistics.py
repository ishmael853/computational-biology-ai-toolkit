import numpy as np
from scipy import stats


def _validate_groups(group_a, group_b):
    """Validate two independent numerical samples."""

    try:
        group_a = np.asarray(group_a, dtype=float)
        group_b = np.asarray(group_b, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Groups must contain numerical values.") from error

    if group_a.ndim != 1 or group_b.ndim != 1:
        raise ValueError("Both groups must be one-dimensional.")

    if len(group_a) < 2 or len(group_b) < 2:
        raise ValueError("Each group must contain at least two values.")

    if not np.all(np.isfinite(group_a)) or not np.all(np.isfinite(group_b)):
        raise ValueError("Groups cannot contain NaN or infinite values.")

    return group_a, group_b


def _cohens_d(group_a, group_b):
    """Calculate Cohen's d using the pooled standard deviation."""

    n_a = len(group_a)
    n_b = len(group_b)

    pooled_variance = (
        ((n_a - 1) * np.var(group_a, ddof=1))
        + ((n_b - 1) * np.var(group_b, ddof=1))
    ) / (n_a + n_b - 2)

    pooled_sd = np.sqrt(pooled_variance)
    difference = np.mean(group_a) - np.mean(group_b)

    if pooled_sd == 0:
        return 0.0 if difference == 0 else None

    return float(difference / pooled_sd)


def _hedges_g(cohens_d, group_a, group_b):
    """Apply the small-sample correction to Cohen's d."""

    if cohens_d is None:
        return None

    degrees_of_freedom = len(group_a) + len(group_b) - 2

    correction = 1 - (3 / (4 * degrees_of_freedom - 1))

    return float(cohens_d * correction)


def _effect_size_label(value, method):
    """Provide a conventional effect-size interpretation."""

    if value is None:
        return "undefined"

    magnitude = abs(value)

    if method == "welch":
        if magnitude < 0.2:
            return "negligible"
        if magnitude < 0.5:
            return "small"
        if magnitude < 0.8:
            return "medium"
        return "large"

    if magnitude < 0.1:
        return "negligible"
    if magnitude < 0.3:
        return "small"
    if magnitude < 0.5:
        return "medium"

    return "large"


def _welch_analysis(group_a, group_b):
    """Calculate Welch's t-test and confidence interval."""

    result = stats.ttest_ind(
        group_a,
        group_b,
        equal_var=False
    )

    difference = float(np.mean(group_a) - np.mean(group_b))

    variance_a = np.var(group_a, ddof=1)
    variance_b = np.var(group_b, ddof=1)

    standard_error = np.sqrt(
        variance_a / len(group_a)
        + variance_b / len(group_b)
    )

    if standard_error == 0:
        confidence_interval = (difference, difference)
        p_value = 1.0 if difference == 0 else 0.0
        statistic = 0.0 if difference == 0 else float("inf")

    else:
        degrees_of_freedom = float(result.df)

        critical_value = stats.t.ppf(
            0.975,
            degrees_of_freedom
        )

        margin = critical_value * standard_error

        confidence_interval = (
            float(difference - margin),
            float(difference + margin)
        )

        statistic = float(result.statistic)
        p_value = float(result.pvalue)

    cohens_d = _cohens_d(group_a, group_b)
    hedges_g = _hedges_g(cohens_d, group_a, group_b)

    return {
        "test": "Welch's t-test",
        "statistic": statistic,
        "effect_size_name": "Cohen's d",
        "effect_size": cohens_d,
        "hedges_g": hedges_g,
        "effect_size_interpretation": _effect_size_label(
            cohens_d, "welch"
        ),
        "confidence_interval_95": list(confidence_interval),
        "confidence_interval_method": "Welch's t interval",
        "p_value": p_value
    }


def _mann_whitney_analysis(
    group_a,
    group_b,
    bootstrap_samples,
    random_state
):
    """Calculate Mann-Whitney U and bootstrap effect-size interval."""

    result = stats.mannwhitneyu(
        group_a,
        group_b,
        alternative="two-sided"
    )

    n_a = len(group_a)
    n_b = len(group_b)

    rank_biserial = (
        (2 * float(result.statistic)) / (n_a * n_b)
    ) - 1

    rng = np.random.default_rng(random_state)

    bootstrap_effects = np.empty(bootstrap_samples)

    for index in range(bootstrap_samples):
        sample_a = rng.choice(group_a, size=n_a, replace=True)
        sample_b = rng.choice(group_b, size=n_b, replace=True)

        bootstrap_u = stats.mannwhitneyu(
            sample_a,
            sample_b,
            alternative="two-sided"
        ).statistic

        bootstrap_effects[index] = (
            (2 * float(bootstrap_u)) / (n_a * n_b)
        ) - 1

    lower, upper = np.percentile(
        bootstrap_effects,
        [2.5, 97.5]
    )

    return {
        "test": "Mann-Whitney U test",
        "statistic": float(result.statistic),
        "effect_size_name": "Rank-biserial correlation",
        "effect_size": float(rank_biserial),
        "hedges_g": None,
        "effect_size_interpretation": _effect_size_label(
            rank_biserial, "mann_whitney"
        ),
        "confidence_interval_95": [
            float(lower),
            float(upper)
        ],
        "confidence_interval_method": (
            "Percentile bootstrap for rank-biserial correlation"
        ),
        "p_value": float(result.pvalue)
    }


def compare_groups(
    group_a,
    group_b,
    method="welch",
    bootstrap_samples=2000,
    random_state=42
):
    """
    Compare two independent numerical groups.

    Supported methods:
    - welch: Welch's independent-samples t-test.
    - mann_whitney: Mann-Whitney U test.

    Confidence intervals:
    - Welch: 95% confidence interval for the difference in means.
    - Mann-Whitney: 95% bootstrap interval for rank-biserial correlation.

    The Mann-Whitney bootstrap uses a fixed random seed by default.
    """

    group_a, group_b = _validate_groups(group_a, group_b)

    if method not in {"welch", "mann_whitney"}:
        raise ValueError("Unsupported statistical method.")

    if method == "mann_whitney":
        if not isinstance(bootstrap_samples, int) or isinstance(
            bootstrap_samples, bool
        ) or bootstrap_samples < 100:
            raise ValueError(
                "bootstrap_samples must be an integer of at least 100."
            )

        if not isinstance(random_state, int) or isinstance(
            random_state, bool
        ):
            raise ValueError("random_state must be an integer.")

        analysis = _mann_whitney_analysis(
            group_a,
            group_b,
            bootstrap_samples,
            random_state
        )

    else:
        analysis = _welch_analysis(group_a, group_b)

    p_value = analysis["p_value"]

    analysis.update({
        "group_a_mean": round(float(np.mean(group_a)), 2),
        "group_b_mean": round(float(np.mean(group_b)), 2),
        "group_a_std": round(float(np.std(group_a, ddof=1)), 2),
        "group_b_std": round(float(np.std(group_b, ddof=1)), 2),
        "group_a_size": len(group_a),
        "group_b_size": len(group_b),
        "mean_difference": float(
            np.mean(group_a) - np.mean(group_b)
        ),
        "significant_at_0.05": bool(p_value < 0.05),
        "interpretation": (
            "Statistically significant difference detected."
            if p_value < 0.05
            else "No statistically significant difference detected."
        ),
        "significance_threshold": 0.05
    })

    return analysis
