"""Statistical primitives shared by the comparison scripts.

NEW CODE (not part of CODE-AE).
"""

import numpy as np
from scipy.stats import levene, mannwhitneyu, shapiro, ttest_ind

ALPHA = 0.05


def cohens_d(baseline, proposed):
    """Standardised mean difference, positive when `proposed` scores higher.

    Uses the pooled standard deviation (manuscript equations 2 and 3).
    """
    baseline, proposed = np.asarray(baseline), np.asarray(proposed)
    n1, n2 = len(baseline), len(proposed)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(baseline, ddof=1), np.var(proposed, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(proposed) - np.mean(baseline)) / pooled_std


def interpret_cohens_d(d):
    """Conventional Cohen thresholds."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    if d < 0.5:
        return "small"
    if d < 0.8:
        return "medium"
    return "large"


def significance_marker(p_value):
    """`***` p<0.001, `**` p<0.01, `*` p<0.05, else `n.s.`."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < ALPHA:
        return "*"
    return "n.s."


def compare_auroc_groups(baseline_aurocs, proposed_aurocs):
    """Full comparison of two AUROC samples.

    :returns: dict of descriptive statistics, normality/variance diagnostics,
        two-sided and one-sided p-values for Mann-Whitney U, Welch's t and
        Student's t, and Cohen's d. Returns None if either group is empty.
    """
    if len(baseline_aurocs) == 0 or len(proposed_aurocs) == 0:
        return None

    old = np.asarray(baseline_aurocs, dtype=float)
    new = np.asarray(proposed_aurocs, dtype=float)

    def _shapiro(values):
        if len(values) < 3:
            return np.nan, np.nan, False
        stat, p = shapiro(values)
        return stat, p, p > ALPHA

    new_shapiro_stat, new_shapiro_p, new_is_normal = _shapiro(new)
    old_shapiro_stat, old_shapiro_p, old_is_normal = _shapiro(old)

    try:
        levene_stat, levene_p = levene(new, old)
        is_equal_var = levene_p > ALPHA
    except ValueError:
        levene_stat, levene_p, is_equal_var = np.nan, np.nan, True

    mw_stat, mw_p = mannwhitneyu(new, old, alternative="two-sided")
    _, mw_p_greater = mannwhitneyu(new, old, alternative="greater")
    _, mw_p_less = mannwhitneyu(new, old, alternative="less")

    welch_stat, welch_p = ttest_ind(new, old, equal_var=False, alternative="two-sided")
    _, welch_p_greater = ttest_ind(new, old, equal_var=False, alternative="greater")
    _, welch_p_less = ttest_ind(new, old, equal_var=False, alternative="less")

    student_stat, student_p = ttest_ind(new, old, equal_var=True, alternative="two-sided")

    d = cohens_d(old, new)

    return {
        "old_n": len(old), "new_n": len(new),
        "old_mean": np.mean(old), "new_mean": np.mean(new),
        "old_std": np.std(old, ddof=1), "new_std": np.std(new, ddof=1),
        "old_median": np.median(old), "new_median": np.median(new),
        "old_min": np.min(old), "old_max": np.max(old),
        "new_min": np.min(new), "new_max": np.max(new),
        "mean_diff": np.mean(new) - np.mean(old),
        "old_shapiro_stat": old_shapiro_stat, "old_shapiro_p": old_shapiro_p,
        "old_is_normal": old_is_normal,
        "new_shapiro_stat": new_shapiro_stat, "new_shapiro_p": new_shapiro_p,
        "new_is_normal": new_is_normal,
        "levene_stat": levene_stat, "levene_p": levene_p, "is_equal_var": is_equal_var,
        "mw_statistic": mw_stat, "mw_p_two_sided": mw_p,
        "mw_p_greater": mw_p_greater, "mw_p_less": mw_p_less,
        "welch_statistic": welch_stat, "welch_p_two_sided": welch_p,
        "welch_p_greater": welch_p_greater, "welch_p_less": welch_p_less,
        "student_statistic": student_stat, "student_p_two_sided": student_p,
        "cohens_d": d, "cohens_d_interpretation": interpret_cohens_d(d),
    }


def classify_outcome(mean_diff, p_value, alpha=ALPHA):
    """Bucket one comparison into the four categories of Table 6.

    Returns one of: ``sig_improved``, ``ns_improved``, ``ns_worsened``,
    ``sig_worsened``.
    """
    improved = mean_diff > 0
    significant = p_value < alpha
    if improved:
        return "sig_improved" if significant else "ns_improved"
    return "sig_worsened" if significant else "ns_worsened"


OUTCOME_ORDER = ["sig_improved", "ns_improved", "ns_worsened", "sig_worsened"]

OUTCOME_LABELS = {
    "sig_improved": "Sig. improved",
    "ns_improved": "N.S. improved",
    "ns_worsened": "N.S. worsened",
    "sig_worsened": "Sig. worsened",
}
