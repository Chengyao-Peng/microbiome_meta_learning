"""PERMANOVA: assesses variance in multivariate microbiome data explained by
class label (disease vs. control), equivalent to vegan::adonis2() in R."""

import numpy as np
from scipy.spatial.distance import pdist, squareform


def permanova(X, y, metric='euclidean', n_permutations=999):
    """
    PERMANOVA: Tests if centroids differ between groups.

    Equivalent to vegan::adonis2() in R.

    R² = SS_between / SS_total
    F = (SS_between / df_between) / (SS_within / df_within)

    Args:
        X: Feature matrix (n_samples, n_features)
        y: Group labels
        metric: Distance metric
        n_permutations: Number of permutations

    Returns:
        dict with R², F-statistic, p-value
    """
    n = len(y)
    groups = np.unique(y)
    k = len(groups)

    # Compute distance matrix
    D = squareform(pdist(X, metric=metric))
    D2 = D ** 2  # Squared distances

    # Calculate SS_total (using distance-based formula)
    ss_total = np.sum(D2) / (2 * n)

    # Calculate SS_within
    ss_within = 0
    for g in groups:
        mask = y == g
        n_g = mask.sum()
        if n_g > 1:
            D_g = D2[np.ix_(mask, mask)]
            ss_within += np.sum(D_g) / (2 * n_g)

    # SS_between = SS_total - SS_within
    ss_between = ss_total - ss_within

    # R² (effect size)
    r2 = ss_between / ss_total if ss_total > 0 else 0

    # F-statistic
    df_between = k - 1
    df_within = n - k
    f_stat = (ss_between / df_between) / (ss_within / df_within) if ss_within > 0 else 0

    # Permutation test
    f_perm = np.zeros(n_permutations)
    for i in range(n_permutations):
        y_perm = np.random.permutation(y)
        ss_within_perm = 0
        for g in groups:
            mask = y_perm == g
            n_g = mask.sum()
            if n_g > 1:
                D_g = D2[np.ix_(mask, mask)]
                ss_within_perm += np.sum(D_g) / (2 * n_g)
        ss_between_perm = ss_total - ss_within_perm
        f_perm[i] = (ss_between_perm / df_between) / (ss_within_perm / df_within) if ss_within_perm > 0 else 0

    p_value = (np.sum(f_perm >= f_stat) + 1) / (n_permutations + 1)

    return {
        'method': 'PERMANOVA',
        'r2': r2,
        'f_statistic': f_stat,
        'p_value': p_value,
        'df_between': df_between,
        'df_within': df_within
    }
