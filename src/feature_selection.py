"""Exploratory feature selection utilities.

IMPORTANT — scope of this module
---------------------------------
The functions here are used in two contexts:

1. **Exploratory** (``notebooks/04_feature_selection.ipynb``): run on the full
   dataset to understand correlation structure and decide which features are
   redundant *by construction* (e.g. ``bvp_sdnn`` == ``bvp_ibi_std``).

2. **Production** (inside LOSO-CV, Step 6): ``select_features_by_correlation``
   will be called *per-fold* on the training split only, so no information from
   the held-out subject leaks into the feature selection decision.

All functions are pure (input → output, no side effects).
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_correlation_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute the pairwise correlation matrix for the given feature columns.

    NaN values are handled pairwise (pandas default behaviour for
    ``DataFrame.corr``), so a single missing value in one feature does not
    reduce the effective sample size for all other pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the feature columns.
    feature_cols : list[str]
        Column names to include in the correlation matrix.
    method : str, optional
        Correlation method: ``'pearson'`` (default), ``'spearman'``, or
        ``'kendall'``.

    Returns
    -------
    pd.DataFrame
        Square DataFrame of shape ``(n_features, n_features)``.
    """
    return df[feature_cols].corr(method=method)


def find_correlated_pairs(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.9,
) -> list[tuple[str, str, float]]:
    """Return all feature pairs whose absolute correlation exceeds ``threshold``.

    Only the upper triangle of the matrix is examined to avoid duplicate
    pairs and the diagonal (self-correlation = 1.0) is excluded.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Square correlation matrix as returned by
        :func:`compute_correlation_matrix`.
    threshold : float, optional
        Minimum absolute correlation to report (default 0.9).

    Returns
    -------
    list of tuple[str, str, float]
        Each entry is ``(feature_a, feature_b, correlation)`` with the
        correlation value rounded to 4 decimal places.  Sorted by
        absolute correlation descending.
    """
    features = list(corr_matrix.columns)
    n = len(features)
    pairs: list[tuple[str, str, float]] = []

    for i in range(n):
        for j in range(i + 1, n):
            r = float(corr_matrix.iloc[i, j])
            if abs(r) > threshold:
                pairs.append((features[i], features[j], round(r, 4)))

    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return pairs


def compute_feature_target_correlation(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "label",
) -> pd.Series:
    """Compute Pearson correlation between each feature and the target.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing both feature columns and the target column.
    feature_cols : list[str]
        Feature column names.
    target_col : str, optional
        Name of the binary target column (default ``'label'``).

    Returns
    -------
    pd.Series
        Signed correlation values indexed by feature name, sorted by absolute
        value descending.
    """
    target = df[target_col]
    corrs: dict[str, float] = {}
    for col in feature_cols:
        valid = df[[col, target_col]].dropna()
        if len(valid) < 2:
            corrs[col] = float("nan")
        else:
            corrs[col] = float(valid[col].corr(valid[target_col]))

    series = pd.Series(corrs, name="pearson_r_with_target")
    return series.iloc[series.abs().argsort()[::-1]]


def select_features_by_correlation(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "label",
    threshold: float = 0.9,
) -> tuple[list[str], list[str]]:
    """Greedily remove redundant features based on pairwise correlation.

    Algorithm
    ---------
    1. Compute the full correlation matrix on ``feature_cols``.
    2. Find all pairs with ``|r| > threshold``, sorted by ``|r|`` descending.
    3. For each pair where both features are still in the *keep* set:
       - Compute each feature's absolute Pearson correlation with ``target_col``.
       - Drop the feature with the **lower** absolute target-correlation.
       - Tiebreaker: drop the feature that appears **later** in ``feature_cols``
         (deterministic, reproducible).
    4. Return ``(features_to_keep, features_dropped)``.

    This is the *exploratory* version run on the full dataset.  In production
    (Step 6 LOSO-CV) this function is called on each training fold separately
    to avoid data leakage.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with feature and target columns (NaN values are handled
        pairwise by the internal correlation computation).
    feature_cols : list[str]
        Feature column names to consider.
    target_col : str, optional
        Binary target column name (default ``'label'``).
    threshold : float, optional
        Absolute correlation threshold above which one feature of a pair is
        dropped (default 0.9).

    Returns
    -------
    tuple[list[str], list[str]]
        ``(features_to_keep, features_dropped)`` — both lists preserve the
        original order from ``feature_cols``.
    """
    corr_matrix   = compute_correlation_matrix(df, feature_cols)
    target_corr   = compute_feature_target_correlation(df, feature_cols, target_col)
    corr_pairs    = find_correlated_pairs(corr_matrix, threshold=threshold)

    keep_set: set[str] = set(feature_cols)

    for feat_a, feat_b, r in corr_pairs:
        if feat_a not in keep_set or feat_b not in keep_set:
            continue  # one already dropped by a previous iteration

        r_a = abs(float(target_corr.get(feat_a, 0.0)))
        r_b = abs(float(target_corr.get(feat_b, 0.0)))

        if r_a > r_b:
            to_drop = feat_b
        elif r_b > r_a:
            to_drop = feat_a
        else:
            # Tiebreaker: drop the one that appears later in feature_cols
            idx_a = feature_cols.index(feat_a)
            idx_b = feature_cols.index(feat_b)
            to_drop = feat_a if idx_a > idx_b else feat_b

        keep_set.remove(to_drop)
        logger.info(
            "DROP  %-35s  (|r_pair|=%.4f with %-35s |r_target|: %.4f vs %.4f)",
            to_drop,
            abs(r),
            feat_a if to_drop == feat_b else feat_b,
            r_b if to_drop == feat_b else r_a,
            r_a if to_drop == feat_b else r_b,
        )

    # Preserve original order
    kept    = [f for f in feature_cols if f in keep_set]
    dropped = [f for f in feature_cols if f not in keep_set]

    logger.info(
        "Feature selection (threshold=%.2f): %d kept, %d dropped",
        threshold,
        len(kept),
        len(dropped),
    )
    return kept, dropped
