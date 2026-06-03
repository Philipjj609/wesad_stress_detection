"""Leave-One-Subject-Out cross-validation framework.

All data-dependent transforms (imputation, scaling, feature selection) are
computed INSIDE each fold on the training split only, so no information from
the held-out subject leaks into preprocessing.

Aggregation strategies
----------------------
Two strategies from the course slides are implemented:

- **Strategy 1 — Mean of scores**: compute metrics per fold, then average.
  Gives equal weight to every subject regardless of fold size.
- **Strategy 2 — Score of sum**: pool all per-fold predictions into a single
  vector (equivalent to summing confusion matrices) and compute metrics once.
  Gives equal weight to every *window*.
"""

import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED
from src.feature_selection import select_features_by_correlation

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. LOSO split generator
# ---------------------------------------------------------------------------

def loso_split(
    df: pd.DataFrame,
    subject_col: str = "subject_id",
) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    """Generate train/test positional index arrays for Leave-One-Subject-Out CV.

    Iterates over subjects in ascending order.  For each held-out subject the
    function yields integer *positional* indices (compatible with
    ``DataFrame.iloc``) so the caller does not need to worry about label-index
    alignment after parquet round-trips.

    Parameters
    ----------
    df : pd.DataFrame
        Full feature DataFrame with a ``subject_col`` column.
    subject_col : str, optional
        Name of the column containing subject identifiers (default
        ``'subject_id'``).

    Yields
    ------
    tuple[np.ndarray, np.ndarray, int]
        ``(train_positional_indices, test_positional_indices, held_out_subject_id)``
    """
    all_positions = np.arange(len(df))
    subject_values = df[subject_col].values

    for sid in sorted(df[subject_col].unique()):
        test_mask  = subject_values == sid
        train_idx  = all_positions[~test_mask]
        test_idx   = all_positions[test_mask]
        yield train_idx, test_idx, int(sid)


# ---------------------------------------------------------------------------
# 2. Preprocessing pipeline (no classifier)
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(
    numeric_features: list[str],  # noqa: ARG001 — documented parameter for clarity
) -> Pipeline:
    """Build a preprocessing pipeline: median imputation → z-score scaling.

    The classifier is NOT included — it is attached inside
    :func:`run_loso_cv` so that a fresh instance is created per fold.

    Feature selection is also excluded because the custom Pearson-correlation
    filter does not integrate cleanly into a ``sklearn.pipeline.Pipeline``
    (it requires access to the target column at fit time).  It is applied
    before calling this function inside each fold.

    Parameters
    ----------
    numeric_features : list[str]
        Feature column names (used as documentation; the pipeline operates
        on whatever array is passed to ``fit``/``transform``).

    Returns
    -------
    sklearn.pipeline.Pipeline
        Two-step pipeline: ``SimpleImputer(median)`` → ``StandardScaler()``.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])


# ---------------------------------------------------------------------------
# 3. Per-fold feature selection
# ---------------------------------------------------------------------------

def select_features_in_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    corr_threshold: float = 0.9,
) -> list[str]:
    """Apply correlation-based feature selection on the training fold only.

    Wraps :func:`src.feature_selection.select_features_by_correlation` so
    that the correlation matrix is estimated exclusively from training data,
    preventing any test-set leakage.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix (rows = training windows).
    y_train : pd.Series
        Training labels aligned with ``X_train``.
    feature_cols : list[str]
        Feature column names to consider.
    corr_threshold : float, optional
        Absolute Pearson correlation threshold for dropping a feature
        (default 0.9).

    Returns
    -------
    list[str]
        Feature names to retain for this fold.
    """
    train_df = X_train[feature_cols].copy()
    train_df["label"] = y_train.values

    kept, dropped = select_features_by_correlation(
        train_df, feature_cols, target_col="label", threshold=corr_threshold
    )
    logger.debug(
        "Fold feature selection: %d kept, %d dropped  (threshold=%.2f)",
        len(kept), len(dropped), corr_threshold,
    )
    return kept


# ---------------------------------------------------------------------------
# 4. Main LOSO-CV loop
# ---------------------------------------------------------------------------

def run_loso_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    classifier_factory: Callable[[], ClassifierMixin],
    classifier_name: str,
    apply_feature_selection: bool = True,
    corr_threshold: float = 0.9,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """Execute a full Leave-One-Subject-Out cross-validation.

    For each held-out subject:

    1. Split data via :func:`loso_split`.
    2. Optionally apply :func:`select_features_in_fold` on training data.
    3. Build a preprocessing pipeline and attach a fresh classifier instance.
    4. Fit the full pipeline on training data.
    5. Predict on the held-out subject's windows.
    6. Compute and store per-fold metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Full feature DataFrame including ``subject_id``, feature columns,
        and ``target_col``.
    feature_cols : list[str]
        Feature column names to use as model inputs.
    target_col : str
        Name of the binary target column (e.g. ``'label'``).
    classifier_factory : callable
        Zero-argument callable that returns a **fresh** classifier instance
        each call.  Using a factory avoids state leakage between folds.
        Example: ``lambda: DummyClassifier(strategy='most_frequent')``.
    classifier_name : str
        Human-readable name for result serialisation.
    apply_feature_selection : bool, optional
        If True, run :func:`select_features_in_fold` inside every fold
        (default True).
    corr_threshold : float, optional
        Threshold forwarded to :func:`select_features_in_fold` (default 0.9).
    random_seed : int, optional
        Not used by this function directly but stored in results for
        reproducibility documentation.

    Returns
    -------
    dict
        Keys: ``per_fold`` (list of per-fold result dicts),
        ``aggregated`` (dict from :func:`aggregate_loso_results`),
        ``classifier_name``, ``feature_selection_applied``, ``random_seed``.
    """
    per_fold: list[dict] = []

    for train_idx, test_idx, sid in loso_split(df):
        train_df = df.iloc[train_idx]
        test_df  = df.iloc[test_idx]

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test  = test_df[feature_cols]
        y_test  = test_df[target_col]

        # --- feature selection (on training only) ---
        if apply_feature_selection:
            selected = select_features_in_fold(
                X_train, y_train, feature_cols, corr_threshold=corr_threshold
            )
        else:
            selected = list(feature_cols)

        # --- build full pipeline (preprocessing + fresh classifier) ---
        preproc = build_preprocessing_pipeline(selected)
        clf     = classifier_factory()
        full_pipeline = Pipeline([
            ("preprocessing", preproc),
            ("classifier",    clf),
        ])

        full_pipeline.fit(X_train[selected], y_train)
        y_pred = full_pipeline.predict(X_test[selected])

        # --- per-fold metrics ---
        n_stress_train = int((y_train == 1).sum())
        n_stress_test  = int((y_test  == 1).sum())

        fold_result: dict = {
            "subject_id":        sid,
            "n_train":           len(train_idx),
            "n_test":            len(test_idx),
            "pct_stress_train":  round(100.0 * n_stress_train / len(train_idx), 2),
            "pct_stress_test":   round(100.0 * n_stress_test  / len(test_idx),  2),
            "n_features_used":   len(selected),
            "features_used":     selected,
            "accuracy":          float(accuracy_score(y_test, y_pred)),
            "f1_macro":          float(f1_score(y_test, y_pred, average="macro",    zero_division=0)),
            "f1_weighted":       float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "precision_macro":   float(precision_score(y_test, y_pred, average="macro",    zero_division=0)),
            "recall_macro":      float(recall_score(y_test, y_pred, average="macro",    zero_division=0)),
            "confusion_matrix":  confusion_matrix(y_test, y_pred).tolist(),
            "y_true":            [int(v) for v in y_test.values],
            "y_pred":            [int(v) for v in y_pred],
        }
        per_fold.append(fold_result)

        logger.info(
            "S%02d  test=%3d  acc=%.3f  f1_macro=%.3f  stress_in_test=%d  features=%d",
            sid,
            len(test_idx),
            fold_result["accuracy"],
            fold_result["f1_macro"],
            n_stress_test,
            len(selected),
        )

    aggregated = aggregate_loso_results(per_fold)

    return {
        "classifier_name":           classifier_name,
        "feature_selection_applied": apply_feature_selection,
        "random_seed":               random_seed,
        "per_fold":                  per_fold,
        "aggregated":                aggregated,
    }


# ---------------------------------------------------------------------------
# 5. Aggregation — two strategies
# ---------------------------------------------------------------------------

def aggregate_loso_results(per_fold_results: list[dict]) -> dict:
    """Aggregate per-fold LOSO results using two complementary strategies.

    Strategy 1 — Mean of scores
        Compute the metric for each fold independently, then take the mean
        (and standard deviation) across the 15 folds.  Gives equal weight to
        each *subject*, regardless of how many windows they contributed.

    Strategy 2 — Score of sum
        Concatenate all per-fold predictions into a single vector and compute
        metrics once on the pooled result.  Equivalent to summing all 15
        confusion matrices before computing accuracy/F1.  Gives equal weight
        to each *window*.

    Both strategies are discussed in the course slides (Lezione 19).

    Parameters
    ----------
    per_fold_results : list[dict]
        List of per-fold result dicts as returned by :func:`run_loso_cv`.

    Returns
    -------
    dict
        Contains ``strategy1_mean_of_scores`` and
        ``strategy2_score_of_sum``, each with accuracy, F1, precision, and
        recall metrics.
    """
    # Strategy 1 — mean/std of per-fold scalar metrics
    metric_keys = ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]
    s1: dict = {}
    for key in metric_keys:
        vals = np.array([fold[key] for fold in per_fold_results])
        s1[f"{key}_mean"] = float(np.mean(vals))
        s1[f"{key}_std"]  = float(np.std(vals))
        s1[f"{key}_min"]  = float(np.min(vals))
        s1[f"{key}_max"]  = float(np.max(vals))

    # Strategy 2 — pool all predictions, compute once
    all_y_true = np.concatenate([fold["y_true"] for fold in per_fold_results])
    all_y_pred = np.concatenate([fold["y_pred"] for fold in per_fold_results])

    cm_sum = np.array(
        sum(np.array(fold["confusion_matrix"]) for fold in per_fold_results)
    ).tolist()

    s2: dict = {
        "accuracy":           float(accuracy_score(all_y_true, all_y_pred)),
        "f1_macro":           float(f1_score(all_y_true, all_y_pred, average="macro",    zero_division=0)),
        "f1_weighted":        float(f1_score(all_y_true, all_y_pred, average="weighted", zero_division=0)),
        "precision_macro":    float(precision_score(all_y_true, all_y_pred, average="macro",    zero_division=0)),
        "recall_macro":       float(recall_score(all_y_true, all_y_pred, average="macro",    zero_division=0)),
        "confusion_matrix_summed": cm_sum,
        "n_windows_total":    int(len(all_y_true)),
        "n_stress_true":      int((all_y_true == 1).sum()),
        "n_stress_pred":      int((all_y_pred == 1).sum()),
    }

    return {
        "strategy1_mean_of_scores": s1,
        "strategy2_score_of_sum":   s2,
    }


# ---------------------------------------------------------------------------
# 6. Save results
# ---------------------------------------------------------------------------

class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy scalar/array types to Python natives."""

    def default(self, obj: object) -> object:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def save_loso_results(results: dict, output_path: Path) -> None:
    """Serialise LOSO results to a JSON file.

    Handles ``numpy`` scalar types (``int64``, ``float64``, ``ndarray``) by
    converting them to Python natives before serialisation.

    Parameters
    ----------
    results : dict
        Output of :func:`run_loso_cv`.
    output_path : Path
        Destination ``.json`` file path.  Parent directory must exist.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Strip per-fold y_true / y_pred from JSON to keep file size manageable
    # (they are only needed internally for Strategy 2 computation)
    results_to_save = {k: v for k, v in results.items() if k != "per_fold"}
    per_fold_slim = [
        {k: v for k, v in fold.items() if k not in ("y_true", "y_pred")}
        for fold in results.get("per_fold", [])
    ]
    results_to_save["per_fold"] = per_fold_slim

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results_to_save, fh, indent=2, cls=_NumpyEncoder, ensure_ascii=False)

    logger.info("Saved LOSO results to %s", output_path)


# ---------------------------------------------------------------------------
# 7. Nested LOSO-CV with inner GridSearchCV
# ---------------------------------------------------------------------------

def run_loso_cv_with_grid_search(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    base_estimator: ClassifierMixin,
    param_grid: dict,
    classifier_name: str,
    inner_cv_folds: int = 3,
    scoring: str = "f1_macro",
    apply_feature_selection: bool = True,
    corr_threshold: float = 0.9,
    n_jobs: int = -1,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """Execute nested LOSO-CV: outer LOSO × inner GridSearchCV.

    For each held-out subject (outer loop):

    1. Split data and optionally apply :func:`select_features_in_fold`.
    2. Build a ``Pipeline([('preprocessing', ...), ('clf', estimator)])``.
    3. Wrap it in ``GridSearchCV`` with ``StratifiedKFold`` inner splits.
    4. Fit on training, predict on the held-out test set.
    5. Store per-fold metrics, best params, predicted probabilities, and
       (when available) feature importances.

    The ``param_grid`` must use the ``'clf__'`` prefix for classifier
    parameters because the estimator is the ``'clf'`` step of the pipeline.
    Example: ``{'clf__C': [0.1, 1.0], 'clf__gamma': ['scale']}``.

    Parameters
    ----------
    df : pd.DataFrame
        Full feature DataFrame.
    feature_cols : list[str]
        Feature column names.
    target_col : str
        Binary target column name.
    base_estimator : ClassifierMixin
        Un-fitted sklearn estimator (cloned fresh in each fold).
    param_grid : dict
        GridSearchCV parameter grid with ``'clf__'`` prefixed keys.
    classifier_name : str
        Human-readable name stored in the results dict.
    inner_cv_folds : int, optional
        Number of inner ``StratifiedKFold`` splits (default 3).
    scoring : str, optional
        GridSearchCV scoring metric (default ``'f1_macro'``).
    apply_feature_selection : bool, optional
        If True, run per-fold correlation-based feature selection (default True).
    corr_threshold : float, optional
        Correlation threshold forwarded to :func:`select_features_in_fold`.
    n_jobs : int, optional
        Parallelism for ``GridSearchCV`` (default -1 = all cores).
        Set ``n_jobs=1`` in the estimator itself to avoid nested parallelism.
    random_seed : int, optional
        Used for inner ``StratifiedKFold`` shuffling and stored in output.

    Returns
    -------
    dict
        Same structure as :func:`run_loso_cv` plus:
        ``best_params_per_fold`` (list of 15 best-param dicts with ``'clf__'``
        prefix removed).  Per-fold dicts include ``best_params``,
        ``best_inner_score``, ``y_prob`` (class-1 probability, or None),
        and ``feature_importances`` (dict or None).
    """
    per_fold: list[dict] = []

    inner_cv = StratifiedKFold(
        n_splits=inner_cv_folds, shuffle=True, random_state=random_seed
    )

    for train_idx, test_idx, sid in loso_split(df):
        train_df = df.iloc[train_idx]
        test_df  = df.iloc[test_idx]

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test  = test_df[feature_cols]
        y_test  = test_df[target_col]

        # --- per-fold feature selection ---
        if apply_feature_selection:
            selected = select_features_in_fold(
                X_train, y_train, feature_cols, corr_threshold=corr_threshold
            )
        else:
            selected = list(feature_cols)

        # --- full pipeline: preprocessing → fresh estimator clone ---
        preproc  = build_preprocessing_pipeline(selected)
        pipeline = Pipeline([
            ("preprocessing", preproc),
            ("clf", clone(base_estimator)),
        ])

        # --- inner GridSearchCV ---
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=inner_cv,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
        grid_search.fit(X_train[selected], y_train)

        y_pred = grid_search.predict(X_test[selected])

        # --- predicted probabilities (for ROC; None if not available) ---
        y_prob: list[float] | None = None
        best_est = grid_search.best_estimator_
        if hasattr(best_est, "predict_proba"):
            y_prob = best_est.predict_proba(X_test[selected])[:, 1].tolist()

        # --- feature importances (RF/tree-based; None otherwise) ---
        feat_importance: dict | None = None
        clf_step = best_est.named_steps.get("clf")
        if clf_step is not None and hasattr(clf_step, "feature_importances_"):
            feat_importance = dict(
                zip(selected, [float(v) for v in clf_step.feature_importances_])
            )

        # --- clean best_params: strip 'clf__' prefix for readability ---
        best_params_clean = {
            k.replace("clf__", ""): v
            for k, v in grid_search.best_params_.items()
        }

        n_stress_train = int((y_train == 1).sum())
        n_stress_test  = int((y_test  == 1).sum())

        fold_result: dict = {
            "subject_id":          sid,
            "n_train":             len(train_idx),
            "n_test":              len(test_idx),
            "pct_stress_train":    round(100.0 * n_stress_train / len(train_idx), 2),
            "pct_stress_test":     round(100.0 * n_stress_test  / len(test_idx),  2),
            "n_features_used":     len(selected),
            "features_used":       selected,
            "best_params":         best_params_clean,
            "best_inner_score":    float(grid_search.best_score_),
            "accuracy":            float(accuracy_score(y_test, y_pred)),
            "f1_macro":            float(f1_score(y_test, y_pred, average="macro",    zero_division=0)),
            "f1_weighted":         float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "precision_macro":     float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "recall_macro":        float(recall_score(y_test, y_pred, average="macro",    zero_division=0)),
            "confusion_matrix":    confusion_matrix(y_test, y_pred).tolist(),
            "y_true":              [int(v) for v in y_test.values],
            "y_pred":              [int(v) for v in y_pred],
            "y_prob":              y_prob,
            "feature_importances": feat_importance,
        }
        per_fold.append(fold_result)

        logger.info(
            "S%02d  acc=%.3f  f1=%.3f  best=%s  inner_f1=%.3f  feats=%d",
            sid,
            fold_result["accuracy"],
            fold_result["f1_macro"],
            best_params_clean,
            fold_result["best_inner_score"],
            len(selected),
        )

    aggregated = aggregate_loso_results(per_fold)

    return {
        "classifier_name":           classifier_name,
        "feature_selection_applied": apply_feature_selection,
        "random_seed":               random_seed,
        "per_fold":                  per_fold,
        "aggregated":                aggregated,
        "best_params_per_fold":      [f["best_params"] for f in per_fold],
    }
