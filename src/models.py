"""Classifier factories for the WESAD stress-detection pipeline.

Each factory returns ``(estimator, param_grid)`` where:
- ``estimator`` is a fresh, un-fitted sklearn classifier
- ``param_grid`` uses ``'clf__'`` key prefixes for use inside the
  ``Pipeline([('preprocessing', ...), ('clf', estimator)])`` built by
  :func:`src.validation.run_loso_cv_with_grid_search`.

Design notes
------------
- ``class_weight='balanced'`` is set on all classifiers that support it to
  compensate for the 78/22 non-stress/stress imbalance.  kNN does not expose
  ``class_weight``; its ``'distance'``-weighting option partially mitigates
  the imbalance by down-weighting distant majority-class neighbours.
- ``n_jobs=1`` in RandomForest: parallelism is delegated to the outer
  ``GridSearchCV(n_jobs=-1)`` to avoid nested parallelism on Windows.
- ``probability=True`` on SVC: required for ``predict_proba`` (ROC curve).
- ``random_state=42`` on every stochastic estimator for reproducibility.
"""

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def get_logistic_regression() -> tuple[LogisticRegression, dict]:
    """Logistic Regression with L2 regularisation.

    Returns
    -------
    tuple[LogisticRegression, dict]
        Estimator and ``{'clf__C': [...], 'clf__penalty': [...]}`` grid.
        4 combinations × 3 inner folds × 15 outer = 180 fits (~5 s).
    """
    estimator = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )
    param_grid = {
        "clf__C":       [0.01, 0.1, 1.0, 10.0],
        "clf__penalty": ["l2"],
    }
    return estimator, param_grid


def get_knn() -> tuple[KNeighborsClassifier, dict]:
    """k-Nearest Neighbours.

    kNN has no ``class_weight`` parameter; ``weights='distance'`` partially
    compensates for class imbalance by down-weighting distant majority samples.

    Returns
    -------
    tuple[KNeighborsClassifier, dict]
        Estimator and ``{'clf__n_neighbors': [...], 'clf__weights': [...]}`` grid.
        12 combinations × 3 inner folds × 15 outer = 540 fits (~1 s).
    """
    estimator = KNeighborsClassifier()
    param_grid = {
        "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
        "clf__weights":     ["uniform", "distance"],
    }
    return estimator, param_grid


def get_random_forest() -> tuple[RandomForestClassifier, dict]:
    """Random Forest with balanced class weighting.

    ``n_jobs=1`` inside the estimator: parallelism is handled by the outer
    ``GridSearchCV(n_jobs=-1)`` to avoid nested process spawning.

    Returns
    -------
    tuple[RandomForestClassifier, dict]
        Estimator and 12-combination param grid.
        12 combinations × 3 inner folds × 15 outer = 540 fits (~45 s with 8 cores).
    """
    estimator = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    param_grid = {
        "clf__n_estimators":     [100, 200],
        "clf__max_depth":        [None, 10, 20],
        "clf__min_samples_split": [2, 5],
    }
    return estimator, param_grid


def get_svm_rbf() -> tuple[SVC, dict]:
    """Support Vector Machine with RBF kernel.

    ``probability=True`` enables ``predict_proba`` for ROC-curve computation.

    Returns
    -------
    tuple[SVC, dict]
        Estimator and 9-combination param grid.
        9 combinations × 3 inner folds × 15 outer = 405 fits (~15 s with 8 cores).
    """
    estimator = SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    param_grid = {
        "clf__C":     [0.1, 1.0, 10.0],
        "clf__gamma": ["scale", 0.01, 0.1],
    }
    return estimator, param_grid


def get_all_classifiers() -> list[tuple[str, ClassifierMixin, dict]]:
    """Return all four classifiers as a list of ``(name, estimator, param_grid)``.

    Returns
    -------
    list of tuple[str, ClassifierMixin, dict]
        Ready to iterate in :func:`src.validation.run_loso_cv_with_grid_search`.
    """
    return [
        ("LogisticRegression", *get_logistic_regression()),
        ("kNN",                *get_knn()),
        ("RandomForest",       *get_random_forest()),
        ("SVM_RBF",            *get_svm_rbf()),
    ]
