"""Scorers for cross-validation and a full metric read-out on the held-out set.

The primary metric drives ranking; the rest are reported for context so the
user sees the whole picture, not a single number.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .types import ProblemType

# our metric name -> sklearn scoring string usable by cross_validate
_SKLEARN_SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "roc_auc_ovr": "roc_auc_ovr",
    "average_precision": "average_precision",
    "neg_rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def _event_scorer(metric_fn, positive):
    """A (estimator, X, y) scorer for binary ranking metrics, scored against an
    EXPLICIT positive class. sklearn's string scorers assume pos_label=1, which
    crashes on string labels and silently scores the alphabetically-last class
    otherwise; this makes CV rank by the same declared event class the holdout
    reports."""
    def score(estimator, X, y):
        yt = (np.asarray(y) == positive).astype(int)
        classes = list(estimator.classes_)
        if positive not in classes:               # a degenerate fold
            return float("nan")
        try:
            p = estimator.predict_proba(X)[:, classes.index(positive)]
        except (AttributeError, NotImplementedError):
            d = np.asarray(estimator.decision_function(X))
            # decision_function is oriented toward classes_[1]
            p = d if classes.index(positive) == 1 else -d
        return float(metric_fn(yt, p))
    return score


def scorer_dict(problem: ProblemType, primary: str, positive=None) -> dict:
    """The set of scorers cross_validate computes; always includes `primary`.

    For binary problems with a computed positive class, the probability-ranking
    scorers are bound to THAT class — so the CV board and the champion's
    holdout describe the same event.
    """
    if problem is ProblemType.REGRESSION:
        chosen = {"neg_rmse", "r2"}
    elif problem is ProblemType.BINARY:
        chosen = {"roc_auc", "average_precision", "f1_macro", "accuracy"}
    else:
        chosen = {"roc_auc_ovr", "f1_macro", "accuracy"}
    chosen.add(primary)
    out: dict = {m: _SKLEARN_SCORING[m] for m in chosen if m in _SKLEARN_SCORING}
    if problem is ProblemType.BINARY and positive is not None:
        if "roc_auc" in out:
            out["roc_auc"] = _event_scorer(roc_auc_score, positive)
        if "average_precision" in out:
            out["average_precision"] = _event_scorer(average_precision_score, positive)
    return out


def _mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def holdout_metrics(problem: ProblemType, fitted_pipe, X_test, y_test,
                    positive=None) -> dict[str, float]:
    """Single evaluation on the untouched test split — the generalization estimate.

    `positive` names the class the ranking metrics treat as the event (binary
    only). The caller computes it — the trainer passes the training partition's
    MINORITY class, because "which class is rare" is a measurable property of
    the data, whereas the old default (last in sort order) was an accident of
    label spelling. Falls back to sort order when not given.
    """
    out: dict[str, float] = {}
    if problem is ProblemType.REGRESSION:
        pred = fitted_pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        out.update(rmse=rmse, mae=float(mean_absolute_error(y_test, pred)),
                   r2=float(r2_score(y_test, pred)), mape=_mape(y_test, pred))
        return out

    pred = fitted_pipe.predict(X_test)
    out["accuracy"] = float(accuracy_score(y_test, pred))
    out["f1_macro"] = float(f1_score(y_test, pred, average="macro", zero_division=0))
    out["precision_macro"] = float(precision_score(y_test, pred, average="macro", zero_division=0))
    out["recall_macro"] = float(recall_score(y_test, pred, average="macro", zero_division=0))
    try:
        proba = fitted_pipe.predict_proba(X_test)
        classes = list(fitted_pipe.named_steps["model"].classes_)
        if problem is ProblemType.BINARY:
            pos_label = positive if positive in classes else classes[-1]
            p = proba[:, classes.index(pos_label)]
            yt = (np.asarray(y_test) == pos_label).astype(int)
            out["roc_auc"] = float(roc_auc_score(yt, p))
            out["average_precision"] = float(average_precision_score(yt, p))
        else:
            out["roc_auc_ovr"] = float(roc_auc_score(y_test, proba, multi_class="ovr", labels=classes))
    except Exception:
        pass
    return out
