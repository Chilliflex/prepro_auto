"""Decide *what* we are predicting and *how* success is measured.

Two jobs:
  1. detect_problem_type  -> classification (binary/multiclass) vs regression,
     from the target's dtype and cardinality. The user can always override.
  2. select_primary_metric -> the single metric the leaderboard ranks by.
     The business goal is a *signal for the metric*, never a vibe. Accuracy is
     deliberately NOT the default: it lies on imbalanced classification and is
     undefined for regression.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .types import ProblemType


def detect_problem_type(y: pd.Series, override: Optional[ProblemType] = None) -> ProblemType:
    if override is not None:
        return override
    y = y.dropna()

    # A numeric target stored as strings ("1133.5") must not become a
    # thousands-class classification problem — that cascades into a
    # StratifiedKFold crash on singleton classes. Coerce first: if (almost)
    # everything parses as a number, treat it as the number it is.
    if not pd.api.types.is_numeric_dtype(y):
        coerced = pd.to_numeric(y, errors="coerce")
        if len(y) and coerced.notna().mean() >= 0.95:
            y = coerced.dropna()
        else:
            n_unique = y.nunique()
            if n_unique == 2:
                return ProblemType.BINARY
            # A genuinely categorical target with hundreds of near-singleton
            # classes cannot be cross-validated; make the user decide instead
            # of crashing deep inside StratifiedKFold.
            if n_unique > 50 and (n_unique / max(len(y), 1)) > 0.5:
                raise ValueError(
                    f"The target has {n_unique} distinct text values across "
                    f"{len(y)} rows — too many classes to train on. If this is "
                    "really a category, group it first; if it is a number or an "
                    "ID, pick a different target or set the problem type "
                    "explicitly."
                )
            return ProblemType.MULTICLASS

    n_unique = y.nunique()
    # Numeric but few distinct integer-like values -> treat as classes.
    is_intish = np.allclose(y.to_numpy(dtype=float) % 1, 0)
    if n_unique == 2:
        return ProblemType.BINARY
    if is_intish and n_unique <= 20 and (n_unique / max(len(y), 1)) < 0.05:
        return ProblemType.MULTICLASS
    return ProblemType.REGRESSION


def class_balance(y: pd.Series) -> dict[str, float]:
    vc = y.dropna().value_counts(normalize=True)
    return {str(k): float(v) for k, v in vc.items()}


def is_imbalanced(y: pd.Series, threshold: float = 0.20) -> bool:
    """True if the smallest class is below `threshold` of the data."""
    bal = class_balance(y)
    return bool(bal) and min(bal.values()) < threshold


# Keywords in the business goal that nudge the metric. Order matters: first hit wins.
_GOAL_HINTS = [
    (("fraud", "churn", "default", "anomaly", "rare", "detect", "catch"), "recall_pr"),
    (("rank", "score", "propensity", "likelihood", "credit risk", "risk score"), "ranking"),
    (("price", "amount", "revenue", "sales", "demand", "forecast", "cost", "value", "estimate"), "regression_goal"),
    (("calibrat", "probability", "probabilit"), "calibration"),
]


def _goal_bucket(goal: Optional[str]) -> Optional[str]:
    if not goal:
        return None
    g = goal.lower()
    for keys, bucket in _GOAL_HINTS:
        if any(k in g for k in keys):
            return bucket
    return None


def select_primary_metric(
    problem: ProblemType,
    y: pd.Series,
    business_goal: Optional[str] = None,
    override: Optional[str] = None,
) -> tuple[str, str]:
    """Return (metric_name, one-line reason)."""
    if override:
        # An unsupported override must fail HERE with a clear message. Passed
        # through silently, scorer_dict drops it, the primary metric is missing
        # from every CV result, and the leaderboard ranks all models as ties.
        from .metrics import _SKLEARN_SCORING
        if override not in _SKLEARN_SCORING:
            raise ValueError(
                f"Unsupported metric '{override}'. Supported: "
                f"{sorted(_SKLEARN_SCORING)}."
            )
        return override, f"Metric set explicitly to '{override}'."

    bucket = _goal_bucket(business_goal)

    if problem is ProblemType.REGRESSION:
        if bucket == "regression_goal":
            return "neg_rmse", "Regression goal: RMSE penalises large misses, which matter for value/price targets."
        return "neg_rmse", "Regression default: RMSE balances overall error and sensitivity to big misses."

    # classification
    imbalanced = is_imbalanced(y)
    if bucket == "recall_pr" or imbalanced:
        why = "the positive class is rare" if imbalanced else "the goal is catching positives"
        if problem is ProblemType.BINARY:
            return "average_precision", f"Imbalance-aware: PR-AUC (average precision) is honest when {why}; accuracy would be misleading."
        return "f1_macro", f"Imbalance-aware: macro-F1 weights every class equally because {why}."
    if bucket == "ranking":
        if problem is ProblemType.BINARY:
            return "roc_auc", "Ranking/scoring goal: ROC-AUC measures how well scores separate the classes."
        return "roc_auc_ovr", "Ranking/scoring goal: one-vs-rest ROC-AUC for multiclass separation."
    # balanced default
    if problem is ProblemType.BINARY:
        return "roc_auc", "Balanced binary default: ROC-AUC is threshold-independent and robust."
    return "f1_macro", "Multiclass default: macro-F1 treats all classes evenly."
