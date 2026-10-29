import numpy as np
import pandas as pd

from app.ml.problem import detect_problem_type, select_primary_metric
from app.ml.types import ProblemType


def test_detect_binary_numeric():
    y = pd.Series(np.random.default_rng(0).integers(0, 2, 500))
    assert detect_problem_type(y) is ProblemType.BINARY


def test_detect_multiclass_small_ints():
    y = pd.Series(np.random.default_rng(0).integers(0, 5, 500))
    assert detect_problem_type(y) is ProblemType.MULTICLASS


def test_detect_regression_continuous():
    y = pd.Series(np.random.default_rng(0).normal(size=500))
    assert detect_problem_type(y) is ProblemType.REGRESSION


def test_detect_string_target_is_classification():
    y = pd.Series(["yes", "no"] * 100)
    assert detect_problem_type(y) is ProblemType.BINARY


def test_metric_regression_is_rmse():
    y = pd.Series(np.random.default_rng(0).normal(size=200))
    metric, _ = select_primary_metric(ProblemType.REGRESSION, y, "estimate the price")
    assert metric == "neg_rmse"


def test_metric_imbalanced_binary_is_pr_auc():
    y = pd.Series([0] * 950 + [1] * 50)            # 5% positives
    metric, _ = select_primary_metric(ProblemType.BINARY, y, None)
    assert metric == "average_precision"


def test_metric_balanced_binary_is_roc_auc():
    y = pd.Series([0, 1] * 250)
    metric, _ = select_primary_metric(ProblemType.BINARY, y, None)
    assert metric == "roc_auc"


def test_goal_overrides_to_recall_pr_for_fraud():
    y = pd.Series([0, 1] * 250)                    # balanced, but goal says fraud
    metric, _ = select_primary_metric(ProblemType.BINARY, y, "detect fraud")
    assert metric == "average_precision"
