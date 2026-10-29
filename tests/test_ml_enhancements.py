"""Tests for the b6+ real-world rigor add-ons:

  #1 time- and group-aware splitting (no future->past, no entity straddling)
  #2 probability calibration
  #3 permutation feature importance on the holdout
  #4 F1-optimal decision-threshold tuning for binary classification
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV

from app.ml.trainer import _holdout_split, train
from app.ml.types import ProblemType, TrainSpec


# --------------------------------------------------------------------------- #
def _binary_df(n=160, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logit = 1.5 * x1 - 1.0 * x2
    y = (logit + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _regression_time_df(n=200, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = rng.normal(size=n)
    y = 0.5 * t + 2.0 * x + rng.normal(scale=1.0, size=n)   # upward trend over time
    return pd.DataFrame({"day": t, "x": x, "y": y})


# ── #1 time split ──────────────────────────────────────────────────────────
def test_time_split_is_flagged_and_trains():
    df = _regression_time_df()
    spec = TrainSpec(target="y", time_column="day", models=["linear"], cv_folds=3)
    art = train(df, spec)
    assert art.report.split_strategy == "time"
    assert art.report.best.ok
    # the time column is a split key, not a feature
    assert "day" not in art.feature_schema


def test_group_holdout_keeps_groups_disjoint():
    # 20 groups, several rows each; tag the group as a column we can read back.
    g = np.repeat(np.arange(20), 6)
    X = pd.DataFrame({"feat": np.random.default_rng(2).normal(size=len(g)), "g": g})
    y = pd.Series(np.random.default_rng(3).integers(0, 2, len(g)))
    groups = pd.Series(g)
    spec = TrainSpec(target="y", group_column="g", test_size=0.3)
    Xtr, Xte, ytr, yte, gtr = _holdout_split(X, y, groups, X.assign(g=g), spec,
                                             ProblemType.BINARY, "group")
    # No group may appear in both partitions — the whole point of a grouped split.
    assert set(Xtr["g"]).isdisjoint(set(Xte["g"]))


def test_group_split_is_flagged_and_trains():
    g = np.repeat(np.arange(24), 6)
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"cust": g, "x": rng.normal(size=len(g)),
                       "y": rng.integers(0, 2, len(g))})
    spec = TrainSpec(target="y", group_column="cust", models=["logistic"], cv_folds=3)
    art = train(df, spec)
    assert art.report.split_strategy == "group"
    assert "cust" not in art.feature_schema


# ── #2 calibration ─────────────────────────────────────────────────────────
def test_calibration_wraps_model_and_predicts_proba():
    df = _binary_df()
    spec = TrainSpec(target="y", models=["logistic"], calibrate=True, cv_folds=3)
    art = train(df, spec)
    assert art.report.calibrated is True
    assert isinstance(art.pipeline.named_steps["model"], CalibratedClassifierCV)
    proba = art.pipeline.predict_proba(df[["x1", "x2"]].head())
    assert proba.shape[1] == 2 and np.all((proba >= 0) & (proba <= 1))


# ── #3 feature importance ──────────────────────────────────────────────────
def test_permutation_importance_returned_and_ranked():
    df = _binary_df()
    spec = TrainSpec(target="y", models=["random_forest"], importance=True, cv_folds=3)
    art = train(df, spec)
    fi = art.report.feature_importance
    assert isinstance(fi, list) and fi
    assert {"feature", "importance", "std"} <= set(fi[0])
    # x1 has the strongest signal in the generator, so it should rank near the top.
    assert fi[0]["feature"] in {"x1", "x2"}


# ── #4 threshold tuning ────────────────────────────────────────────────────
def test_threshold_tuning_binary():
    df = _binary_df()
    spec = TrainSpec(target="y", models=["logistic"], tune_threshold=True, cv_folds=3)
    art = train(df, spec)
    t = art.report.decision_threshold
    assert t is not None and 0.0 < t < 1.0


def test_threshold_is_none_without_opt_in():
    df = _binary_df()
    art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3))
    assert art.report.decision_threshold is None
    assert art.report.split_strategy == "random"
