"""Shared types for the PrePro Auto ML pipeline.

Everything the trainer, API, notebook bridge and exporter pass around is
defined here so the layers cannot drift out of sync. No heavy imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ProblemType(str, Enum):
    BINARY = "binary_classification"
    MULTICLASS = "multiclass_classification"
    REGRESSION = "regression"


class LeakageGuarantee(str, Enum):
    # Case A: we own the raw data + the unfitted recipe, so preprocessing is
    # re-fit *inside* every CV fold and on the train partition only. Metrics
    # are honest by construction.
    STRICT = "strict"
    # Case B: the user handed us a dataset they call "clean". We never saw the
    # raw data or the recipe, so we cannot prove the features weren't fit on
    # rows that now sit in the test split. We train, but we say so.
    TRUSTED_INPUT = "trusted_input"


@dataclass
class TrainSpec:
    """What the user asked for. Mirrors the /suggest + /train request body."""
    target: str
    feature_columns: Optional[list[str]] = None   # None => everything except target
    business_goal: Optional[str] = None            # free text, steers the metric
    problem_type: Optional[ProblemType] = None     # None => auto-detect
    primary_metric: Optional[str] = None           # None => derived from problem + goal
    models: Optional[list[str]] = None             # None => default candidate set
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    refit_on_full: bool = True                     # ship artifact fit on all rows
    explain: bool = False                          # ask the LLM to narrate the leaderboard
    # ── real-world split safety (b6+) ──────────────────────────────────────
    # A random split leaks for temporal and grouped data. Set ONE of these to
    # match how the data is generated, and both the holdout and every CV fold
    # respect it (no future->past leak, no entity straddling train/test).
    time_column: Optional[str] = None              # ordered holdout + TimeSeriesSplit
    group_column: Optional[str] = None             # GroupShuffleSplit holdout + GroupKFold
    # ── post-training rigor (b6+) ──────────────────────────────────────────
    calibrate: bool = False                        # ship calibrated probabilities (classification)
    importance: bool = False                       # permutation feature importance on the holdout
    tune_threshold: bool = False                   # binary: pick the F1-optimal decision threshold
    # hyperparameter search: "none" | "random" | "grid" | "halving" | "optuna"
    tuning: str = "none"
    tuning_iter: int = 25                          # budget for random/optuna search
    # developer escape hatch: bring sklearn-compatible estimators by import path
    # e.g. {"estimator": "sklearn.svm.SVR", "params": {"C": 10}, "family": "ml"}
    custom_models: Optional[list[dict]] = None
    # ── forecasting (time-series, T7) ──────────────────────────────────────
    # Predict the target `forecast_horizon` steps AHEAD (needs time_column):
    # the label becomes target.shift(-H), the last H rows are dropped, and a
    # purge gap of H rows separates train from test and every walk-forward
    # fold from its validation window. Persistence (y(t+H)=y(t)) is always
    # scored as a baseline; forecast_baseline_col names a physics estimate
    # column to score alongside it. clip_min/clip_max bound the champion's
    # predictions INSIDE the shipped pipeline (physical outputs live in
    # [0, rated]) — the evaluated config stays the shipping config.
    forecast_horizon: Optional[int] = None
    forecast_baseline_col: Optional[str] = None
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None


@dataclass
class FoldScore:
    metric: str
    mean: float
    std: float


@dataclass
class ModelResult:
    model_id: str
    display_name: str
    reason: str                                    # why this model is a candidate
    cv: dict[str, FoldScore] = field(default_factory=dict)   # cross-val on TRAIN
    holdout: dict[str, float] = field(default_factory=dict)  # single eval on TEST
    fit_seconds: float = 0.0
    failed: Optional[str] = None                   # populated if the model errored out
    family: str = "ml"                             # linear | ensemble | boosting | neural
    best_params: Optional[dict] = None             # chosen hyperparameters when tuning is on
    tuning_method: Optional[str] = None            # the search that actually ran (grid/random/...)

    @property
    def ok(self) -> bool:
        return self.failed is None


@dataclass
class LeakageReport:
    guarantee: LeakageGuarantee
    explanation: str
    warnings: list[str] = field(default_factory=list)
    suspicious_features: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrainReport:
    spec: TrainSpec
    problem_type: ProblemType
    primary_metric: str
    n_rows: int
    n_features: int
    class_balance: Optional[dict[str, float]]      # classification only
    leaderboard: list[ModelResult]                 # sorted best-first by primary CV metric
    best_model_id: str                             # the evaluated CHAMPION (only row with holdout)
    leakage: LeakageReport
    narrative: Optional[str] = None                # LLM plain-English summary (opt-in)
    run_id: Optional[str] = None
    # ── b6+ rigor add-ons ──────────────────────────────────────────────────
    split_strategy: str = "random"                 # random | time | group
    calibrated: bool = False                       # best model ships calibrated probabilities
    decision_threshold: Optional[float] = None     # binary: tuned threshold (else 0.5 default)
    feature_importance: Optional[list[dict[str, Any]]] = None  # [{feature, importance, std}] on holdout
    # ── Phase 4: selection ────────────────────────────────────────────────
    cv_winner_id: Optional[str] = None             # ranked first by CV on train
    selected_by: str = "cv"                        # "cv" (auto) | "user" (explicit choice)
    positive_class: Optional[str] = None           # binary: the class metrics treat as the event
    positive_class_reason: Optional[str] = None    # why, with the measured counts
    # ── Phase 5: evaluation detail, captured during the single test read ──
    evaluation: Optional[dict] = None              # charts/tables payload (see ml.evaluation)
    # ── forecasting (T7) ───────────────────────────────────────────────────
    forecast: Optional[dict] = None                # horizon/purge/clip facts (ml.forecast)
    baselines: Optional[dict] = None               # persistence/physics: CV + holdout + skill

    @property
    def best(self) -> ModelResult:
        return next(m for m in self.leaderboard if m.model_id == self.best_model_id)


# ---- metric direction registry: higher_is_better controls ranking ----
METRIC_DIRECTION: dict[str, bool] = {
    "accuracy": True, "f1": True, "f1_macro": True, "precision": True,
    "recall": True, "roc_auc": True, "roc_auc_ovr": True, "average_precision": True,
    "balanced_accuracy": True,
    "r2": True,
    "rmse": False, "mae": False, "mape": False, "neg_rmse": True,  # neg_* already oriented
}


def higher_is_better(metric: str) -> bool:
    return METRIC_DIRECTION.get(metric, True)
