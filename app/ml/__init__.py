"""PrePro Auto — ML pipeline engine.

A leakage-safe, metric-driven training layer that turns a cleaned dataset (or a
PrePro Auto cleaning recipe) into a ranked model leaderboard plus a single
deployable Pipeline that both preprocesses and predicts.

    from app.ml import train, suggest, TrainSpec
    from app.ml.export import save_bundle, load_bundle
    from app.ml.inference import predict_records
"""
from __future__ import annotations

import pandas as pd

from .narrate import narrate
from .problem import (
    class_balance,
    detect_problem_type,
    is_imbalanced,
    select_primary_metric,
)
from .model_zoo import candidates_for
from .recipe import PreproRecipe
from .trainer import TrainArtifacts, train as _train
from .types import (
    LeakageGuarantee,
    ProblemType,
    TrainReport,
    TrainSpec,
)

__all__ = [
    "train", "suggest", "TrainSpec", "TrainReport", "TrainArtifacts",
    "ProblemType", "LeakageGuarantee", "PreproRecipe",
]


def train(df: pd.DataFrame, spec: TrainSpec, *, recipe: PreproRecipe | None = None) -> TrainArtifacts:
    art = _train(df, spec, recipe=recipe)
    if spec.explain:
        art.report.narrative = narrate(art.report)
    return art


def suggest(df: pd.DataFrame, spec: TrainSpec, *, leakage_safe: bool = False) -> dict:
    """Dry run for the UI: problem type, recommended metric, candidate models
    (ordered most-relevant-first, with the recommended one flagged and a
    dataset-specific fit note per model), available tuning strategies, and a
    leakage heads-up — WITHOUT training anything."""
    from .model_zoo import ranked_candidates, recommendation_reason, fit_note
    if spec.target not in df.columns:
        raise ValueError(f"Target column '{spec.target}' not found.")
    y = df[spec.target].dropna()
    n_rows = len(df)
    n_features = len(spec.feature_columns or [c for c in df.columns if c != spec.target])
    problem = detect_problem_type(y, spec.problem_type)
    metric, reason = select_primary_metric(problem, y, spec.business_goal, spec.primary_metric)

    # Dataset traits drive the recommendation, not a static list: size, width,
    # and (for classification) how rare the minority class is.
    minority = None
    if problem is not ProblemType.REGRESSION:
        balance = class_balance(y)
        minority = min(balance.values()) if balance else None
    cands, rec = ranked_candidates(problem, n_rows, n_features, spec.models,
                                   minority_fraction=minority)
    return {
        "problem_type": problem.value,
        "primary_metric": metric,
        "metric_reason": reason,
        "imbalanced": bool(problem is not ProblemType.REGRESSION and is_imbalanced(y)),
        "class_balance": class_balance(y) if problem is not ProblemType.REGRESSION else None,
        "recommended_model_id": rec,
        "recommendation_reason": recommendation_reason(problem, n_rows, n_features, minority),
        "dataset_traits": {
            "n_rows": n_rows, "n_features": n_features,
            "rows_per_feature": round(n_rows / max(n_features, 1), 1),
            "minority_fraction": round(minority, 4) if minority is not None else None,
        },
        "candidate_models": [
            {"model_id": c.model_id, "display_name": c.display_name, "reason": c.reason,
             "family": c.family, "recommended": c.model_id == rec,
             "fit_note": fit_note(c.model_id, problem, n_rows, n_features, minority)}
            for c in cands
        ],
        "tuning_options": [
            {"id": "none", "label": "None (defaults, fastest)"},
            {"id": "random", "label": "Randomized search"},
            {"id": "grid", "label": "Grid search (exhaustive)"},
            {"id": "halving", "label": "Successive halving (fast search)"},
            {"id": "optuna", "label": "Bayesian / Optuna (if installed)"},
        ],
        "leakage_guarantee": "strict" if leakage_safe else "trusted_input",
        "note": ("Leakage-safe: training re-fits preprocessing per fold from the recipe."
                 if leakage_safe else
                 "Trusted-input mode: metrics may be optimistic if the upload was "
                 "target-encoded on all rows elsewhere."),
    }
