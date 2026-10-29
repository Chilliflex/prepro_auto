import numpy as np
import pandas as pd

from app.ml import suggest, train
from app.ml.export import load_bundle, save_bundle
from app.ml.inference import predict_records
from app.ml.recipe import PreproRecipe, RecipeStep
from app.ml.types import ProblemType, TrainSpec, higher_is_better


def _clf_data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 + x2 + rng.normal(0, 0.3, n)) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_suggest_no_training():
    df = _clf_data()
    out = suggest(df, TrainSpec(target="y"))
    assert out["problem_type"] == ProblemType.BINARY.value
    assert {c["model_id"] for c in out["candidate_models"]} == {
        "logistic", "random_forest", "gradient_boosting", "neural_net"}
    # ranked most-relevant-first with the recommended model flagged, neural net last
    assert out["candidate_models"][0]["recommended"] is True
    assert out["candidate_models"][0]["model_id"] == out["recommended_model_id"]
    assert out["candidate_models"][-1]["model_id"] == "neural_net"
    assert [t["id"] for t in out["tuning_options"]] == ["none", "random", "grid", "halving", "optuna"]


def test_leaderboard_sorted_by_primary_metric():
    df = _clf_data()
    art = train(df, TrainSpec(target="y", cv_folds=4),
                recipe=PreproRecipe(steps=[RecipeStep("x1", "scale_standard"),
                                           RecipeStep("x2", "scale_standard")]))
    rep = art.report
    primary = rep.primary_metric
    means = [m.cv[primary].mean for m in rep.leaderboard if m.ok and primary in m.cv]
    ordered = sorted(means, reverse=higher_is_better(primary))
    assert means == ordered
    assert rep.best.model_id == rep.leaderboard[0].model_id


def test_predict_and_export_roundtrip(tmp_path):
    df = _clf_data()
    art = train(df, TrainSpec(target="y", cv_folds=4),
                recipe=PreproRecipe(steps=[RecipeStep("x1", "scale_standard"),
                                           RecipeStep("x2", "scale_standard")]))
    path = save_bundle(art, tmp_path / "m.joblib")
    bundle = load_bundle(path)
    res = predict_records(bundle, [{"x1": 1.2, "x2": 0.4}, {"x1": -2.0, "x2": -1.0}])
    assert len(res["predictions"]) == 2
    assert "probabilities" in res and set(res["probabilities"][0]) == {"0", "1"}


def test_trusted_input_numeric_only_runs():
    df = _clf_data()
    art = train(df, TrainSpec(target="y", cv_folds=4))   # no recipe => finisher
    assert art.report.best.ok


def test_unknown_extra_column_ignored_at_predict(tmp_path):
    df = _clf_data()
    art = train(df, TrainSpec(target="y", cv_folds=4),
                recipe=PreproRecipe(steps=[RecipeStep("x1", "scale_standard"),
                                           RecipeStep("x2", "scale_standard")]))
    bundle = load_bundle(save_bundle(art, tmp_path / "m.joblib"))
    res = predict_records(bundle, [{"x1": 0.1, "x2": 0.1, "surprise": 99}])
    assert res["ignored_columns"] == ["surprise"]


def test_hyperparameter_search_sets_best_params():
    """Tuning runs a search and records the chosen params on the winning model."""
    df = _clf_data()
    art = train(df, TrainSpec(target="y", cv_folds=3, tuning="random", tuning_iter=4,
                              models=["random_forest"]),
                recipe=PreproRecipe(steps=[RecipeStep("x1", "scale_standard"),
                                           RecipeStep("x2", "scale_standard")]))
    rf = next(m for m in art.report.leaderboard if m.model_id == "random_forest")
    assert rf.ok and isinstance(rf.best_params, dict) and rf.best_params
