"""The model catalog: the searchable, categorized picker that backs Step 7.

`suggest` still recommends the curated four; the catalog exposes the FULL set so
a user can train any scikit-learn model (and the optional boosters) by id.
"""
import numpy as np
import pandas as pd
import pytest

from app.ml import train
from app.ml.model_zoo import candidates_for, catalog_descriptors, full_catalog
from app.ml.types import ProblemType, TrainSpec


def _clf(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = ((1.4 * x1 - x2 + rng.normal(0, 0.3, n)) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_catalog_groups_and_ml_flags():
    d = catalog_descriptors(ProblemType.BINARY)
    cats = [g["category"] for g in d["groups"]]
    assert "Recommended defaults" in cats
    assert any("Gradient boosting" in c for c in cats)
    models = {m["model_id"]: m for g in d["groups"] for m in g["models"]}
    # the curated four are flagged builtin
    for mid in ("logistic", "random_forest", "gradient_boosting", "neural_net"):
        assert models[mid]["builtin"] is True
    # boosters carry an install requirement + an availability flag
    assert models["xgboost"]["requires"] == "xgboost"
    assert "available" in models["xgboost"]
    # a broad spread of sklearn models is present
    for mid in ("knn", "svc", "decision_tree", "gaussian_nb", "ridge_classifier"):
        assert mid in models


def test_catalog_regression_has_regressors():
    ids = {m["model_id"] for g in catalog_descriptors(ProblemType.REGRESSION)["groups"] for m in g["models"]}
    assert {"linear_regression", "lasso", "elasticnet", "svr", "knn"} <= ids
    assert "logistic" not in ids        # classifier must not appear under regression


def test_candidates_for_resolves_catalog_ids():
    got = {c.model_id for c in candidates_for(ProblemType.BINARY, ["knn", "svc", "logistic"])}
    assert got == {"knn", "svc", "logistic"}
    # None => the curated defaults only (what `suggest` lists)
    assert {c.model_id for c in candidates_for(ProblemType.BINARY, None)} == {
        "logistic", "random_forest", "gradient_boosting", "neural_net"}


def test_full_catalog_dedupes_curated():
    cat = full_catalog(ProblemType.BINARY)
    ids = [c.model_id for c in cat]
    assert len(ids) == len(set(ids))             # no duplicate ids
    assert ids[:4] == ["gradient_boosting", "random_forest", "logistic", "neural_net"]


def test_train_a_catalog_model_reports_accuracy():
    df = _clf()
    art = train(df, TrainSpec(target="y", models=["knn", "gaussian_nb"], cv_folds=3))
    assert art.report.best.ok
    for m in art.report.leaderboard:
        # CV accuracy for every model; TEST accuracy only for the champion —
        # scoring every candidate on the test rows would spend the test set
        # on the comparison (the Phase-4 seal).
        assert m.ok and "accuracy" in m.cv
    assert "accuracy" in art.report.best.holdout
    for m in art.report.leaderboard:
        if m.model_id != art.report.best_model_id:
            assert m.holdout == {}


def test_empty_model_selection_is_rejected():
    df = _clf()
    with pytest.raises(ValueError):
        train(df, TrainSpec(target="y", models=[], cv_folds=3))
