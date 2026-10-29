"""Locks PreproRecipe.from_transformation_log against the REAL TransformationLog
shapes observed from a reviewed stage execution, without needing the DB.

It feeds dict rows shaped exactly like the ORM rows (action / column_name /
params, with `_fitted` and `none`/row-level entries present) and asserts the
recipe keeps the right steps, strips fitted values, and trains leakage-safe.
"""
import numpy as np
import pandas as pd

from app.ml.recipe import PreproRecipe
from app.ml.trainer import train
from app.ml.types import LeakageGuarantee, TrainSpec

# Mirrors the rows dumped from a real run (price target, scaled; outliers=none).
REAL_LOGS = [
    {"stage_name": "missing_values", "column_name": "total_sqft", "action": "impute_knn",
     "params": {"k": 5, "issue_count": 44, "_fitted": {"method": "knn", "k": 5, "fill_value": 1500.0}}},
    {"stage_name": "outliers", "column_name": "total_sqft", "action": "none",
     "params": {"low": 517.0, "high": 2454.0, "issue_count": 7}},
    {"stage_name": "outliers", "column_name": None, "action": "none",
     "params": {"row_indices": [20, 597, 289], "issue_count": 239}},
    {"stage_name": "scaling", "column_name": "total_sqft", "action": "scale_standard",
     "params": {"_fitted": {"mean": 1500.0, "scale": 400.0}}},
    {"stage_name": "scaling", "column_name": "bhk", "action": "scale_standard",
     "params": {"_fitted": {"mean": 2.5, "scale": 1.1}}},
    {"stage_name": "scaling", "column_name": "price", "action": "scale_standard",   # TARGET — must be skipped
     "params": {"_fitted": {"mean": 120.0, "scale": 30.0}}},
    {"stage_name": "encoding", "column_name": "location", "action": "encode_target",
     "params": {"target": "price", "smoothing": 10, "_fitted": {"target_map": {"a": 1.0}, "global_mean": 0.5}}},
    {"stage_name": "encoding", "column_name": "prop_type", "action": "encode_onehot",
     "params": {"max_categories": 10, "_fitted": {"categories": ["a", "b"], "output_columns": ["x"]}}},
]


def test_from_transformation_log_filters_correctly():
    recipe = PreproRecipe.from_transformation_log(REAL_LOGS, target="price")
    by = {(s.column, s.action) for s in recipe.steps}
    # kept
    assert ("total_sqft", "impute_knn") in by
    assert ("total_sqft", "scale_standard") in by
    assert ("bhk", "scale_standard") in by
    assert ("location", "encode_target") in by
    assert ("prop_type", "encode_onehot") in by
    # dropped: target's own step, the two 'none' steps, the row-level entry
    assert ("price", "scale_standard") not in by
    assert all(s.action != "none" for s in recipe.steps)
    assert all("row_indices" not in s.params for s in recipe.steps)
    # _fitted stripped everywhere
    assert all("_fitted" not in s.params for s in recipe.steps)
    # smoothing preserved for the target encoder
    te = next(s for s in recipe.steps if s.action == "encode_target")
    assert te.params["smoothing"] == 10


def test_recipe_from_real_logs_trains_in_original_units():
    rng = np.random.default_rng(3)
    n = 400
    loc = rng.choice([f"area_{i}" for i in range(12)], n)
    typ = rng.choice(["apartment", "villa", "plot"], n)
    sqft = rng.normal(1500, 400, n); sqft[rng.random(n) < 0.05] = np.nan
    bhk = rng.integers(1, 5, n).astype(float)
    price = 50 + 0.03 * np.nan_to_num(sqft, nan=1500) + 12 * bhk + rng.normal(0, 8, n)
    df = pd.DataFrame({"location": loc, "prop_type": typ, "total_sqft": sqft, "bhk": bhk, "price": price})

    recipe = PreproRecipe.from_transformation_log(REAL_LOGS, target="price")
    art = train(df, TrainSpec(target="price", business_goal="estimate price", cv_folds=4), recipe=recipe)
    assert art.report.leakage.guarantee is LeakageGuarantee.STRICT
    # target was NOT scaled in training => predictions are in original price units
    assert art.report.best.holdout["r2"] > 0.5
    assert 30 < float(np.mean(art.pipeline.predict(df.drop(columns=["price"])))) < 400
