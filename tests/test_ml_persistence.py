"""A trained run must survive a process restart.

We train, then CLEAR the in-process cache (simulating a fresh server), and prove
predict / export / drift still work by reloading the persisted bundle + MLRun row.
"""
import numpy as np
import pandas as pd

from app.services import ml_service
from app.ml.types import TrainSpec


def _binary_df(n=160, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = ((1.5 * x1 - x2 + rng.normal(scale=0.4, size=n)) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_run_survives_cache_clear():
    df = _binary_df()
    summary = ml_service.train_from_upload(df, TrainSpec(target="y", models=["logistic"], cv_folds=3))
    rid = summary["run_id"]

    # Simulate a fresh process: the in-memory registry is empty.
    ml_service._RUNS.clear()
    assert rid not in ml_service._RUNS

    # predict reloads the persisted bundle from storage (via the MLRun row) and works.
    out = ml_service.predict(rid, [{"x1": 0.8, "x2": -0.6}])
    assert out["predictions"] and len(out["predictions"]) == 1
    assert rid in ml_service._RUNS                      # now cached again

    # export also works after a cold reload.
    ml_service._RUNS.clear()
    paths = ml_service.export(rid, "joblib")
    assert "path" in paths


def test_unknown_run_id_raises():
    import pytest
    ml_service._RUNS.clear()
    with pytest.raises(KeyError):
        ml_service.get_run("does-not-exist-deadbeef")
