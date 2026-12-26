"""
The learner: gradient-boosted trees behind one small interface.

LightGBM when it is installed (`pip install prepro-auto[ml]`); otherwise
scikit-learn's HistGradientBoostingRegressor, which handles missing inputs the
same way. The number of trees is fixed: no early stopping, so no test data
chooses it. The seed is fixed, so a rerun gives the same model.

Loss names: "l2" (squared), "l1" (absolute), "huber", "q10" ... "q90" (quantile).
The loss should match the selection measure: the forecast that minimises MAE is
the median, which "l1" aims at.
"""

from __future__ import annotations

import numpy as np

SEED = 7
DEFAULT = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50,
           "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
           "lambda_l2": 1.0, "num_rounds": 300}
BIGGER = {"learning_rate": 0.03, "num_leaves": 31, "num_rounds": 600}


def backend() -> str:
    try:
        import lightgbm  # noqa: F401
        return "lightgbm"
    except Exception:  # noqa: BLE001 - any import failure means "not usable here"
        return "sklearn"


def _huber_delta(z: np.ndarray) -> float:
    """Where Huber switches from squared to absolute error: the median absolute
    deviation of the training target."""
    return float(np.median(np.abs(z - np.median(z)))) or 1.0


def fit(params: dict, X: np.ndarray, z: np.ndarray, w: np.ndarray | None = None):
    """Fit one model. Returns an object with .predict(X)."""
    p = {**DEFAULT, **(params or {})}
    loss = p.pop("loss", "l2")
    rounds = int(p.pop("num_rounds"))
    if backend() == "lightgbm":
        import lightgbm as lgb
        if loss.startswith("q"):
            p.update(objective="quantile", alpha=int(loss[1:]) / 100)
        else:
            p["objective"] = {"l2": "regression", "l1": "regression_l1", "huber": "huber"}[loss]
            if loss == "huber":
                p["alpha"] = _huber_delta(z)
        p.update(verbose=-1, seed=SEED, num_threads=4, deterministic=True)
        return lgb.train(p, lgb.Dataset(X, z, weight=w), num_boost_round=rounds)

    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = dict(learning_rate=p["learning_rate"], max_iter=rounds,
              max_leaf_nodes=int(p["num_leaves"]), min_samples_leaf=int(p["min_data_in_leaf"]),
              l2_regularization=float(p["lambda_l2"]), max_features=float(p["feature_fraction"]),
              early_stopping=False, random_state=SEED)
    if loss.startswith("q"):
        kw.update(loss="quantile", quantile=int(loss[1:]) / 100)
    else:
        # sklearn has no Huber loss for this estimator; absolute error is the
        # nearest robust choice and is reported as such by `loss_used`.
        kw["loss"] = {"l2": "squared_error", "l1": "absolute_error", "huber": "absolute_error"}[loss]
    return HistGradientBoostingRegressor(**kw).fit(X, z, sample_weight=w)


def loss_used(loss: str) -> str:
    """The loss that actually trains (the fallback has no Huber)."""
    if backend() == "sklearn" and loss == "huber":
        return "l1 (Huber is not available without LightGBM)"
    return loss
