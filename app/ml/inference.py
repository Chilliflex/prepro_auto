"""Prediction / test-playground.

The input/output test window must run the WHOLE pipeline (preprocessing then
estimator), never the bare model. Users type raw feature values; we feed them
through the exact fitted preprocessing so the prediction is what production
would produce. Missing features are left as NaN for the imputer; unknown extra
columns are dropped with a note.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def predict_records(bundle: dict, records: list[dict]) -> dict[str, Any]:
    pipe = bundle["pipeline"]
    meta = bundle["meta"]
    features = list(meta["feature_schema"].keys())

    df = pd.DataFrame(records)
    ignored = [c for c in df.columns if c not in features]
    for c in features:
        if c not in df.columns:
            df[c] = np.nan
    X = df[features]

    preds = pipe.predict(X)
    result: dict[str, Any] = {
        "predictions": [_native(p) for p in preds],
        "ignored_columns": ignored,
        "used_features": features,
    }
    if meta["problem_type"] != "regression":
        try:
            proba = pipe.predict_proba(X)
            classes = [str(c) for c in pipe.named_steps["model"].classes_]
            result["probabilities"] = [
                {cls: float(row[i]) for i, cls in enumerate(classes)} for row in proba
            ]
        except Exception:
            pass
    return result


def _native(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v if not isinstance(v, np.generic) else v.item()
