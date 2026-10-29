"""Phase 5 of training: the champion's evaluation detail.

Everything here is computed during the SINGLE read of the test partition — the
same pass that produced the headline metrics — and stored with the run. The
charts the UI draws later are replays of stored numbers; rendering them cannot
touch the test set again, and a run reloaded after a restart still has them.

Two honesty rules, both disclosed in the payload:

  * Every AGGREGATE — confusion matrix, per-class table, ROC/PR curves,
    residual quantiles — is computed on ALL test rows.
  * Only the POINT CLOUDS (predicted-vs-actual, residual scatter) are sampled
    past a cap, with a seeded sample, because a 100k-point scatter is
    unreadable and heavy. The payload states both counts.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .types import ProblemType

# Point clouds beyond this are sampled (seeded, disclosed). Curves are thinned
# to _CURVE_CAP evenly-spaced points — visually lossless for monotone curves.
_SCATTER_CAP = 2_000
_CURVE_CAP = 256


def _round(arr, nd=4) -> list:
    return [round(float(v), nd) for v in np.asarray(arr, dtype=float)]


def _sample_idx(n: int, cap: int, rs: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(rs)
    return np.sort(rng.choice(n, size=cap, replace=False))


def _thin(arr, cap: int) -> np.ndarray:
    """Evenly thin a curve, always keeping both endpoints."""
    a = np.asarray(arr)
    if len(a) <= cap:
        return a
    idx = np.round(np.linspace(0, len(a) - 1, cap)).astype(int)
    return a[idx]


def _event_scores(pipe, X, positive):
    """Scores oriented toward the event class: probabilities when available,
    else decision-function margins (fine for ROC/PR, which only need ranking).
    Returns (scores, kind) or (None, None)."""
    classes = list(getattr(pipe, "classes_", []))
    if positive not in classes:
        return None, None
    try:
        return pipe.predict_proba(X)[:, classes.index(positive)], "probability"
    except (AttributeError, NotImplementedError):
        pass
    try:
        d = np.asarray(pipe.decision_function(X))
        if d.ndim == 1:
            return (d if classes.index(positive) == 1 else -d), "decision score"
    except (AttributeError, NotImplementedError):
        pass
    return None, None


def _forecast_series(forecast_ctx, y, p) -> Optional[dict]:
    """Actual vs predicted (vs persistence) OVER TIME — the same single test
    read, laid along the test window's own clock. Thinned evenly with
    endpoints kept; the payload states the thinning."""
    if not forecast_ctx:
        return None
    n = len(y)
    times = forecast_ctx.get("times")
    if times is not None and len(times) == n:
        t = [str(v) for v in _thin(pd.Series(times).astype(str).to_numpy(),
                                   _CURVE_CAP)]
        x_note = "the test rows' own timestamps"
    else:
        t = [int(v) for v in _thin(np.arange(n), _CURVE_CAP)]
        x_note = "chronological position in the test window (timestamps unavailable)"
    out = {
        "horizon_steps": int(forecast_ctx["horizon_steps"]),
        "source_target": forecast_ctx["source_target"],
        "t": t,
        "actual": _round(_thin(y, _CURVE_CAP)),
        "predicted": _round(_thin(p, _CURVE_CAP)),
        "x_note": x_note,
        "thinning_note": (
            None if n <= _CURVE_CAP else
            f"Lines thinned evenly to {_CURVE_CAP} of {n:,} test points "
            f"(endpoints kept); every metric is computed on all rows."),
    }
    pers = forecast_ctx.get("persistence")
    if pers is not None:
        out["persistence"] = _round(_thin(
            pd.to_numeric(pd.Series(pers), errors="coerce").to_numpy(dtype=float),
            _CURVE_CAP))
    return out


def _over_rows(y, p) -> dict:
    """Actual and predicted in test-row order, thinned evenly with the
    endpoints kept; the payload states the thinning. Every metric is
    computed on ALL rows elsewhere — never from these points."""
    n = len(y)
    return {
        "t": [int(v) for v in _thin(np.arange(n), _CURVE_CAP)],
        "actual": _round(_thin(y, _CURVE_CAP)),
        "predicted": _round(_thin(p, _CURVE_CAP)),
        "x_note": "test sample (split order; no chronological meaning)",
        "thinning_note": (None if n <= _CURVE_CAP else
                          f"Points thinned evenly to {_CURVE_CAP} of {n:,} test rows "
                          f"(endpoints kept); every metric is computed on all rows."),
    }


def build_evaluation(problem: ProblemType, pipe, X_test, y_test,
                     positive=None, decision_threshold: Optional[float] = None,
                     random_state: int = 42, forecast_ctx: dict = None) -> dict:
    """The champion's test-read detail, JSON-safe, sized for a browser."""
    n = int(len(X_test))
    pred = pipe.predict(X_test)

    if problem is ProblemType.REGRESSION:
        y = pd.to_numeric(pd.Series(y_test), errors="coerce").to_numpy(dtype=float)
        p = np.asarray(pred, dtype=float)
        resid = y - p
        idx = _sample_idx(n, _SCATTER_CAP, random_state)
        lo = float(min(y.min(), p.min()))
        hi = float(max(y.max(), p.max()))
        q = np.quantile(resid, [0.05, 0.25, 0.5, 0.75, 0.95])
        return {
            "kind": "regression",
            "n_test": n,
            "n_shown": int(len(idx)),
            "sampling_note": (
                None if len(idx) == n else
                f"Scatter shows a seeded sample of {len(idx):,} of the {n:,} test "
                f"rows; every metric and quantile is computed on all rows."),
            "points": {"actual": _round(y[idx]), "predicted": _round(p[idx])},
            "identity_range": [round(lo, 4), round(hi, 4)],   # the y = x reference
            "residuals": {
                "mean": round(float(resid.mean()), 4),
                "std": round(float(resid.std()), 4),
                "q05": round(float(q[0]), 4), "q25": round(float(q[1]), 4),
                "median": round(float(q[2]), 4),
                "q75": round(float(q[3]), 4), "q95": round(float(q[4]), 4),
            },
            "forecast_series": _forecast_series(forecast_ctx, y, p),
            # actual vs predicted ALONG the test rows, for every regression
            # run — the forecast chart's sibling when there is no clock
            "over_rows": _over_rows(y, p),
        }

    # ---- classification: aggregates on ALL rows ----
    from sklearn.metrics import (
        confusion_matrix,
        precision_recall_curve,
        precision_recall_fscore_support,
        roc_curve,
    )

    classes = list(getattr(pipe, "classes_", []))
    labels = [str(c) for c in classes]
    cm = confusion_matrix(y_test, pred, labels=classes)
    pr, rc, f1, support = precision_recall_fscore_support(
        y_test, pred, labels=classes, zero_division=0)
    out = {
        "kind": "binary" if problem is ProblemType.BINARY else "multiclass",
        "n_test": n,
        "classes": labels,
        "confusion": [[int(v) for v in row] for row in cm],   # rows = actual, cols = predicted
        "per_class": [
            {"label": labels[i], "precision": round(float(pr[i]), 4),
             "recall": round(float(rc[i]), 4), "f1": round(float(f1[i]), 4),
             "support": int(support[i])}
            for i in range(len(labels))
        ],
    }

    if problem is ProblemType.BINARY:
        pos = positive if positive in classes else (classes[-1] if classes else None)
        scores, score_kind = _event_scores(pipe, X_test, pos)
        out["positive_class"] = str(pos) if pos is not None else None
        if scores is None:
            out["curves_note"] = ("This model exposes neither probabilities nor "
                                  "decision scores, so ROC and PR curves are unavailable.")
        else:
            yb = (np.asarray(y_test) == pos).astype(int)
            fpr, tpr, _ = roc_curve(yb, scores)
            prec, rec, _ = precision_recall_curve(yb, scores)
            out["score_kind"] = score_kind
            out["prevalence"] = round(float(yb.mean()), 4)     # PR's no-skill line
            out["roc"] = {"fpr": _round(_thin(fpr, _CURVE_CAP)),
                          "tpr": _round(_thin(tpr, _CURVE_CAP))}
            out["pr"] = {"recall": _round(_thin(rec[::-1], _CURVE_CAP)),
                         "precision": _round(_thin(prec[::-1], _CURVE_CAP))}
            if score_kind == "probability":
                out["decision_threshold"] = (round(float(decision_threshold), 3)
                                             if decision_threshold is not None else 0.5)
                out["threshold_tuned"] = decision_threshold is not None
    return out
