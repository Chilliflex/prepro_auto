"""
Forecast-mode primitives: horizon targets, purge gaps, baselines, clipping.

A forecasting run predicts the target H steps AHEAD. That single fact drives
four mechanics, all implemented here and shared — by identity — between the
Phase-1 preview and the training run, so what the preview shows is exactly
what trains:

  1. Horizon target.  `apply_forecast_spec` sorts by the time column and
     builds `{target}__h{H} = target.shift(-H)`; the last H rows have no
     future to point at and are dropped (count disclosed). The ORIGINAL
     target column stays among the features — the value at time t is the
     lag-0 autoregressive feature, the single strongest predictor.

  2. Purge gaps.  A training row's LABEL lives H steps in its future. Without
     a gap, the last H train rows carry labels from inside the test window
     (and inside each CV validation fold) — test values leaking into training
     through the labels. The chronological holdout therefore drops the H rows
     before the test cut, and the walk-forward CV uses TimeSeriesSplit's
     `gap=H`. Both counts are disclosed, never silent.

  3. Baselines.  Persistence — predict y(t+H) = y(t) — is the reference every
     forecaster must beat; a physics estimate column (clear-sky × capacity,
     power-curve output) can join it. Both are scored with the SAME folds and
     the SAME single test read as the models, and the champion's skill
     (1 − error_model / error_baseline) is reported against each.

  4. Serve-time clipping.  Physical outputs live in [0, rated]. ClipRegressor
     wraps the champion INSIDE the shipped pipeline, so the evaluated
     configuration and the shipping configuration stay one and the same.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from .types import TrainSpec


def apply_forecast_spec(df: pd.DataFrame, spec: TrainSpec):
    """
    Returns (df2, spec2, info). A no-op (info None) when the spec carries no
    forecast_horizon. Otherwise: rows sorted chronologically, the shifted
    target appended, the un-labelable tail dropped, and spec.target rewritten
    to the new column.
    """
    horizon = getattr(spec, "forecast_horizon", None)
    if not horizon:
        return df, spec, None
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("forecast_horizon must be ≥ 1 step ahead.")
    if not spec.time_column:
        raise ValueError(
            "Forecasting needs spec.time_column — 'H steps ahead' is only "
            "defined on time-ordered rows. (Time-series jobs fill it from "
            "the Time Index stage automatically.)"
        )
    if spec.time_column not in df.columns:
        raise ValueError(f"Time column '{spec.time_column}' not found in data.")
    if spec.target not in df.columns:
        raise ValueError(f"Target column '{spec.target}' not found in data.")
    if not pd.api.types.is_numeric_dtype(df[spec.target]):
        raise ValueError(
            f"Forecast target '{spec.target}' must be numeric — forecasting "
            f"is a regression on future values."
        )

    out_name = f"{spec.target}__h{horizon}"
    if out_name in df.columns:
        raise ValueError(
            f"Column '{out_name}' already exists — a previous horizon build? "
            f"Drop or rename it first."
        )

    # Same time-parse rule the split module uses.
    key = pd.to_datetime(df[spec.time_column], errors="coerce", format="mixed")
    if key.isna().all():
        key = pd.to_numeric(df[spec.time_column], errors="coerce")
    order = np.argsort(key.rank(method="first", na_option="bottom").to_numpy(),
                       kind="stable")
    df2 = df.iloc[order].reset_index(drop=True).copy()
    df2[out_name] = pd.to_numeric(df2[spec.target], errors="coerce").shift(-horizon)

    n_before = len(df2)
    df2 = df2.iloc[: n_before - horizon].reset_index(drop=True)

    baseline_col = getattr(spec, "forecast_baseline_col", None)
    if baseline_col and baseline_col not in df2.columns:
        raise ValueError(
            f"forecast_baseline_col '{baseline_col}' not found in data — it "
            f"must be a column holding a physics estimate of the target."
        )

    info = {
        "horizon_steps": horizon,
        "source_target": spec.target,
        "target": out_name,
        "n_dropped_tail": horizon,
        "purge_gap": horizon,
        "baseline_columns": {"persistence": spec.target,
                             **({"physics": baseline_col} if baseline_col else {})},
        "note": (
            f"Label = '{spec.target}' {horizon} step(s) ahead; the last "
            f"{horizon} row(s) have no future to point at and were dropped. "
            f"The current value of '{spec.target}' remains a FEATURE (lag-0 "
            f"autoregression). A gap of {horizon} row(s) separates train "
            f"from test, and each walk-forward fold from its validation "
            f"window — a training row's label may never come from inside "
            f"the rows that judge it."
        ),
    }
    return df2, replace(spec, target=out_name), info


class ClipRegressor(BaseEstimator, RegressorMixin):
    """Clips predictions to physical bounds INSIDE the shipped pipeline, so
    the evaluated configuration is the shipping configuration."""

    def __init__(self, estimator=None, clip_min=None, clip_max=None):
        self.estimator = estimator
        self.clip_min = clip_min
        self.clip_max = clip_max

    def fit(self, X, y=None, **kw):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, **kw)
        return self

    def predict(self, X):
        pred = self.estimator_.predict(X)
        lo = self.clip_min if self.clip_min is not None else -np.inf
        hi = self.clip_max if self.clip_max is not None else np.inf
        return np.clip(pred, lo, hi)


def baseline_cv_scores(X_train: pd.DataFrame, y_train: pd.Series, cv,
                       columns: dict[str, str]) -> dict:
    """Per-fold RMSE/MAE of each baseline column against the shifted target,
    on the SAME validation windows the models were scored on. Baselines have
    nothing to fit, so only the validation rows of each fold are read."""
    out: dict = {}
    Xr = X_train.reset_index(drop=True)
    yr = pd.Series(y_train).reset_index(drop=True)
    for name, col in columns.items():
        if col not in Xr.columns:
            continue     # split keys are not features; persistence needs the column
        rmses, maes = [], []
        for _tr, va in cv.split(Xr, yr):
            pred = pd.to_numeric(Xr.iloc[va][col], errors="coerce")
            truth = yr.iloc[va]
            ok = pred.notna() & truth.notna()
            if int(ok.sum()) < 2:
                continue
            err = (truth[ok].to_numpy(dtype="float64")
                   - pred[ok].to_numpy(dtype="float64"))
            rmses.append(float(np.sqrt(np.mean(err ** 2))))
            maes.append(float(np.mean(np.abs(err))))
        if rmses:
            out[name] = {
                "column": col,
                "cv": {"rmse": {"mean": round(float(np.mean(rmses)), 6),
                                "std": round(float(np.std(rmses)), 6)},
                       "mae": {"mean": round(float(np.mean(maes)), 6),
                               "std": round(float(np.std(maes)), 6)}},
            }
    return out


def baseline_holdout_scores(X_test: pd.DataFrame, y_test: pd.Series,
                            baselines: dict, champion_holdout: dict) -> dict:
    """The baselines' SINGLE test read — the same rows, the same moment, as
    the champion's — plus the champion's skill against each:
    skill = 1 − error_model / error_baseline (positive = beats the baseline)."""
    out: dict = {}
    yr = pd.Series(y_test).reset_index(drop=True)
    Xr = X_test.reset_index(drop=True)
    for name, b in baselines.items():
        pred = pd.to_numeric(Xr[b["column"]], errors="coerce")
        ok = pred.notna() & yr.notna()
        entry = dict(b)
        if int(ok.sum()) >= 2:
            err = (yr[ok].to_numpy(dtype="float64")
                   - pred[ok].to_numpy(dtype="float64"))
            hold = {"rmse": round(float(np.sqrt(np.mean(err ** 2))), 6),
                    "mae": round(float(np.mean(np.abs(err))), 6)}
            entry["holdout"] = hold
            skill = {}
            for m in ("rmse", "mae"):
                if champion_holdout.get(m) is not None and hold[m] > 0:
                    skill[m] = round(1.0 - champion_holdout[m] / hold[m], 4)
            entry["champion_skill"] = skill
            entry["skill_note"] = (
                "skill = 1 − error_model/error_baseline; positive means the "
                "champion beats this baseline, 0 means it matches it"
            )
        out[name] = entry
    return out
