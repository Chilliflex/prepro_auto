"""Replay a PrePro Auto cleaning *recipe* as a leakage-safe sklearn transformer.

This is the seam to the real product. PrePro Auto records every applied step in
`TransformationLog` rows (`action`, `column_name`, `params`), and the executor
bakes the fitted values into `params["_fitted"]` so the exported `pipeline.py`
can reproduce the cleaning EXACTLY on new data (correct for *serving*).

For *training* we must NOT reuse those all-rows fits — target encoding fit on
all rows leaks the test labels into the train features. So we take the same
ordered steps, **strip `_fitted`**, and compile them into a sklearn
ColumnTransformer whose transformers re-fit on each CV fold's training partition.

Two robustness guarantees the training matrix must always meet (raw data is
messy — string-encoded numbers like total_sqft "1133 - 1384", categoricals that
the recipe only imputed, columns the user never cleaned):

  1. **Numeric coercion.** Every numeric step is preceded by `pd.to_numeric`
     (matching the product's own `pipeline.py`, which coerces before scaling),
     so a numeric column stored as strings still works.
  2. **Completeness — no string column ever reaches the model.** A categorical
     the recipe only imputed (or never touched) is still encoded; a leftover
     column that is numeric-looking is coerced and imputed, otherwise it is
     encoded (frequency for high cardinality, one-hot for low). Nothing is
     silently dropped except an explicit `drop_column`.

`from_transformation_log` accepts the real ORM rows (anything with `.action`,
`.column_name`, `.params`) OR plain dicts, so it works against the live DB and
in tests without standing one up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from .encoders import FrequencyEncoder, MEstimateTargetEncoder

_NUMERIC_IMPUTE = {"impute_median", "impute_mean", "impute_knn", "impute_mice"}
_IMPUTE = _NUMERIC_IMPUTE | {"impute_mode", "indicator_plus_fill"}
_SCALE = {"scale_standard", "scale_minmax", "scale_robust",
          "scale_log1p", "scale_boxcox", "scale_yeojohnson"}
_ENCODE = {"encode_label", "encode_ordinal", "encode_onehot",
           "encode_frequency", "encode_target"}
_SKIP_ACTIONS = {"none", "drop_outlier_rows"}

# Cardinality at/under which a leftover/unencoded categorical is one-hot encoded;
# above it, frequency encoded (keeps the matrix from exploding).
_ONEHOT_MAX = 12


# --------------------------------------------------------------------------- #
# small transformers
# --------------------------------------------------------------------------- #
class _ToNumeric(BaseEstimator, TransformerMixin):
    """Coerce each column to float; unparseable values -> NaN (imputed next)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        return df.apply(lambda c: pd.to_numeric(c, errors="coerce")).to_numpy(dtype="float64")


class _AsStr(BaseEstimator, TransformerMixin):
    """Cast to string so encoders see a clean categorical (NaN -> '__nan__')."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        return df.where(pd.notna(df), other="__nan__").astype(str).to_numpy()


class _Clip(BaseEstimator, TransformerMixin):
    """Winsorise to fixed [low, high] thresholds captured at clean time
    (feature-distribution based, not target-derived — no leakage)."""

    def __init__(self, low: float | None = None, high: float | None = None):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        s = pd.to_numeric(pd.Series(np.asarray(X).ravel()), errors="coerce")
        if self.low is not None:
            s = s.clip(lower=self.low)
        if self.high is not None:
            s = s.clip(upper=self.high)
        return s.to_numpy().reshape(-1, 1)


def _np_log1p_clip(X):
    """Module-level (picklable) log1p on non-negative values, so the fitted
    pipeline can be saved with joblib for persistence and the joblib/ONNX export."""
    return np.log1p(np.clip(np.asarray(X, dtype="float64"), a_min=0, a_max=None))


def _log1p_safe():
    return FunctionTransformer(_np_log1p_clip, feature_names_out="one-to-one")


# --------------------------------------------------------------------------- #
# action -> estimator
# --------------------------------------------------------------------------- #
def _numeric_imputer(action: str, params: dict):
    if action == "impute_mode":
        return SimpleImputer(strategy="most_frequent")
    if action == "indicator_plus_fill":
        strat = "most_frequent" if params.get("fill") == "mode" else "median"
        return SimpleImputer(strategy=strat, add_indicator=True)
    strat = "mean" if action == "impute_mean" else "median"   # knn/mice -> median (their fallback)
    return SimpleImputer(strategy=strat)


def _scaler(action: str):
    if action == "scale_minmax":
        return MinMaxScaler()
    if action == "scale_robust":
        return RobustScaler()
    if action == "scale_log1p":
        return _log1p_safe()
    if action in ("scale_boxcox", "scale_yeojohnson"):
        return PowerTransformer(method="yeo-johnson", standardize=True)
    return StandardScaler()


def _encoder(action: str, params: dict):
    if action == "encode_target":
        return MEstimateTargetEncoder(m=float(params.get("smoothing", 10.0)))
    if action == "encode_frequency":
        return FrequencyEncoder()
    if action == "encode_onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                             max_categories=params.get("max_categories"))
    if action == "encode_ordinal":
        order = params.get("order")
        if order:
            return OrdinalEncoder(categories=[list(order)],
                                  handle_unknown="use_encoded_value", unknown_value=-1)
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)  # label


def _build_for_action(action: str, params: dict):
    if action in _IMPUTE:
        return _numeric_imputer(action, params)
    if action in _SCALE:
        return _scaler(action)
    if action == "cap_outliers":
        return _Clip(params.get("low"), params.get("high"))
    if action in _ENCODE:
        return _encoder(action, params)
    return None


@dataclass
class RecipeStep:
    column: str
    action: str
    params: dict = field(default_factory=dict)


@dataclass
class PreproRecipe:
    steps: list[RecipeStep] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    target: Optional[str] = None

    @property
    def uses_target_encoding(self) -> bool:
        return any(s.action == "encode_target" for s in self.steps)

    @classmethod
    def from_transformation_log(cls, logs: Any, target: Optional[str] = None) -> "PreproRecipe":
        steps: list[RecipeStep] = []
        dropped: list[str] = []
        for row in logs:
            action = _get(row, "action")
            column = _get(row, "column_name")
            params = dict(_get(row, "params") or {})
            params.pop("_fitted", None)            # never reuse all-rows fits for training
            if not action or action in _SKIP_ACTIONS:
                continue
            if "row_indices" in params or column is None:
                continue                            # row-level op, not a column transform
            if target is not None and column == target:
                continue                            # train on the RAW target
            if action == "drop_column":
                dropped.append(column)
                continue
            if _build_for_action(action, params) is None:
                continue
            steps.append(RecipeStep(column=column, action=action, params=params))
        return cls(steps=steps, dropped_columns=dropped, target=target)

    # ----------------------------------------------------------------------- #
    def build_preprocessor(self, frame: Optional[pd.DataFrame] = None) -> ColumnTransformer:
        """Compile to a fresh, unfitted ColumnTransformer that ALWAYS yields a
        numeric matrix (see the two guarantees in the module docstring)."""
        by_col: dict[str, list[RecipeStep]] = {}
        for s in self.steps:
            by_col.setdefault(s.column, []).append(s)

        cols = list(frame.columns) if frame is not None else list(by_col)
        transformers: list[tuple] = []
        for i, col in enumerate(cols):
            if col == self.target or col in self.dropped_columns:
                continue
            series = frame[col] if frame is not None else None
            steps = by_col.get(col, [])
            est = (_pipeline_from_steps(steps, series) if steps
                   else _leftover_pipeline(series))
            transformers.append((f"c{i}_{_safe(col)}", est, [col]))

        return ColumnTransformer(transformers=transformers, remainder="drop",
                                 verbose_feature_names_out=False)


# --------------------------------------------------------------------------- #
# per-column pipeline construction
# --------------------------------------------------------------------------- #
def _pipeline_from_steps(steps: list[RecipeStep], series: Optional[pd.Series]) -> Pipeline:
    actions = [s.action for s in steps]
    enc = next((s for s in steps if s.action in _ENCODE), None)
    has_scale = any(a in _SCALE for a in actions)
    has_num_impute = any(a in _NUMERIC_IMPUTE for a in actions)
    has_cap = "cap_outliers" in actions

    if enc is not None:
        # categorical: (impute mode) -> string -> encode
        chain: list[tuple] = []
        if any(a in {"impute_mode", "indicator_plus_fill"} for a in actions):
            chain.append(("impute", SimpleImputer(strategy="most_frequent")))
        chain.append(("to_str", _AsStr()))
        chain.append((enc.action, _encoder(enc.action, enc.params)))
        return Pipeline(chain)

    if has_scale or has_num_impute or has_cap:
        # numeric: coerce -> impute -> (cap) -> (scale)
        chain = [("to_num", _ToNumeric())]
        imp = next((s for s in steps if s.action in _IMPUTE), None)
        chain.append((imp.action if imp else "impute_median",
                      _numeric_imputer(imp.action, imp.params) if imp
                      else SimpleImputer(strategy="median")))
        if has_cap:
            c = next(s for s in steps if s.action == "cap_outliers")
            chain.append(("cap", _Clip(c.params.get("low"), c.params.get("high"))))
        sc = next((s for s in steps if s.action in _SCALE), None)
        if sc is not None:
            chain.append((sc.action, _scaler(sc.action)))
        return Pipeline(chain)

    # only a mode-impute (categorical) with no encoder, or anything else that
    # would leave strings -> finish it as a categorical column.
    return _leftover_pipeline(series, force_categorical=True)


def _leftover_pipeline(series: Optional[pd.Series], *, force_categorical: bool = False) -> Pipeline:
    """A column with no recipe step (or one that would stay non-numeric): route
    numeric-looking data to coerce+impute, real categoricals to an encoder."""
    if series is not None and not force_categorical:
        if pd.api.types.is_numeric_dtype(series):
            return Pipeline([("to_num", _ToNumeric()), ("impute", SimpleImputer(strategy="median"))])
        nonnull = series.dropna()
        frac = pd.to_numeric(nonnull, errors="coerce").notna().mean() if len(nonnull) else 0.0
        if frac >= 0.7:   # mostly numbers stored as strings (e.g. total_sqft "1843")
            return Pipeline([("to_num", _ToNumeric()), ("impute", SimpleImputer(strategy="median"))])

    # categorical finisher
    nun = int(series.dropna().astype(str).nunique()) if series is not None else 9999
    enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=_ONEHOT_MAX)
           if nun <= _ONEHOT_MAX else FrequencyEncoder())
    return Pipeline([("to_str", _AsStr()), ("enc", enc)])


def _get(row: Any, key: str):
    if isinstance(row, dict):
        return row.get(key)
    return getattr(row, key, None)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(name))[:40]
