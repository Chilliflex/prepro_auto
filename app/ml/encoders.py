"""Custom sklearn-compatible encoders.

These two are the encoders PrePro Auto's profiler routes high-cardinality
columns to, and they are exactly the ones that leak if fit on the whole
dataset before a train/test split. Because they implement the sklearn
fit/transform contract, putting them inside a Pipeline means cross-validation
re-fits them on each training fold automatically — which is the entire point.

`MEstimateTargetEncoder` mirrors the smoothing described in the user guide:
rare-category means are shrunk toward the global mean, curbing overfitting and
target leakage. It learns category->mean on the FIT data only and falls back to
the global mean for categories it never saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class NumericStringEncoder(BaseEstimator, TransformerMixin):
    """Parse numeric text; unparseable values remain missing for fold-fit imputation."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.feature_names_in_)
        return frame.apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def finisher_layout(frame: pd.DataFrame, high_card: int = 20) -> dict:
    """Target-free routing from TRAIN only, with a bounded dense OHE budget.

    Repeated categories retain identity; near-unique text uses frequency encoding.
    Numeric-looking strings with leading zeros remain categorical (often codes).
    """
    out = {k: [] for k in ("num", "parsed_num", "cat", "bounded_cat", "freq")}
    cells = 0
    for c in frame:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s):
            out["num"].append(c)
            continue
        values = s.dropna().astype(str).str.strip()
        numeric = pd.to_numeric(values, errors="coerce")
        if (len(values) and np.isfinite(numeric).mean() >= .95
                and not values.str.match(r"^[+-]?0\d").any()):
            out["parsed_num"].append(c)
            continue
        distinct = s.nunique(dropna=True)
        width = max(1, min(distinct, 256))
        if distinct <= high_card:
            out["cat"].append(c)
            cells += len(frame) * width
        elif (distinct / max(len(values), 1) < .9
              and cells + len(frame) * width <= 10_000_000):
            out["bounded_cat"].append(c)
            cells += len(frame) * width
        else:
            out["freq"].append(c)
    return out


class MEstimateTargetEncoder(BaseEstimator, TransformerMixin):
    """Target (mean) encoding with M-estimate smoothing.

    encoded(category) = (sum_y_in_cat + m * global_mean) / (n_in_cat + m)

    Parameters
    ----------
    m : float
        Smoothing strength. Larger m pulls small categories harder toward the
        global mean. m=0 reproduces raw mean encoding (overfit-prone).
    """

    def __init__(self, m: float = 20.0):
        self.m = m

    def fit(self, X, y):
        if y is None:
            raise ValueError("MEstimateTargetEncoder requires y at fit time.")
        X = self._frame(X)
        y = np.asarray(y, dtype=float)
        self.feature_names_in_ = list(X.columns)
        self.global_mean_ = float(np.mean(y)) if len(y) else 0.0
        self.maps_: dict[str, dict] = {}
        for col in X.columns:
            s = X[col].astype("object")
            df = pd.DataFrame({"c": s, "y": y})
            grp = df.groupby("c")["y"].agg(["sum", "count"])
            enc = (grp["sum"] + self.m * self.global_mean_) / (grp["count"] + self.m)
            self.maps_[col] = enc.to_dict()
        return self

    def transform(self, X):
        X = self._frame(X)
        out = pd.DataFrame(index=X.index)
        for col in self.feature_names_in_:
            mapping = self.maps_[col]
            out[col] = X[col].astype("object").map(mapping).astype(float)
            out[col] = out[col].fillna(self.global_mean_)  # unseen category
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(np.asarray(X))


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its relative frequency in the FIT data.

    Unseen categories map to 0.0 (they had zero frequency in training).
    """

    def __init__(self, normalize: bool = True):
        self.normalize = normalize

    def fit(self, X, y=None):
        X = MEstimateTargetEncoder._frame(X)
        self.feature_names_in_ = list(X.columns)
        self.freqs_: dict[str, dict] = {}
        for col in X.columns:
            vc = X[col].astype("object").value_counts(normalize=self.normalize)
            self.freqs_[col] = vc.to_dict()
        return self

    def transform(self, X):
        X = MEstimateTargetEncoder._frame(X)
        out = pd.DataFrame(index=X.index)
        for col in self.feature_names_in_:
            out[col] = X[col].astype("object").map(self.freqs_[col]).astype(float).fillna(0.0)
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)
