"""
Imputation executor.

Applies a single missing-value action to a DataFrame column and returns the
modified DataFrame plus a small before/after stats summary for the audit log.

Supported actions (matching the recommendation keys from missing_values.py):
  - "impute_median"       : fill numeric column with its median
  - "impute_mode"         : fill with most frequent value
  - "impute_knn"          : KNN imputation (numeric columns, uses all numerics)
  - "impute_mice"         : iterative regression imputation (numeric columns)
  - "indicator_plus_fill" : add "<col>__was_missing" flag, then fill
  - "drop_column"         : remove the column
  - "none"                : leave as-is

These are the classical ML / statistical methods the blueprint prescribes for
this stage (no deep learning).
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

# scikit-learn imports kept at module level; sklearn is in requirements.
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (enables import below)
from sklearn.impute import IterativeImputer


def _free_memory() -> None:
    """Release freed objects between heavy ops so peak RAM = one model at a time."""
    gc.collect()


def _col_stats(series: pd.Series) -> dict:
    """Small stats summary used for the audit before/after record."""
    s = series
    out: dict = {
        "missing_count": int(s.isna().sum()),
        "count": int(s.notna().sum()),
    }
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().sum() > 0:
        out["mean"] = (
            None if np.isnan(numeric.mean()) else round(float(numeric.mean()), 4)
        )
        out["median"] = (
            None if np.isnan(numeric.median()) else round(float(numeric.median()), 4)
        )
    return out


def apply_action(
    df: pd.DataFrame,
    column: str,
    action: str,
    params: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    Apply one action to `column` of `df`.

    Returns (new_df, before_stats, after_stats).
    Operates on a copy so the caller's frame is never mutated in place.
    """
    params = params or {}
    df = df.copy()

    # ── time-series repairs (ts_*) delegate to their own modules, keeping
    #    this the single executor every stage runs through ────────────────────
    if action.startswith("ts_"):
        from app.preprocessing.ts_cleaning import TS_CLEAN_ACTIONS, apply_ts_clean_action
        if action in TS_CLEAN_ACTIONS:
            return apply_ts_clean_action(df, column, action, params)
        from app.preprocessing.ts_features import TS_FEATURE_ACTIONS, apply_ts_feature_action
        if action in TS_FEATURE_ACTIONS:
            return apply_ts_feature_action(df, column, action, params)
        from app.preprocessing.ts_physics import TS_PHYSICS_ACTIONS, apply_ts_physics_action
        if action in TS_PHYSICS_ACTIONS:
            return apply_ts_physics_action(df, column, action, params)
        from app.preprocessing.time_index import apply_ts_action
        return apply_ts_action(df, column, action, params)

    # Column may already be gone (e.g. dropped by an earlier decision).
    if column not in df.columns and action != "none":
        return df, {}, {"note": f"column '{column}' not present; skipped"}

    before = _col_stats(df[column]) if column in df.columns else {}

    # ── drop ───────────────────────────────────────────────
    if action == "drop_column":
        df = df.drop(columns=[column])
        return df, before, {"dropped": True}

    # ── none ───────────────────────────────────────────────
    if action == "none":
        return df, before, before

    # ── indicator + fill ───────────────────────────────────
    if action == "indicator_plus_fill":
        flag_col = f"{column}__was_missing"
        df[flag_col] = df[column].isna().astype(int)
        fill = params.get("fill", "median")
        if fill == "mode":
            modes = df[column].mode(dropna=True)
            fill_value = modes.iloc[0] if len(modes) else 0
            df[column] = df[column].fillna(fill_value)
            try:
                stored = fill_value.item()
            except AttributeError:
                stored = fill_value
        else:
            numeric = pd.to_numeric(df[column], errors="coerce")
            fill_value = numeric.median()
            df[column] = numeric.fillna(fill_value)
            stored = None if pd.isna(fill_value) else float(fill_value)
        after = _col_stats(df[column])
        after["indicator_added"] = flag_col
        after["__fitted__"] = {"fill": fill, "fill_value": stored}
        return df, before, after

    # ── simple fills ───────────────────────────────────────
    if action == "impute_median":
        numeric = pd.to_numeric(df[column], errors="coerce")
        fill_value = numeric.median()
        df[column] = numeric.fillna(fill_value)
        after = _col_stats(df[column])
        # Persist the fitted fill value so the exported pipeline can REUSE it
        # (transform-only) instead of recomputing the median on new data.
        after["__fitted__"] = {
            "fill_value": None if pd.isna(fill_value) else float(fill_value),
        }
        return df, before, after

    if action == "impute_mode":
        modes = df[column].mode(dropna=True)
        fill_value = modes.iloc[0] if len(modes) else 0
        df[column] = df[column].fillna(fill_value)
        after = _col_stats(df[column])
        # Mode may be non-numeric; store as-is for exact reuse downstream.
        try:
            stored = fill_value.item()  # numpy scalar -> python scalar
        except AttributeError:
            stored = fill_value
        after["__fitted__"] = {"fill_value": stored}
        return df, before, after

    # ── KNN ────────────────────────────────────────────────
    if action == "impute_knn":
        df, fitted = _knn_impute(df, column, k=int(params.get("k", 5)))
        after = _col_stats(df[column])
        after["__fitted__"] = fitted
        return df, before, after

    # ── MICE (iterative) ───────────────────────────────────
    if action == "impute_mice":
        df, fitted = _mice_impute(df, column)
        after = _col_stats(df[column])
        after["__fitted__"] = fitted
        return df, before, after

    # ── cap outliers (winsorize to provided bounds) ────────
    if action == "cap_outliers":
        low = params.get("low")
        high = params.get("high")
        numeric = pd.to_numeric(df[column], errors="coerce")
        if low is not None:
            numeric = numeric.clip(lower=float(low))
        if high is not None:
            numeric = numeric.clip(upper=float(high))
        df[column] = numeric
        after = _col_stats(df[column])
        after["capped_to"] = {"low": low, "high": high}
        return df, before, after

    # ── drop flagged outlier rows ──────────────────────────
    if action == "drop_outlier_rows":
        # params["row_indices"] = list of integer row positions to remove.
        idx = params.get("row_indices") or []
        if idx:
            keep = [i for i in range(len(df)) if i not in set(idx)]
            df = df.iloc[keep].reset_index(drop=True)
        after = {"rows_dropped": len(idx), "row_count": int(len(df))}
        return df, before, after

    # ── scaling / normalization ────────────────────────────
    if action.startswith("scale_"):
        df, after = _apply_scaling(df, column, action)
        return df, before, after

    # ── encoding ───────────────────────────────────────────
    if action.startswith("encode_"):
        df, after = _apply_encoding(df, column, action, params)
        return df, before, after

    # Unknown action -> no-op (defensive).
    return df, before, {"note": f"unknown action '{action}'; no change"}


def _simple_fill(df: pd.DataFrame, column: str, how: str) -> pd.DataFrame:
    s = df[column]
    if how == "median":
        numeric = pd.to_numeric(s, errors="coerce")
        fill_value = numeric.median()
        df[column] = numeric.fillna(fill_value)
    elif how == "mode":
        modes = s.mode(dropna=True)
        fill_value = modes.iloc[0] if len(modes) else 0
        df[column] = s.fillna(fill_value)
    return df


def _numeric_matrix(df: pd.DataFrame, target: str) -> list[str]:
    """Numeric columns used as predictors for KNN/MICE (always includes target)."""
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
    ]
    if target not in numeric_cols:
        numeric_cols = [target] + numeric_cols
    return numeric_cols


def _knn_impute(df: pd.DataFrame, column: str, k: int = 5) -> tuple[pd.DataFrame, dict]:
    # Coerce target to numeric (it may be object with numeric content).
    df[column] = pd.to_numeric(df[column], errors="coerce")
    # Median learned on the TRAINING data, used by the exported pipeline as the
    # reproducible fallback (KNN/MICE cannot be re-fit deterministically on a
    # single new row without train/serve skew). See export_service for rationale.
    learned_median = float(df[column].median()) if df[column].notna().any() else 0.0
    cols = [c for c in _numeric_matrix(df, column) if df[c].notna().any()]
    if column not in cols:
        df[column] = df[column].fillna(learned_median)
        return df, {"method": "knn", "fill_value": learned_median}
    # Numeric-only extraction + float32 downcast halves the working-memory
    # footprint with negligible accuracy impact for distance-based imputation.
    sub = df[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    imputer = KNNImputer(n_neighbors=min(k, max(1, len(sub) - 1)))
    imputed = imputer.fit_transform(sub)
    # Other columns are predictors, not approved edit targets. Preserve their
    # values (including missing labels), and avoid rounding observed values
    # through the float32 working matrix.
    missing = df[column].isna()
    if missing.any() and pd.api.types.is_integer_dtype(df[column]):
        df[column] = df[column].astype("float64")
    df.loc[missing, column] = imputed[missing.to_numpy(), cols.index(column)]
    # Free the heavy intermediates immediately so RAM is available for the next
    # operation (sequential execution: peak cost is one model at a time).
    del sub, imputed, imputer
    _free_memory()
    return df, {"method": "knn", "k": int(k), "fill_value": learned_median}


def _mice_impute(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, dict]:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    learned_median = float(df[column].median()) if df[column].notna().any() else 0.0
    cols = [c for c in _numeric_matrix(df, column) if df[c].notna().any()]
    if column not in cols:
        df[column] = df[column].fillna(learned_median)
        return df, {"method": "mice", "fill_value": learned_median}
    # Numeric-only + float32 downcast to reduce peak memory for the iterative
    # regression (MICE), which is the heaviest of the three.
    sub = df[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    imputer = IterativeImputer(max_iter=10, random_state=42)
    imputed = imputer.fit_transform(sub)
    missing = df[column].isna()
    if missing.any() and pd.api.types.is_integer_dtype(df[column]):
        df[column] = df[column].astype("float64")
    df.loc[missing, column] = imputed[missing.to_numpy(), cols.index(column)]
    del sub, imputed, imputer
    _free_memory()
    return df, {"method": "mice", "fill_value": learned_median}


# ── Scaling helpers (Week 8) ───────────────────────────────
def _apply_scaling(df: pd.DataFrame, column: str, action: str) -> tuple[pd.DataFrame, dict]:
    """Apply a scaler/transform to one numeric column in place (on the copy).

    Captures the FITTED parameters of the scaler into the returned stats under
    ``__fitted__`` so the exported pipeline can apply the identical transform to
    new data WITHOUT re-fitting (which would otherwise cause train/serve skew and
    leak test-set statistics).
    """
    from sklearn.preprocessing import (
        StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer,
    )

    s = pd.to_numeric(df[column], errors="coerce")
    # Fill NaN with median just for fitting; keep original NaN positions out.
    mask = s.notna()
    if mask.sum() == 0:
        return df, {"note": "no numeric values to scale"}

    values = s[mask].to_numpy().reshape(-1, 1)
    fitted: dict = {}

    if action == "scale_none":
        return df, {"scaled": False, "method": "none"}

    if action == "scale_standard":
        scaler = StandardScaler()
        out = scaler.fit_transform(values)
        method = "standard"
        fitted = {
            "mean": float(scaler.mean_[0]),
            "scale": float(scaler.scale_[0]),
        }
    elif action == "scale_minmax":
        scaler = MinMaxScaler()
        out = scaler.fit_transform(values)
        method = "minmax"
        fitted = {
            "data_min": float(scaler.data_min_[0]),
            "data_max": float(scaler.data_max_[0]),
        }
    elif action == "scale_robust":
        scaler = RobustScaler()
        out = scaler.fit_transform(values)
        method = "robust"
        fitted = {
            "center": float(scaler.center_[0]),
            "scale": float(scaler.scale_[0]),
        }
    elif action == "scale_boxcox":
        scaler = PowerTransformer(method="box-cox")
        out = scaler.fit_transform(values)
        method = "box-cox"
        fitted = {
            "lambda": float(scaler.lambdas_[0]),
            # box-cox standardises by default; keep the post-transform stats.
            "post_mean": float(scaler._scaler.mean_[0]) if getattr(scaler, "_scaler", None) is not None else 0.0,
            "post_scale": float(scaler._scaler.scale_[0]) if getattr(scaler, "_scaler", None) is not None else 1.0,
        }
    elif action == "scale_yeojohnson":
        scaler = PowerTransformer(method="yeo-johnson")
        out = scaler.fit_transform(values)
        method = "yeo-johnson"
        fitted = {
            "lambda": float(scaler.lambdas_[0]),
            "post_mean": float(scaler._scaler.mean_[0]) if getattr(scaler, "_scaler", None) is not None else 0.0,
            "post_scale": float(scaler._scaler.scale_[0]) if getattr(scaler, "_scaler", None) is not None else 1.0,
        }
    elif action == "scale_log1p":
        out = np.log1p(values)
        method = "log1p"
        fitted = {}  # parameter-free, already reproducible
    else:
        return df, {"note": f"unknown scaling action '{action}'"}

    scaled = s.copy()
    scaled[mask] = out.flatten()
    df[column] = scaled
    return df, {
        "scaled": True, "method": method,
        "new_mean": round(float(np.nanmean(scaled)), 4),
        "new_std": round(float(np.nanstd(scaled)), 4),
        "__fitted__": fitted,
    }


# ── Encoding helpers (Week 9) ──────────────────────────────
def _apply_encoding(df: pd.DataFrame, column: str, action: str, params: dict):
    """Apply a categorical encoding to one column (operating on the copy).

    Captures the FITTED encoding (category set, value->code maps, frequency maps,
    target means) into ``__fitted__`` so the exported pipeline reproduces the
    EXACT same columns/values on new data. This is what makes one-hot output a
    fixed, deterministic column set and prevents target-encoding leakage.
    """
    if column not in df.columns:
        return df, {"note": f"column '{column}' not found"}

    s = df[column]
    params = params or {}

    # ── binary / label encode ──────────────────────────────
    if action == "encode_label":
        uniques = [v for v in s.dropna().unique()]
        mapping = {val: i for i, val in enumerate(sorted(uniques, key=str))}
        df[column] = s.map(mapping)
        str_mapping = {str(k): int(v) for k, v in mapping.items()}
        return df, {
            "encoded": True, "method": "label",
            "mapping": str_mapping,
            "__fitted__": {"mapping": str_mapping},
        }

    # ── ordinal encode using detected order ────────────────
    if action == "encode_ordinal":
        order = params.get("order") or []
        mapping = {val: i for i, val in enumerate(order)}
        df[column] = s.map(mapping)
        unmapped = int(s.notna().sum() - df[column].notna().sum())
        return df, {
            "encoded": True, "method": "ordinal",
            "levels": len(order), "unmapped_values": unmapped,
            "__fitted__": {"order": list(order)},
        }

    # ── one-hot encode ─────────────────────────────────────
    if action == "encode_onehot":
        max_cat = params.get("max_categories", 10)
        top = s.value_counts().head(max_cat).index.tolist()
        # The categories are FROZEN here. Export reuses this exact list, so new
        # data always produces the identical set of one-hot columns.
        dummies = pd.get_dummies(
            s.where(s.isin(top), other="__other__"),
            prefix=column, dtype=int,
        )
        df = df.drop(columns=[column])
        df = pd.concat([df, dummies], axis=1)
        return df, {
            "encoded": True, "method": "one_hot",
            "new_columns": list(dummies.columns),
            "__fitted__": {
                "categories": [str(c) for c in top],
                "output_columns": list(dummies.columns),
            },
        }

    # ── frequency encode ───────────────────────────────────
    if action == "encode_frequency":
        freq = s.value_counts(normalize=True)
        df[column] = s.map(freq)
        freq_map = {str(k): float(v) for k, v in freq.items()}
        return df, {
            "encoded": True, "method": "frequency", "distinct": int(s.nunique()),
            "__fitted__": {"freq_map": freq_map},
        }

    # ── target (mean) encode ───────────────────────────────
    if action == "encode_target":
        target = params.get("target")
        if not target or target not in df.columns:
            freq = s.value_counts(normalize=True)
            df[column] = s.map(freq)
            freq_map = {str(k): float(v) for k, v in freq.items()}
            return df, {
                "encoded": True, "method": "frequency_fallback",
                "note": "no usable target column; used frequency",
                "__fitted__": {"freq_map": freq_map},
            }
        tgt = pd.to_numeric(df[target], errors="coerce")
        valid = tgt.notna()
        global_mean = float(tgt[valid].mean()) if bool(valid.any()) else 0.0
        # Additive (M-estimate) SMOOTHING, not plain per-category means. Each
        # category mean is shrunk toward the global mean in proportion to how few
        # samples it has:  (n*mean + m*global) / (n + m).  This is the
        # category_encoders default. It curbs overfitting on rare categories and
        # reduces target leakage versus raw means, while staying ONE deterministic
        # map computed ONCE here — so the exported pipeline reproduces it exactly
        # on new data (no recompute). `smoothing` is the strength m (higher = more
        # shrinkage toward the global mean).
        m = float(params.get("smoothing", 10.0))
        cats = s[valid]
        means = tgt[valid].groupby(cats).mean()
        counts = cats.value_counts()
        smoothed = (counts * means + m * global_mean) / (counts + m)
        df[column] = s.map(smoothed).fillna(global_mean)
        target_map = {str(k): float(v) for k, v in smoothed.items()}
        return df, {
            "encoded": True, "method": "target_mean_smoothed", "target": target,
            "smoothing": m,
            "__fitted__": {"target_map": target_map, "global_mean": global_mean},
        }

    return df, {"note": f"unknown encoding action '{action}'"}
