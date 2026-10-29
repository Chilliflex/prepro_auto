"""
Outlier detection engine.

Two complementary views, exactly as the blueprint prescribes:

  UNIVARIATE (one column at a time):
    - IQR fence: values below Q1 - k*IQR or above Q3 + k*IQR.
    - Modified Z-score (Hampel): robust to skew, uses median + MAD.
    Used together; a value is a univariate outlier if either flags it.

  MULTIVARIATE (whole row across numeric columns):
    - Isolation Forest: finds rows that are unusual in COMBINATION even when
      each individual value looks normal (e.g. age 25 with 40 years experience).

CLASSIFICATION of each flagged finding:
    - "data_error"  : extreme + isolated -> likely a typo / bad value -> suggest cap or drop
    - "rare_event"  : extreme but plausible -> suggest keep (maybe flag)
    This is a heuristic in the generalized model; the finance plugin and the LLM
    refine it later.

This stage produces FINDINGS (per column + per row), not yet DecisionCards —
the service layer turns them into cards.

Reference: Architect Blueprint, Stage 4 (Outlier Detection).
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

# Tunable thresholds (documented inline).
_IQR_K = 1.5                 # standard Tukey fence multiplier
_IQR_K_EXTREME = 3.0         # "far out" fence -> stronger data-error signal
_MODIFIED_Z_THRESHOLD = 3.5  # Hampel identifier cutoff
_ISO_CONTAMINATION = "auto"  # let IsolationForest estimate
_MAX_FLAGGED_ROWS_REPORTED = 25  # cap the rows we surface per column for review


def _numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def iqr_bounds(series: pd.Series, k: float = _IQR_K) -> tuple[float, float]:
    s = _numeric_series(series)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def modified_zscore(series: pd.Series) -> pd.Series:
    """
    Hampel modified Z-score: 0.6745 * (x - median) / MAD.
    Robust to skew and existing outliers (unlike the plain Z-score).
    Returns a Series aligned to the numeric (non-null) values.
    """
    s = _numeric_series(series)
    median = s.median()
    mad = (s - median).abs().median()
    if mad == 0:
        # Degenerate (e.g. constant or near-constant) -> no outliers.
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (s - median) / mad


def detect_univariate(series: pd.Series, column_name: str) -> dict | None:
    """
    Detect univariate outliers in one numeric column.

    Returns a finding dict, or None if there are no outliers / not numeric.
    """
    s = _numeric_series(series)
    if len(s) < 10:
        return None  # too few values to judge

    low, high = iqr_bounds(s, _IQR_K)
    low_x, high_x = iqr_bounds(s, _IQR_K_EXTREME)
    mz = modified_zscore(s)

    iqr_mask = (s < low) | (s > high)
    extreme_mask = (s < low_x) | (s > high_x)
    mz_mask = mz.abs() > _MODIFIED_Z_THRESHOLD

    flagged = s[iqr_mask | mz_mask]
    if len(flagged) == 0:
        return None

    n_flagged = int(len(flagged))
    n_extreme = int(extreme_mask.sum())
    flag_rate = n_flagged / len(s)

    # Classification heuristic: a high share of EXTREME (far-out) outliers,
    # or any value many MADs away, leans "data_error"; otherwise "rare_event".
    max_mz = float(mz.abs().max())
    if n_extreme > 0 and (max_mz > 10 or flag_rate < 0.01):
        classification = "data_error"
    else:
        classification = "rare_event"

    # Sample the most extreme flagged values for the human to inspect.
    sample = (
        flagged.reindex(flagged.abs().sort_values(ascending=False).index)
        .head(_MAX_FLAGGED_ROWS_REPORTED)
        .round(4)
        .tolist()
    )

    return {
        "method": "univariate",
        "column_name": column_name,
        "n_flagged": n_flagged,
        "flag_rate": round(flag_rate, 4),
        "iqr_low": round(low, 4),
        "iqr_high": round(high, 4),
        "max_modified_z": round(max_mz, 2),
        "classification": classification,
        "sample_values": sample,
    }


def detect_multivariate(df: pd.DataFrame) -> dict | None:
    """
    Detect multivariate outlier ROWS using Isolation Forest over all numeric
    columns. Returns a finding dict, or None if too few numeric columns/rows.
    """
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        return None

    sub = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    # Fill NaNs with column medians just for the detector (does not change data).
    sub = sub.fillna(sub.median(numeric_only=True))
    if len(sub) < 20:
        return None
    # float32 downcast halves the matrix memory; negligible effect on the
    # tree-based anomaly scores.
    sub = sub.astype("float32")

    iso = IsolationForest(
        n_estimators=200,
        contamination=_ISO_CONTAMINATION,
        random_state=42,
    )
    preds = iso.fit_predict(sub)          # -1 = outlier, 1 = inlier
    scores = iso.score_samples(sub)       # lower = more anomalous

    outlier_idx = np.where(preds == -1)[0]
    if len(outlier_idx) == 0:
        return None

    # Report the most anomalous rows (lowest scores) for review.
    order = np.argsort(scores)            # ascending: most anomalous first
    top = [i for i in order if preds[i] == -1][:_MAX_FLAGGED_ROWS_REPORTED]

    sample_rows = []
    for i in top:
        row = {c: (None if pd.isna(df.iloc[i][c]) else _py(df.iloc[i][c]))
               for c in numeric_cols}
        row["__row_index"] = int(i)
        row["__anomaly_score"] = round(float(scores[i]), 4)
        sample_rows.append(row)

    result = {
        "method": "multivariate",
        "column_name": None,
        "n_flagged": int(len(outlier_idx)),
        "flag_rate": round(len(outlier_idx) / len(sub), 4),
        "columns_used": numeric_cols,
        "classification": "rare_event",  # multivariate combos are usually rare, not typos
        "sample_rows": sample_rows,
    }
    # Release the heavy model + matrix so RAM is freed for the next operation.
    del sub, iso, preds, scores
    gc.collect()
    return result


def _py(v):
    """Convert numpy scalar to native python for JSON safety."""
    if hasattr(v, "item"):
        return v.item()
    return v


def detect_outliers(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]:
    """
    Run univariate detection on every numeric column + one multivariate pass.

    Returns a list of finding dicts. Columns that are identifiers are skipped
    (an ID being "unusual" is meaningless).
    """
    findings: list[dict] = []

    skip_types = {"identifier"}
    for col in profile_columns:
        refined = col.get("refined_type") or col.get("semantic_type", "")
        if refined in skip_types:
            continue
        if refined not in ("numeric_continuous", "numeric_discrete", "currency", "percentage"):
            continue
        name = col["name"]
        if name not in df.columns:
            continue
        finding = detect_univariate(df[name], name)
        if finding:
            findings.append(finding)

    multi = detect_multivariate(df)
    if multi:
        findings.append(multi)

    return findings
