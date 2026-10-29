"""
Scaling / normalization selection engine.

For each numeric column, pick the RIGHT scaler using statistical tests — not a
model. This is the clearest example of "stats beats ML/DL" from the blueprint:
the correct choice is mathematically derivable from the column's distribution.

Decision logic (in order):
  1. Binary / near-constant       -> no scaling needed
  2. Bounded [0,1] or [0,100]     -> MinMaxScaler
  3. Gaussian (normality test)    -> StandardScaler
  4. Skewed, strictly positive    -> PowerTransformer (Box-Cox)
  5. Skewed, has<=0 values        -> PowerTransformer (Yeo-Johnson)
  6. Heavy outliers (>5% flagged) -> RobustScaler
  7. Count-like with many zeros   -> log1p transform
  8. Fallback                     -> StandardScaler

Normality test: Shapiro-Wilk for n<5000 (more powerful on small samples),
Kolmogorov-Smirnov against a fitted normal for n>=5000 (Shapiro is unreliable
/ capped at large n).

Reference: Architect Blueprint, Stage 6 (Scaling / Normalization).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_NORMALITY_ALPHA = 0.001  # practical cutoff: only reject clearly non-normal data
_SHAPIRO_MAX_N = 5000
_SKEW_THRESHOLD = 0.5
_OUTLIER_RATE_THRESHOLD = 0.05
_ZERO_RATE_THRESHOLD = 0.30


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def is_gaussian(s: pd.Series) -> tuple[bool, float, str]:
    """
    Test normality. Returns (is_gaussian, p_value, test_name).
    """
    n = len(s)
    if n < 8:
        return False, 0.0, "too_few"
    # Sample for very large columns to keep tests fast & meaningful.
    sample = s.sample(min(n, 5000), random_state=42) if n > 5000 else s
    try:
        if n < _SHAPIRO_MAX_N:
            stat, p = stats.shapiro(sample)
            return bool(p > _NORMALITY_ALPHA), float(p), "shapiro_wilk"
        else:
            # Standardise then KS-test against standard normal.
            z = (sample - sample.mean()) / (sample.std(ddof=0) or 1.0)
            stat, p = stats.kstest(z, "norm")
            return bool(p > _NORMALITY_ALPHA), float(p), "kolmogorov_smirnov"
    except Exception:  # noqa: BLE001
        return False, 0.0, "test_failed"


def _outlier_rate(s: pd.Series) -> float:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(((s < low) | (s > high)).mean())


def select_scaler(series: pd.Series, column_name: str) -> dict | None:
    """
    Choose a scaler for one numeric column.

    Returns a recommendation dict, or None if the column isn't scalable
    (e.g. too few values).
    """
    s = _numeric(series)
    n = len(s)
    if n < 8:
        return None

    n_unique = int(s.nunique())
    skew = float(s.skew())
    mn, mx = float(s.min()), float(s.max())
    zero_rate = float((s == 0).mean())
    out_rate = _outlier_rate(s)

    # 1. Binary / near-constant -> no scaling.
    if n_unique <= 2:
        return {
            "column_name": column_name,
            "recommendation": "scale_none",
            "recommendation_label": "No scaling (binary / constant)",
            "confidence": 0.95,
            "reason": f"Only {n_unique} distinct value(s); scaling is meaningless.",
            "stats": {"skew": round(skew, 3), "n_unique": n_unique},
            "params": {},
        }

    # 2. Bounded [0,1] or [0,100] -> MinMax.
    if (0.0 <= mn and mx <= 1.0) or (0.0 <= mn and mx <= 100.0 and n_unique > 10):
        if mx <= 1.0 or (90 <= mx <= 100):
            return _rec(column_name, "scale_minmax", "MinMax scaling (bounded range)",
                        0.88, f"Values lie in a bounded range [{mn:.2f}, {mx:.2f}].",
                        skew, out_rate)

    # 3. Gaussian -> Standard.
    gaussian, p, test = is_gaussian(s)
    if gaussian:
        # The stronger the normality evidence (higher p), the surer the call.
        conf = round(min(0.92, 0.84 + 0.2 * min(p, 0.5)), 2)
        return _rec(column_name, "scale_standard", "Standard scaling (z-score)",
                    conf, f"Passes {test} normality test (p={p:.3f}).",
                    skew, out_rate)

    # 6. Heavy outliers -> Robust (checked before transforms so extreme tails
    #    don't break Box-Cox).
    if out_rate > _OUTLIER_RATE_THRESHOLD:
        # More outliers -> robust scaling matters more.
        conf = round(min(0.89, 0.78 + 0.5 * min(out_rate, 0.25)), 2)
        return _rec(column_name, "scale_robust", "Robust scaling (median / IQR)",
                    conf, f"{out_rate:.0%} of values are IQR outliers; robust scaling "
                          "resists their influence.", skew, out_rate)

    # 7. Count-like with many zeros -> log1p.
    if zero_rate > _ZERO_RATE_THRESHOLD and mn >= 0:
        conf = round(min(0.88, 0.74 + 0.3 * min(zero_rate, 0.6)), 2)
        return _rec(column_name, "scale_log1p", "Log(1+x) transform (zero-inflated counts)",
                    conf, f"{zero_rate:.0%} zeros with non-negative values; log1p "
                          "compresses the long tail.", skew, out_rate)

    # 4/5. Skewed -> PowerTransformer.
    if abs(skew) > _SKEW_THRESHOLD:
        # The heavier the skew, the clearer the case for a power transform.
        conf = round(min(0.89, 0.76 + 0.05 * min(abs(skew), 3.0)), 2)
        if mn > 0:
            return _rec(column_name, "scale_boxcox", "Power transform (Box-Cox)",
                        conf, f"Skewed (skew={skew:.2f}) and strictly positive; "
                              "Box-Cox normalises it.", skew, out_rate)
        return _rec(column_name, "scale_yeojohnson", "Power transform (Yeo-Johnson)",
                    conf, f"Skewed (skew={skew:.2f}) with non-positive values; "
                          "Yeo-Johnson normalises it.", skew, out_rate)

    # 8. Fallback -> Standard.
    return _rec(column_name, "scale_standard", "Standard scaling (z-score)",
                0.75, "No strong distributional signal; standard scaling is a safe default.",
                skew, out_rate)


def _rec(col, action, label, conf, reason, skew, out_rate) -> dict:
    return {
        "column_name": col,
        "recommendation": action,
        "recommendation_label": label,
        "confidence": conf,
        "reason": reason,
        "stats": {"skew": round(skew, 3), "outlier_rate": round(out_rate, 3)},
        "params": {},
    }


def select_scalers(df: pd.DataFrame, profile_columns: list[dict]) -> list[dict]:
    """
    Run scaler selection on every continuous/discrete numeric column.
    Skips identifiers (scaling an ID is meaningless).
    """
    results = []
    scalable = {"numeric_continuous", "numeric_discrete", "currency", "percentage"}
    for col in profile_columns:
        refined = col.get("refined_type") or col.get("semantic_type", "")
        if refined not in scalable:
            continue
        name = col["name"]
        if name not in df.columns:
            continue
        rec = select_scaler(df[name], name)
        if rec:
            results.append(rec)
    return results
