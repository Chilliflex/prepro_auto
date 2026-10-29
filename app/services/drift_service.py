"""
Data drift detection.

Given a REFERENCE dataset (e.g. training data) and a NEW dataset (e.g. recent
production data), detect which columns' distributions have shifted. This is the
standard production-monitoring problem: a model trained on yesterday's data
quietly stops working when today's data looks different.

Methods used per column (industry-standard, no model required):
  - NUMERIC columns: Kolmogorov-Smirnov (KS) test for distribution change,
    plus PSI (Population Stability Index) — the bank-industry standard.
  - CATEGORICAL columns: PSI on value frequencies (most stable for categories),
    plus the share of new categories that did not exist in reference.

Severity bands (PSI convention used widely in credit-risk modelling):
  PSI < 0.10  : no significant shift
  0.10..0.25  : moderate shift  (investigate)
  >= 0.25     : significant shift (retrain / re-validate)

Returns a per-column verdict plus an overall summary. No external services,
no extra dependencies — pure pandas + numpy + scipy (already in the engine).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scistats


_PSI_MODERATE = 0.10
_PSI_SIGNIFICANT = 0.25
_KS_PVALUE_SIG = 0.05


def _severity(psi: float) -> str:
    if psi >= _PSI_SIGNIFICANT:
        return "significant"
    if psi >= _PSI_MODERATE:
        return "moderate"
    return "stable"


def _safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _psi_numeric(ref: pd.Series, new: pd.Series, n_bins: int = 10) -> float:
    """
    Population Stability Index over equal-width bins of the reference range.
    Both series are cleaned of NaN first. Returns 0 if either side is empty.
    """
    r = ref.dropna().astype(float)
    n = new.dropna().astype(float)
    if r.empty or n.empty:
        return 0.0
    lo, hi = float(r.min()), float(r.max())
    if lo == hi:
        # constant reference — fall back to "no shift if new is also constant
        # at the same value, otherwise 1.0 (large shift)".
        return 0.0 if (n.min() == lo and n.max() == lo) else 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_counts, _ = np.histogram(r, bins=edges)
    n_counts, _ = np.histogram(n, bins=edges)
    # Smooth zero buckets to avoid division-by-zero in the log term.
    r_pct = (r_counts + 1e-6) / (r_counts.sum() + n_bins * 1e-6)
    n_pct = (n_counts + 1e-6) / (n_counts.sum() + n_bins * 1e-6)
    psi = float(np.sum((n_pct - r_pct) * np.log(n_pct / r_pct)))
    return max(0.0, psi)


def _psi_categorical(ref: pd.Series, new: pd.Series) -> dict:
    """PSI on value frequencies, plus the new-category share."""
    r_counts = ref.dropna().astype(str).value_counts()
    n_counts = new.dropna().astype(str).value_counts()
    cats = sorted(set(r_counts.index) | set(n_counts.index))
    if not cats:
        return {"psi": 0.0, "new_categories": [], "new_category_share": 0.0}
    r_total = max(int(r_counts.sum()), 1)
    n_total = max(int(n_counts.sum()), 1)
    psi = 0.0
    for c in cats:
        r_p = (r_counts.get(c, 0) + 1e-6) / (r_total + len(cats) * 1e-6)
        n_p = (n_counts.get(c, 0) + 1e-6) / (n_total + len(cats) * 1e-6)
        psi += (n_p - r_p) * float(np.log(n_p / r_p))
    new_cats = [c for c in n_counts.index if c not in r_counts.index]
    new_share = float(sum(n_counts[c] for c in new_cats)) / n_total
    return {
        "psi": max(0.0, float(psi)),
        "new_categories": new_cats[:20],     # cap so the JSON stays reasonable
        "new_category_share": round(new_share, 4),
    }


def _column_drift(ref: pd.Series, new: pd.Series) -> dict:
    """Drift result for one column. Picks the right test by dtype."""
    is_numeric = pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(new)
    out: dict = {
        "type": "numeric" if is_numeric else "categorical",
        "ref_missing_pct": round(float(ref.isna().mean()) * 100, 2),
        "new_missing_pct": round(float(new.isna().mean()) * 100, 2),
    }
    if is_numeric:
        psi = _psi_numeric(ref, new)
        out["psi"] = round(psi, 4)
        r_clean = ref.dropna()
        n_clean = new.dropna()
        if len(r_clean) >= 20 and len(n_clean) >= 20:
            try:
                ks_stat, ks_p = scistats.ks_2samp(r_clean, n_clean)
                out["ks_stat"] = round(float(ks_stat), 4)
                out["ks_pvalue"] = round(float(ks_p), 6)
                out["ks_significant"] = bool(ks_p < _KS_PVALUE_SIG)
            except Exception:  # noqa: BLE001
                out["ks_stat"] = None
                out["ks_pvalue"] = None
        out["ref_mean"] = _safe(round(float(r_clean.mean()), 4)) if len(r_clean) else None
        out["new_mean"] = _safe(round(float(n_clean.mean()), 4)) if len(n_clean) else None
    else:
        cat = _psi_categorical(ref.astype(object), new.astype(object))
        out.update(cat)
        out["psi"] = round(cat["psi"], 4)
    out["severity"] = _severity(out["psi"])
    return out


def detect_drift(reference: pd.DataFrame, new: pd.DataFrame) -> dict:
    """
    Compare two datasets and return a per-column drift report plus a summary.

    Only columns present in BOTH dataframes are compared. Columns missing on
    either side are reported separately (a column disappearing is itself a
    schema-level drift signal).
    """
    ref_cols = set(reference.columns)
    new_cols = set(new.columns)
    shared = [c for c in reference.columns if c in new_cols]
    only_ref = sorted(ref_cols - new_cols)
    only_new = sorted(new_cols - ref_cols)

    columns: list[dict] = []
    for c in shared:
        try:
            d = _column_drift(reference[c], new[c])
            d["name"] = c
            columns.append(d)
        except Exception as e:  # noqa: BLE001 - keep partial reports robust
            columns.append({"name": c, "error": f"drift calculation failed: {e}"})

    sig = sum(1 for c in columns if c.get("severity") == "significant")
    mod = sum(1 for c in columns if c.get("severity") == "moderate")
    summary = {
        "reference_rows": int(len(reference)),
        "new_rows": int(len(new)),
        "columns_compared": len(columns),
        "columns_significant": sig,
        "columns_moderate": mod,
        "columns_stable": len(columns) - sig - mod,
        "schema_only_in_reference": only_ref,
        "schema_only_in_new": only_new,
        "overall_verdict": (
            "significant_drift" if sig > 0
            else "moderate_drift" if mod > 0
            else "stable"
        ),
    }
    # Sort columns by severity then PSI desc so worst is first in the UI.
    sev_rank = {"significant": 0, "moderate": 1, "stable": 2}
    columns.sort(key=lambda c: (sev_rank.get(c.get("severity", "stable"), 3),
                                -c.get("psi", 0)))
    return {"summary": summary, "columns": columns}
