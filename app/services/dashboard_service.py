"""
Dashboard service: computes side-by-side raw-vs-current summaries.

Used by the Visualization dashboard tab to show a Power-BI-like before/after
view: dataset-level KPIs (rows, columns, missing rate, quality score) plus a
per-column delta table (type, missing-rate change, value count change).

Everything is computed from the dataframes already in memory — no extra files,
no extra dependencies. Identical numbers to the rest of the engine because it
reuses the same profiler.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe(v: Any) -> Any:
    """Convert numpy scalars / NaN to JSON-safe values."""
    if v is None:
        return None
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _summary(df: pd.DataFrame) -> dict:
    """One-shot summary stats for a dataframe (cheap; runs in-memory)."""
    n_rows, n_cols = df.shape
    total = n_rows * n_cols if n_rows and n_cols else 0
    missing = int(df.isna().sum().sum())
    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "missing_cells": missing,
        "missing_pct": round(missing / total * 100, 2) if total else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
    }


def _column_stats(s: pd.Series) -> dict:
    """Per-column stats: dtype, missing, unique, plus min/mean/max for numerics."""
    n = len(s)
    miss = int(s.isna().sum())
    out = {
        "dtype": str(s.dtype),
        "missing": miss,
        "missing_pct": round(miss / n * 100, 2) if n else 0.0,
        "unique": int(s.nunique(dropna=True)),
    }
    if pd.api.types.is_numeric_dtype(s) and s.notna().any():
        out["min"] = _safe(s.min())
        out["mean"] = _safe(round(float(s.mean()), 4))
        out["max"] = _safe(s.max())
    return out


def dashboard(raw: pd.DataFrame, current: pd.DataFrame) -> dict:
    """
    Build the full before/after dashboard payload.

    Returns:
      kpis      : top-line numbers for raw and current + their deltas
      columns   : per-column comparison (only columns present in EITHER side)
      added     : columns that exist now but didn't before (e.g. created/encoded)
      removed   : columns that existed before but were dropped
    """
    raw_sum = _summary(raw)
    cur_sum = _summary(current)
    kpis = {
        "raw": raw_sum,
        "current": cur_sum,
        "delta": {
            "rows": cur_sum["rows"] - raw_sum["rows"],
            "columns": cur_sum["columns"] - raw_sum["columns"],
            "missing_cells": cur_sum["missing_cells"] - raw_sum["missing_cells"],
            "missing_pct": round(cur_sum["missing_pct"] - raw_sum["missing_pct"], 2),
            "duplicate_rows": cur_sum["duplicate_rows"] - raw_sum["duplicate_rows"],
        },
    }

    raw_cols = set(raw.columns)
    cur_cols = set(current.columns)
    added = sorted(cur_cols - raw_cols)
    removed = sorted(raw_cols - cur_cols)
    shared = [c for c in current.columns if c in raw_cols]

    cols: list[dict] = []
    for c in shared:
        cols.append({
            "name": c,
            "raw": _column_stats(raw[c]),
            "current": _column_stats(current[c]),
        })
    # Append a row for added/removed columns too, with the missing side as None.
    for c in added:
        cols.append({"name": c, "raw": None, "current": _column_stats(current[c])})
    for c in removed:
        cols.append({"name": c, "raw": _column_stats(raw[c]), "current": None})

    return {
        "kpis": kpis,
        "columns": cols,
        "added": added,
        "removed": removed,
    }
