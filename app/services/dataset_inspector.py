"""
Dataset inspector.

Takes a pandas DataFrame and produces a small, JSON-safe summary:
  - row_count, column_count
  - columns: name + raw pandas dtype
  - preview: first N rows as a list of dicts (safe for JSON serialisation)

This is intentionally lightweight. It is NOT the profiler (Week 3) — it does
no statistics, no type inference, no semantics. It just answers
"what shape is this and what does the top look like?"
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _json_safe(value: Any) -> Any:
    """
    Convert a single cell value into something json.dumps can handle.
    Pandas/numpy produce types (NaN, np.int64, Timestamp) that break JSON.
    """
    # Missing values -> None
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    # pandas NaT / NA
    try:
        if pd.isna(value):
            return None
    except (ValueError, TypeError):
        pass  # arrays etc. — fall through

    # numpy scalar -> python scalar
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)

    # Timestamps / dates -> ISO string
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    # Everything else -> string if not already a primitive
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def inspect_dataframe(df: pd.DataFrame, preview_rows: int = 10) -> dict:
    """
    Return a JSON-safe summary dict of the DataFrame.
    """
    columns = [
        {"name": str(col), "pandas_dtype": str(df[col].dtype)}
        for col in df.columns
    ]

    head = df.head(preview_rows)
    preview: list[dict] = []
    for _, row in head.iterrows():
        preview.append({str(col): _json_safe(row[col]) for col in df.columns})

    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "preview": preview,
    }
