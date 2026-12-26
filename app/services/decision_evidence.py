"""Small, immutable samples of the actual frame each decision analysed.

Evidence lives alongside dataset artifacts, rather than in execution parameters.
Row numbers are 1-based positions in the named dataset version, not CSV text lines.
Aggregate recommendations carry full-frame statistics and labelled context rows;
five examples alone cannot prove a distribution or a correlation.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd

from app.services.storage import storage


def _key(card):
    return f"decision_evidence/{card.job_id}/{card.id}.json"


def _value(v):
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (datetime, date, pd.Timestamp)):
        return v.isoformat()
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if not math.isfinite(v):
            return str(v)
    if isinstance(v, int) and abs(v) > 2**53-1:
        return str(v)  # Preserve exact identifiers in JavaScript's number range.
    if isinstance(v, (str, bool, int, float)):
        return v
    return str(v)


def _selection(card, df, time_col):
    """Return positions, issue/context label, criterion and full-frame facts."""
    col, params, stage = card.column_name, card.params or {}, card.stage_name
    s = df[col].reset_index(drop=True) if col in df else None
    stats = {}
    if s is not None:
        stats = {"missing_rows": int(s.isna().sum()), "distinct_values": int(s.nunique(dropna=True))}
    if stage == "missing_values" and s is not None:
        positions = np.flatnonzero(s.isna())
        stats["missing_share"] = float(s.isna().mean()) if len(s) else 0
        return positions[:5], "issue", f"'{col}' is missing in each shown row.", stats, len(positions)
    if stage == "outliers" and s is not None:
        numeric = pd.to_numeric(s, errors="coerce")
        if "window" in params and time_col in df:
            from app.preprocessing.ts_cleaning import hampel_flags
            order = df[time_col].reset_index(drop=True).sort_values(kind="stable", na_position="last").index.to_numpy()
            mask, med, scores = hampel_flags(numeric.iloc[order].reset_index(drop=True), params["window"])
            flagged = np.flatnonzero(mask.fillna(False))
            stats.update(window=params["window"], flagged_rows=len(flagged))
            return order[flagged[:5]], "issue", "Hampel deviation from the rolling median in time order.", stats, len(flagged)
        if "min_run" in params:
            from app.preprocessing.ts_cleaning import _value_runs
            order = (df[time_col].reset_index(drop=True).sort_values(kind="stable", na_position="last").index.to_numpy()
                     if time_col in df else np.arange(len(df)))
            ordered = s.iloc[order].reset_index(drop=True)
            _, lengths = _value_runs(ordered)
            flagged = np.flatnonzero((lengths >= params["min_run"]) & ordered.notna())
            return order[flagged[:5]], "issue", f"Identical consecutive readings in runs of at least {params['min_run']} steps.", stats, len(flagged)
        if "low" in params and "high" in params:
            from app.preprocessing.outliers import iqr_bounds, modified_zscore
            low, high = iqr_bounds(numeric.dropna(), 1.5)
            z = modified_zscore(numeric).reindex(numeric.index, fill_value=0)
            mask = (numeric < low) | (numeric > high) | (z.abs() > 3.5)
            flagged = np.flatnonzero(mask.fillna(False))
            stats.update(iqr_low=_value(low), iqr_high=_value(high), modified_z_threshold=3.5,
                         flagged_rows=len(flagged))
            return flagged[:5], "issue", "Outside the 1.5×IQR fence or absolute modified-Z greater than 3.5 (the stage's detection rule).", stats, len(flagged)
    if stage == "outliers" and col is None and "row_indices" in params:
        positions = [int(i) for i in params["row_indices"] if 0 <= int(i) < len(df)]
        return positions[:5], "issue", "Rows flagged by the stage's Isolation Forest detector.", stats, params.get("issue_count", len(positions))
    if stage == "time_index" and s is not None:
        from app.preprocessing.time_index import _parse_datetime
        parsed, _ = _parse_datetime(s, epoch_unit=params.get("epoch_unit"))
        action = card.recommendation
        if action == "ts_dedupe_timestamps":
            mask = parsed.notna() & parsed.duplicated(keep=False)
            criterion = "Repeated parsed timestamps (all occurrences are eligible for review)."
        elif action == "ts_sort_by_time":
            mask = parsed.diff().dt.total_seconds().lt(0)
            criterion = "Timestamp precedes the preceding dataset row."
        elif action == "ts_set_time_column" and parsed.isna().any():
            mask = parsed.isna()
            criterion = "Missing or unparseable timestamps."
        else:
            mask = None
        if mask is not None:
            positions = np.flatnonzero(mask.fillna(False))
            return positions[:5], "issue", criterion, stats, len(positions)
    if s is not None and stage == "scaling":
        numeric = pd.to_numeric(s, errors="coerce").dropna()
        stats.update(minimum=_value(numeric.min()), maximum=_value(numeric.max()),
                     median=_value(numeric.median()), skew=_value(numeric.skew()))
        positions = numeric.sort_values(kind="stable").index.to_numpy()
        selected = positions[np.unique(np.linspace(0, len(positions)-1, min(5, len(positions)), dtype=int))] if len(positions) else []
        return selected, "context", "Observed values spanning the column's range; statistics use all rows.", stats, None
    if s is not None and stage == "encoding":
        positions = np.flatnonzero(s.notna() & ~s.duplicated())[:5]
        stats["category_counts"] = [{"value": _value(v), "count": int(n)} for v, n in s.value_counts().head(5).items()]
        return positions, "context", "Actual distinct category values; cardinality and counts use the full column.", stats, None
    if stage == "correlation" and s is not None:
        partner = params.get("correlated_with")
        if partner in df:
            stats["paired_column"] = partner
            stats["stage_correlation"] = params.get("correlation")
            mask = s.notna() & df[partner].reset_index(drop=True).notna()
            return np.flatnonzero(mask)[:5], "context", "Paired observed values; five rows do not establish correlation. The statistic is from the full stage analysis.", stats, None
        stats["leak_type"] = params.get("leak_type")
    # Feature proposals, physics recommendations and global leakage findings
    # have no universally valid row-level 'error' predicate.
    return np.arange(min(5, len(df))), "context", "Actual source rows for review; this recommendation concerns column or dataset structure, not five individually invalid rows.", stats, None


def build_evidence(card, job, df):
    time_col = (job.ts_meta or {}).get("time_column")
    positions, kind, criterion, stats, count = _selection(card, df, time_col)
    important = [card.column_name, (card.params or {}).get("correlated_with"), time_col]
    columns = list(dict.fromkeys([c for c in important if c in df] + list(df.columns)))[:24]
    rows = [{"row_number": int(i)+1, "index_label": _value(df.index[int(i)]),
             "values": {str(c): _value(df[c].iloc[int(i)]) for c in columns}}
            for i in positions]
    return {"available": True, "decision_id": card.id, "source_version": job.active_version or 0,
            "source_shape": list(df.shape), "sample_kind": kind, "criterion": criterion,
            "matching_rows": count, "statistics": stats, "columns": [str(c) for c in columns],
            "focus_columns": [str(c) for c in important if c in df], "rows": rows,
            "columns_omitted": max(0, len(df.columns)-len(columns)),
            "row_number_note": "Row numbers are 1-based positions in this analysed dataset version, excluding the header; index labels are shown separately. They are not physical file line numbers.",
            "sample_note": "Up to five real rows, saved when this card was generated. Fewer are shown when fewer matching rows exist. This sample supports review; it does not prove a suggested change is correct."}


def capture_card_evidence(job, df, cards, db):
    if not cards:
        return
    db.flush()  # Assign card UUIDs before writing their evidence artifacts.
    for card in cards:
        evidence = build_evidence(card, job, df)
        storage.save_bytes(_key(card), json.dumps(evidence, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def capture_frame_evidence(card, job, frame, positions, *, kind, criterion,
                           statistics=None, matching_rows=None, focus_columns=None,
                           row_number_note=None, sample_note=None, tables=None):
    """Evidence built from a frame the caller prepared (the forecasting stages:
    the gridded series with its flags, a fold table, sampled forecast rows).
    Same payload shape as build_evidence, so the same viewer renders it; `tables`
    carries extra named tables (list of row dicts) for callers that need them."""
    columns = [str(c) for c in frame.columns][:24]
    focus = [c for c in (focus_columns or []) if c in columns]
    rows = [{"row_number": int(i) + 1, "index_label": _value(frame.index[int(i)]),
             "values": {c: _value(frame[c].iloc[int(i)]) for c in columns}}
            for i in positions]
    evidence = {
        "available": True, "decision_id": card.id, "source_version": job.active_version or 0,
        "source_shape": list(frame.shape), "sample_kind": kind, "criterion": criterion,
        "matching_rows": matching_rows, "statistics": statistics or {}, "columns": columns,
        "focus_columns": focus, "rows": rows,
        "columns_omitted": max(0, len(frame.columns) - len(columns)),
        "row_number_note": row_number_note or (
            "Row numbers are 1-based positions on the regular time grid built from the "
            "analysed dataset version (one row per period); the index label is the period start."),
        "sample_note": sample_note or (
            "Real values, saved when this card was generated. The sample supports review; "
            "it does not prove a suggested change is correct."),
    }
    if tables:
        evidence["tables"] = tables
    storage.save_bytes(_key(card), json.dumps(_jsonable(evidence), ensure_ascii=False,
                                              allow_nan=False).encode("utf-8"))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return _value(o)


def delete_card_evidence(card):
    """Remove a sample when its owning card is discarded or re-analysed."""
    storage.delete(_key(card))


def get_card_evidence(card, job):
    key = _key(card)
    if not storage.exists(key):
        return {"available": False, "decision_id": card.id,
                "reason": "This card predates evidence capture. Re-run its analysis stage to create evidence from the current dataset."}
    result = json.loads(storage.load_bytes(key))
    result["current_version"] = job.active_version or 0
    return result
