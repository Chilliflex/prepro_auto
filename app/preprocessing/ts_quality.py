"""
Time-series quality score: 7 dimensions, weights fixed, arithmetic visible.

    temporal completeness   25   missing grid steps + empty rows
    timestamp integrity     20   unparseable / null / duplicate / backward
    cell completeness       15   NaN cells (outage rows counted above, not here)
    outliers + stuck        15   Hampel spikes + frozen-sensor runs
    frequency regularity    10   share of steps that match the dominant step
    type mismatch           10   values that fail their column's majority type
    span sufficiency         5   history vs the cycle the frequency implies

Every dimension's deduction is  weight × severity  with the severity rule
stated in its detail string, next to the measured numbers that produced it —
the same "no bare numbers" contract as the tabular score. The score starts at
100 and subtracts; it is a cleaning-progress tracker for THIS dataset, not a
calibrated cross-dataset measure (the note says so).

Two honesty rules bind the dimensions together:
  * A grid row whose data columns are ALL NaN is a missing time step
    (dimension 1), not a pile of missing cells (dimension 3) — otherwise a
    reindexed gap would be punished twice.
  * Runs of a column's DOMINANT value are excluded from the stuck count —
    night-zero production is an operating state, not a frozen sensor (the
    same rule the outlier stage applies).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import re

from app.preprocessing.time_index import detect_time_columns, analyze_time_series
from app.preprocessing.ts_cleaning import (
    hampel_flags, hampel_window, stuck_threshold, stuck_report,
)

# Columns the feature stage engineers (its naming contract). Their leading
# NaNs exist BY CONSTRUCTION (a lag-96 column has no past for its first 96
# rows), so cell completeness excludes them — otherwise adding features would
# permanently depress a "cleaning progress" score. The exclusion is disclosed.
_ENGINEERED_RE = re.compile(
    r"(_lag\d+$|_roll\d+_(mean|std|min|max|median)$|_hour_(sin|cos)$"
    r"|_doy_(sin|cos)$|_dayofweek$|_month$|_dayofyear$|_hour$)"
)

# Dimension weights — the locked design. They sum to 100.
WEIGHTS = {
    "temporal_completeness": 25,
    "timestamp_integrity": 20,
    "cell_completeness": 15,
    "outliers_stuck": 15,
    "frequency_regularity": 10,
    "type_mismatch": 10,
    "span_sufficiency": 5,
}

# Severity multipliers: the share of damage at which a dimension is FULLY
# lost. Stated on each deduction so the reader can disagree with the rule.
_INTEGRITY_FULL_AT = 1 / 3     # a third of timestamps damaged = total loss
_CELL_FULL_AT = 1 / 2          # half the cells missing = total loss
_ANOMALY_FULL_AT = 1 / 10      # a tenth of values anomalous = total loss
_MISMATCH_FULL_AT = 1 / 3      # a third of values off-type = total loss

# The span rule: _MIN_CYCLES of the relevant seasonal cycle (same 3-cycle
# rule the feature stage uses to admit a lag candidate).
_SPAN_CYCLES = 3

# Cost caps for the outlier scan (this runs on every profile/view refresh).
# Both caps are DISCLOSED in the dimension detail when they bite.
_MAX_OUTLIER_COLS = 10
_MAX_OUTLIER_POINTS = 10_000


def _dim(dimension: str, severity: float, detail: str) -> dict:
    w = WEIGHTS[dimension]
    sev = max(0.0, min(1.0, severity))
    return {
        "dimension": dimension.replace("_", " ") + f" (weight {w})",
        "points": round(w * sev, 1),
        "detail": detail,
        "at_cap": sev >= 1.0,
    }


def compute_ts_quality(df: pd.DataFrame, time_column: str | None = None,
                       epoch_unit: str | None = None) -> dict:
    """Score `df` as a time series. Detects the time column when not given."""
    n_rows = len(df)
    if n_rows == 0:
        return {"quality_score": 0.0, "time_column": None,
                "quality_breakdown": {"scoring": "time_series",
                                      "deductions": [],
                                      "note": "Empty dataset."}}

    # ── time axis ───────────────────────────────────────────────────────────
    chosen = None
    if time_column is not None and time_column in df.columns:
        chosen = {"column": time_column, "epoch_unit": epoch_unit}
    else:
        cands = detect_time_columns(df)
        if cands:
            chosen = cands[0]

    analysis = None
    if chosen is not None:
        try:
            analysis = analyze_time_series(df, chosen["column"],
                                           epoch_unit=chosen.get("epoch_unit"))
        except ValueError:
            analysis = None

    tcol = chosen["column"] if chosen else None
    data_cols = [c for c in df.columns if c != tcol and "__was_" not in str(c)
                 and "__fc_" not in str(c)]
    # Engineered feature columns (lags/rolling/calendar) are DERIVED from the
    # raw signals: their NaN heads are by construction and their values copy
    # the base column's anomalies, so quality is measured on raw columns only.
    raw_cols = [c for c in data_cols if not _ENGINEERED_RE.search(str(c))]
    n_engineered = len(data_cols) - len(raw_cols)
    deductions: list[dict] = []

    # Rows whose raw data columns are ALL NaN belong to the time grid (dim 1).
    if raw_cols:
        all_nan_rows = df[raw_cols].isna().all(axis=1)
        n_empty_rows = int(all_nan_rows.sum())
    else:
        all_nan_rows = pd.Series(False, index=df.index)
        n_empty_rows = 0

    if analysis is None:
        checked = len(df.columns)
        deductions.append(_dim(
            "timestamp_integrity", 1.0,
            f"No usable time axis: none of the {checked} column(s) yields ≥ 3 "
            f"valid timestamps. A time series without a time axis fails this "
            f"dimension entirely."))
        deductions.append(_dim(
            "temporal_completeness", 1.0,
            "Cannot assess the time grid without a time axis — counted as "
            "fully missing."))
        deductions.append(_dim(
            "frequency_regularity", 1.0,
            "No time axis — no step spacing to conform to."))
        deductions.append(_dim(
            "span_sufficiency", 1.0,
            "No time axis — the covered span is unknown."))
    else:
        a = analysis
        freq = a["freq_seconds"]

        # 1 · temporal completeness
        if freq:
            missing = a["total_missing_steps"] + n_empty_rows
            expected = max(a["expected_rows"], 1)
            share = missing / expected
            deductions.append(_dim(
                "temporal_completeness", share,
                f"{a['total_missing_steps']} missing grid step(s) + "
                f"{n_empty_rows} empty row(s) of {expected} expected "
                f"({share:.1%}) × weight {WEIGHTS['temporal_completeness']} "
                f"= −{WEIGHTS['temporal_completeness'] * min(1, share):.1f}."))
        else:
            deductions.append(_dim(
                "temporal_completeness", 0.0,
                "Not assessable — no dominant step means no grid to be "
                "missing from (the frequency dimension carries that loss)."))

        # 2 · timestamp integrity
        bad = (a["n_unparseable"] + a["n_null"] + a["n_duplicate_rows"]
               + a["n_backward"])
        share = bad / max(n_rows, 1)
        deductions.append(_dim(
            "timestamp_integrity", share / _INTEGRITY_FULL_AT,
            f"{a['n_unparseable']} unparseable + {a['n_null']} null + "
            f"{a['n_duplicate_rows']} duplicate + {a['n_backward']} backward "
            f"= {bad} of {n_rows} rows ({share:.1%}); rule: "
            f"{_INTEGRITY_FULL_AT:.0%} damaged = full loss."))

        # 5 · frequency regularity
        if freq:
            conf = a["conformance"] or 0.0
            deductions.append(_dim(
                "frequency_regularity", 1.0 - conf,
                f"{conf:.1%} of consecutive steps match the dominant "
                f"{a['freq_label']} step → (1 − {conf:.3f}) × "
                f"{WEIGHTS['frequency_regularity']}."))
        else:
            deductions.append(_dim(
                "frequency_regularity", 1.0,
                "No dominant step: the spacing between consecutive rows has "
                "no majority value — irregular/event data."))

        # 7 · span sufficiency
        span_sec = (pd.Timestamp(a["span_end"]) - pd.Timestamp(a["span_start"])
                    ).total_seconds()
        if freq:
            if freq < 86400:
                cycle_sec, cycle_name = 86400.0, "daily"
            elif freq < 7 * 86400:
                cycle_sec, cycle_name = 7 * 86400.0, "weekly"
            else:
                cycle_sec, cycle_name = 365.25 * 86400.0, "yearly"
            need = _SPAN_CYCLES * cycle_sec
            severity = max(0.0, 1.0 - span_sec / need)
            deductions.append(_dim(
                "span_sufficiency", severity,
                f"Span {span_sec / 86400:.1f} day(s) vs the {_SPAN_CYCLES} "
                f"{cycle_name} cycle(s) ({need / 86400:.0f} d) needed to "
                f"model the pattern this frequency implies "
                f"({span_sec / cycle_sec:.1f} of {_SPAN_CYCLES} cycles)."))
        else:
            deductions.append(_dim(
                "span_sufficiency", 0.0,
                "Not assessable — no frequency, so no implied cycle length."))

    # 3 · cell completeness (excludes all-NaN rows — they are dim 1's — and
    # engineered feature columns, whose leading NaNs are by construction)
    if raw_cols:
        body = df.loc[~all_nan_rows, raw_cols]
        total_cells = int(body.shape[0]) * len(raw_cols)
        nan_cells = int(body.isna().sum().sum())
        share = nan_cells / max(total_cells, 1)
        eng_txt = (f"; {n_engineered} engineered feature column(s) excluded — "
                   f"lag/rolling heads are NaN by construction"
                   if n_engineered else "")
        deductions.append(_dim(
            "cell_completeness", share / _CELL_FULL_AT,
            f"{nan_cells} NaN cell(s) of {total_cells} "
            f"({share:.1%}, {n_empty_rows} all-empty row(s) excluded — they "
            f"count as missing time steps{eng_txt}); rule: "
            f"{_CELL_FULL_AT:.0%} missing = full loss."))
    else:
        deductions.append(_dim("cell_completeness", 0.0,
                               "No data columns beside the time axis."))

    # 4 · outliers + stuck (raw signals only — a lag column is a shifted copy
    # and would double-count the base column's spikes)
    num_cols = [c for c in raw_cols if pd.api.types.is_numeric_dtype(df[c])
                and int(df[c].notna().sum()) >= 30]
    if num_cols:
        assessed = num_cols[:_MAX_OUTLIER_COLS]
        freq_sec = analysis["freq_seconds"] if analysis else None
        step = max(1, int(np.ceil(n_rows / _MAX_OUTLIER_POINTS)))
        anomalous = 0
        total = 0
        for c in assessed:
            s = pd.to_numeric(df[c], errors="coerce")
            sub = s.iloc[::step].reset_index(drop=True)
            w = hampel_window((freq_sec or 0) * step or None)
            mask, _med, _sc = hampel_flags(sub, w)
            rep = stuck_report(sub, stuck_threshold(sub))
            stuck_cells = sum(v["n_cells"] for v in rep["values"]
                              if not v["is_mode"])
            anomalous += int(mask.sum()) + stuck_cells
            total += int(sub.notna().sum())
        # Physics plausibility flags (night production, above rated, …) set
        # by the physics stage join the anomaly count — they are measured
        # violations of known physics, the strongest outlier evidence there is.
        imp_cols = [c for c in df.columns
                    if str(c).endswith("__was_implausible")]
        n_implausible = int(sum(int(df[c].sum()) for c in imp_cols))
        anomalous += n_implausible
        phys_txt = (f" + {n_implausible} physics-implausible value(s) "
                    f"flagged by the physics stage" if imp_cols else "")

        share = anomalous / max(total, 1)
        caps = []
        if len(num_cols) > len(assessed):
            caps.append(f"first {len(assessed)} of {len(num_cols)} numeric "
                        f"column(s)")
        if step > 1:
            caps.append(f"every {step}th point")
        cap_txt = f" (assessed on {', '.join(caps)})" if caps else ""
        deductions.append(_dim(
            "outliers_stuck", share / _ANOMALY_FULL_AT,
            f"{anomalous} anomalous value(s) (Hampel spikes + non-mode frozen "
            f"runs{phys_txt}) of {total} assessed ({share:.2%}){cap_txt}; "
            f"rule: {_ANOMALY_FULL_AT:.0%} anomalous = full loss. Runs of a "
            f"column's dominant value (e.g. night zeros) are not counted."))
    else:
        deductions.append(_dim("outliers_stuck", 0.0,
                               "No numeric columns with ≥ 30 observed values."))

    # 6 · type mismatch (string columns whose values are mostly numeric)
    obj_cols = [c for c in raw_cols
                if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    mism_cells = 0
    mism_total = 0
    for c in obj_cols:
        vals = df[c].dropna()
        if len(vals) < 10:
            continue
        parsed = pd.to_numeric(vals, errors="coerce")
        rate = float(parsed.notna().mean())
        if rate >= 0.6:              # majority numeric → the rest are off-type
            mism_cells += int(parsed.isna().sum())
            mism_total += len(vals)
    if mism_total:
        share = mism_cells / mism_total
        deductions.append(_dim(
            "type_mismatch", share / _MISMATCH_FULL_AT,
            f"{mism_cells} value(s) of {mism_total} in majority-numeric text "
            f"column(s) fail to parse as numbers ({share:.1%}); rule: "
            f"{_MISMATCH_FULL_AT:.0%} off-type = full loss."))
    else:
        deductions.append(_dim(
            "type_mismatch", 0.0,
            "No text column holds majority-numeric values — nothing off-type."))

    score = max(0.0, round(100.0 - sum(d["points"] for d in deductions), 1))
    return {
        "quality_score": score,
        "time_column": tcol,
        "quality_breakdown": {
            "scoring": "time_series",
            "deductions": deductions,
            "note": (
                "Time-series scoring: 7 fixed-weight dimensions "
                "(25/20/15/15/10/10/5). Each deduction is weight × severity "
                "with its rule stated beside the measured numbers. Use it to "
                "track THIS dataset's cleaning progress, not to compare "
                "datasets."
            ),
        },
    }
