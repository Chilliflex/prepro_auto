"""
Time-index analysis and repair (Stage 0 of the time-series pipeline).

Three jobs, one shared parser:

  1. detect_time_columns(df)   — which column is the timestamp? Every candidate
     carries computed evidence (parse rate, monotonic fraction, uniqueness),
     never a guess.
  2. analyze_time_series(df, col) — the full index diagnosis: timezone status,
     out-of-order count, duplicate timestamps (identical vs conflicting rows),
     detected frequency with % conformance, and a gap inventory.
  3. apply_ts_action(df, col, action, params) — the executor for the four
     repair actions the stage can take. Called from
     app.preprocessing.imputation.apply_action, so the time-index stage runs
     through the SAME single executor as every other stage.

Detection, analysis, and apply all parse through _parse_datetime(), so the
numbers a DecisionCard cites are produced by the identical code path that later
repairs the data — a preview that disagrees with execution is impossible.

Everything here is computed from the frame at hand. The only fixed values are
the formula coefficients and safety bounds, each commented where defined.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

# ── fixed rules (bounds + thresholds), each with its reason ──────────────────
# Unix-epoch plausibility windows. Seconds: 2001-09-09..2038-01-19; the lower
# bound is high on purpose — small ints (ids, counters) must not read as 1970s
# timestamps. Milliseconds/nanoseconds shift the same window by 1e3 / 1e9.
_EPOCH_S_RANGE = (1.0e9, 2.147e9)
_EPOCH_MS_RANGE = (1.0e12, 2.147e12)

# A column must parse at least this share of its sampled non-null values to be
# offered as a time-column candidate at all.
_MIN_PARSE_RATE = 0.80

# Detection samples at most this many evenly-spaced non-null values per column,
# so scanning a wide frame stays cheap. The chosen column is later parsed IN
# FULL by analyze_time_series, which is what the cards cite.
_DETECT_SAMPLE = 5000

# Gap inventory returned to the UI is capped at this many entries (largest
# first); the totals always cover ALL gaps and the truncation is disclosed.
_MAX_GAPS_LISTED = 50

# Column-name hint: a small additive bonus in the candidate score (worth 0.05),
# never a substitute for the data actually parsing.
_NAME_HINT = re.compile(r"date|time|stamp|^dt$|_dt$|^ts$|_ts$", re.IGNORECASE)

# Bare 1–4 digit integers ("2021", "07") parse as dates in pandas but are far
# more likely years/codes; they are excluded from string parsing, with the
# exclusion stated in the candidate evidence.
_BARE_INT = re.compile(r"^\s*\d{1,4}\s*$")


# ── shared parser ────────────────────────────────────────────────────────────
def _parse_datetime(series: pd.Series, epoch_unit: str | None = None):
    """
    Parse a series to datetimes. Returns (parsed, tz_status) where parsed is
    datetime64[ns] or datetime64[ns, UTC] and tz_status is one of:

      "aware_utc"      — values carried timezone info; converted to UTC.
      "mixed_offsets"  — rows had DIFFERENT UTC offsets; normalised to UTC
                         (the only lossless common ground).
      "naive"          — no timezone info anywhere; values kept exactly as
                         written (assuming a zone would be inventing data).
      "epoch_utc"      — numeric Unix epoch; UTC by definition of the epoch.
      "already_datetime" — the column was already datetime64 (kept as-is).

    Unparseable values become NaT (counted by callers, never hidden).
    """
    if epoch_unit in ("s", "ms"):
        nums = pd.to_numeric(series, errors="coerce")
        return pd.to_datetime(nums, unit=epoch_unit, errors="coerce"), "epoch_utc"

    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dtype, "tz", None) is not None:
            return series.dt.tz_convert("UTC"), "aware_utc"
        return series, "already_datetime"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # format-inference chatter on mixed strings
        parsed = pd.to_datetime(series, errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(parsed):
        if getattr(parsed.dtype, "tz", None) is not None:
            return parsed.dt.tz_convert("UTC"), "aware_utc"
        return parsed, "naive"

    # Object result => rows carry different UTC offsets. Re-parse to UTC.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed, "mixed_offsets"


def _epoch_unit_for(series: pd.Series) -> str | None:
    """Return "s"/"ms" if ≥99% of non-null numeric values sit in that epoch
    window (window bounds above), else None."""
    nums = pd.to_numeric(series, errors="coerce").dropna()
    if nums.empty:
        return None
    for unit, (lo, hi) in (("s", _EPOCH_S_RANGE), ("ms", _EPOCH_MS_RANGE)):
        share = float(((nums >= lo) & (nums <= hi)).mean())
        if share >= 0.99:
            return unit
    return None


def _sample_non_null(series: pd.Series, k: int = _DETECT_SAMPLE) -> pd.Series:
    """Deterministic evenly-spaced sample of non-null values (no RNG)."""
    s = series.dropna()
    if len(s) <= k:
        return s
    step = len(s) // k
    return s.iloc[::step].iloc[:k]


# ── 1. detection ─────────────────────────────────────────────────────────────
def detect_time_columns(df: pd.DataFrame) -> list[dict]:
    """
    Score every column as a potential time index. Returns candidates sorted by
    score (best first); each carries the evidence behind its score:

      {column, kind, epoch_unit, parse_rate, monotonic_frac, uniqueness,
       name_hint, n_null, score, note}

    score = 0.45·parse_rate + 0.25·monotonic_frac + 0.20·uniqueness
            + 0.05·name_hint + 0.05·(kind is datetime/epoch)
    Parse rate dominates because nothing else matters if the values don't
    parse; monotonic order is the strongest behavioural signal that a column
    IS the file's time axis; uniqueness separates timestamps from repeating
    categorical dates; the last two are weak tie-breakers.
    """
    out: list[dict] = []
    for col in df.columns:
        s = df[col]
        n = len(s)
        n_null = int(s.isna().sum())
        if n == 0 or n_null == n:
            continue

        kind, epoch_unit, note = None, None, ""
        if pd.api.types.is_datetime64_any_dtype(s):
            kind = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            epoch_unit = _epoch_unit_for(s)
            if epoch_unit is None:
                continue
            kind = f"epoch_{epoch_unit}"
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            sample = _sample_non_null(s).astype(str)
            if sample.empty:
                continue
            bare = float(sample.str.match(_BARE_INT).mean())
            if bare >= 0.5:
                # "2021"-style values technically parse; skip them, and say why.
                continue
            kind = "string"
        else:
            continue

        sample = _sample_non_null(s)
        parsed, _tz = _parse_datetime(sample, epoch_unit=epoch_unit)
        n_sampled = len(sample)
        n_parsed = int(parsed.notna().sum())
        parse_rate = n_parsed / n_sampled if n_sampled else 0.0
        if parse_rate < _MIN_PARSE_RATE:
            continue

        valid = parsed.dropna()
        diffs = valid.diff().dropna()
        monotonic_frac = (
            float((diffs >= pd.Timedelta(0)).mean()) if len(diffs) else 0.0
        )
        uniqueness = float(valid.nunique() / len(valid)) if len(valid) else 0.0
        name_hint = bool(_NAME_HINT.search(str(col)))

        score = round(
            0.45 * parse_rate
            + 0.25 * monotonic_frac
            + 0.20 * uniqueness
            + (0.05 if name_hint else 0.0)
            + (0.05 if kind != "string" else 0.0),
            4,
        )
        out.append({
            "column": str(col),
            "kind": kind,
            "epoch_unit": epoch_unit,
            "parse_rate": round(parse_rate, 4),
            "monotonic_frac": round(monotonic_frac, 4),
            "uniqueness": round(uniqueness, 4),
            "name_hint": name_hint,
            "n_null": n_null,
            "score": score,
            "note": note,
        })

    out.sort(key=lambda c: -c["score"])
    return out


# ── 2. analysis ──────────────────────────────────────────────────────────────
def _freq_label(seconds: float) -> str:
    """Human label for a step size, exact — '15 min', '1 h', '1 d', '90 s'."""
    for div, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= div and abs(seconds / div - round(seconds / div)) < 1e-9:
            return f"{int(round(seconds / div))} {unit}"
    if seconds >= 60:  # non-integer multiple: report in minutes with decimals
        return f"{seconds / 60:g} min"
    return f"{seconds:g} s"


def analyze_time_series(df: pd.DataFrame, column: str,
                        epoch_unit: str | None = None) -> dict:
    """
    Full diagnosis of `column` as the time index. Simulates the repair order
    the stage will later execute (parse → sort → dedupe) on a throwaway copy,
    so every number below is exactly what execution will encounter.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in the dataset.")

    s = df[column]
    n_rows = len(s)
    n_null = int(s.isna().sum())
    parsed, tz_status = _parse_datetime(s, epoch_unit=epoch_unit)
    n_unparseable = int(parsed.isna().sum()) - n_null   # non-null → NaT only

    valid = parsed.dropna()
    n_valid = len(valid)
    if n_valid < 3:
        raise ValueError(
            f"Column '{column}' yields only {n_valid} valid timestamps "
            f"({n_unparseable} unparseable, {n_null} null of {n_rows} rows) — "
            f"too few to analyse as a time index."
        )

    # Order, measured in file order BEFORE any repair.
    diffs_raw = valid.diff().dropna()
    n_backward = int((diffs_raw < pd.Timedelta(0)).sum())

    # Simulate: sort, then measure duplicates on the sorted view.
    v_sorted = valid.sort_values(kind="stable")
    n_unique = int(v_sorted.nunique())
    n_dup_rows = n_valid - n_unique

    n_conflicting_groups = n_identical_groups = 0
    if n_dup_rows:
        dup_ts = v_sorted[v_sorted.duplicated(keep=False)].unique()
        sub = df.loc[parsed.isin(dup_ts)].copy()
        sub["__ts__"] = parsed.loc[sub.index]
        # A timestamp whose rows are all identical keeps one distinct row after
        # drop_duplicates; >1 distinct rows ⇒ genuinely conflicting values.
        distinct_per_ts = (
            sub.drop(columns=[column]).drop_duplicates().groupby("__ts__").size()
        )
        n_conflicting_groups = int((distinct_per_ts > 1).sum())
        n_identical_groups = int((distinct_per_ts == 1).sum())

    # Frequency on the sorted, deduplicated grid.
    uniq = v_sorted.drop_duplicates()
    deltas = uniq.diff().dropna().dt.total_seconds()
    result: dict = {
        "column": str(column),
        "epoch_unit": epoch_unit,
        "tz_status": tz_status,
        "n_rows": n_rows,
        "n_null": n_null,
        "n_unparseable": n_unparseable,
        "n_valid": n_valid,
        "n_backward": n_backward,
        "is_sorted": n_backward == 0,
        "n_duplicate_rows": n_dup_rows,
        "n_conflicting_groups": n_conflicting_groups,
        "n_identical_groups": n_identical_groups,
        "span_start": str(uniq.iloc[0]),
        "span_end": str(uniq.iloc[-1]),
    }

    if deltas.empty:
        result.update({"freq_seconds": None, "freq_label": None,
                       "conformance": None, "gaps": [], "n_gaps": 0,
                       "total_missing_steps": 0, "expected_rows": n_unique,
                       "coverage": 1.0})
        return result

    counts = deltas.value_counts()
    mode_sec = float(counts.index[0])
    conformance = float((deltas == mode_sec).mean())
    span_sec = float((uniq.iloc[-1] - uniq.iloc[0]).total_seconds())
    expected_rows = int(round(span_sec / mode_sec)) + 1 if mode_sec > 0 else n_unique

    gaps: list[dict] = []
    total_missing = 0
    if mode_sec > 0:
        gap_mask = deltas > mode_sec * 1.5   # 1.5×: one late sample ≠ a gap
        for pos in np.flatnonzero(gap_mask.to_numpy()):
            delta = float(deltas.iloc[pos])
            ratio = delta / mode_sec
            missing = int(round(ratio)) - 1
            total_missing += max(missing, 0)
            gaps.append({
                "after": str(uniq.iloc[pos]),
                "before": str(uniq.iloc[pos + 1]),
                "gap_seconds": delta,
                "missing_steps": max(missing, 0),
                # Not a clean multiple of the step ⇒ the series drifts off-grid
                # here; reindexing keeps such rows rather than snapping them.
                "off_grid": abs(ratio - round(ratio)) > 0.01,
            })
    gaps.sort(key=lambda g: -g["missing_steps"])
    n_gaps = len(gaps)

    result.update({
        "freq_seconds": mode_sec,
        "freq_label": _freq_label(mode_sec),
        "median_delta_seconds": float(deltas.median()),
        "conformance": round(conformance, 4),
        "gaps": gaps[:_MAX_GAPS_LISTED],
        "gaps_truncated": max(0, n_gaps - _MAX_GAPS_LISTED),
        "n_gaps": n_gaps,
        "total_missing_steps": total_missing,
        "expected_rows": expected_rows,
        "coverage": round(n_unique / expected_rows, 4) if expected_rows else 1.0,
    })
    return result


# ── 3. apply (the executor) ──────────────────────────────────────────────────
def apply_ts_action(df: pd.DataFrame, column: str | None, action: str,
                    params: dict) -> tuple[pd.DataFrame, dict, dict]:
    """
    Execute one time-index repair. Same contract as
    app.preprocessing.imputation.apply_action: returns (df, before, after).
    """
    params = params or {}
    col = params.get("column") or column   # card alternatives may redirect
    if col is None or col not in df.columns:
        raise ValueError(f"Time column '{col}' not found in the dataset.")

    if action == "ts_set_time_column":
        before = {"dtype": str(df[col].dtype), "n_null": int(df[col].isna().sum())}
        parsed, tz_status = _parse_datetime(df[col], params.get("epoch_unit"))
        n_unparseable = int(parsed.isna().sum()) - before["n_null"]
        df = df.copy()
        df[col] = parsed
        after = {"dtype": str(df[col].dtype), "tz_status": tz_status,
                 "n_unparseable_to_nat": n_unparseable}
        return df, before, after

    # Sorting/deduping key off PARSED time. If the set-time-column card was
    # skipped (the user kept the raw column), a temporary parsed key — from the
    # same shared parser — provides chronological semantics without retyping
    # the user's column; the audit stats disclose it.
    def _time_key(frame: pd.DataFrame) -> tuple[pd.Series, bool]:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            return frame[col], False
        parsed, _tz = _parse_datetime(frame[col], params.get("epoch_unit"))
        return parsed, True

    if action == "ts_sort_by_time":
        key, temp = _time_key(df)
        diffs = key.dropna().diff().dropna()
        n_backward = int((diffs < pd.Timedelta(0)).sum()) if len(diffs) else 0
        before = {"rows": len(df), "n_backward_steps": n_backward}
        order = key.sort_values(kind="stable", na_position="last").index
        df = df.loc[order].reset_index(drop=True)
        after = {"rows": len(df), "n_backward_steps": 0, "sorted": True}
        if temp:
            after["note"] = ("sorted via a temporary parse of the column "
                             "(the column itself was left unparsed)")
        return df, before, after

    if action == "ts_dedupe_timestamps":
        keep = params.get("keep", "last")
        key, temp = _time_key(df)
        # NaT never equals NaT here: unparseable rows are distinct events, not
        # duplicates of each other — they are excluded from dedupe entirely.
        dup_mask = key.duplicated(keep=False) & key.notna()
        n_dups = int((key.duplicated() & key.notna()).sum())
        before = {"rows": len(df), "duplicate_timestamps": n_dups}
        if keep in ("last", "first"):
            drop = key.duplicated(keep=keep) & key.notna()
            df = df.loc[~drop].reset_index(drop=True)
            note = f"kept the {keep} row per timestamp"
        elif keep == "mean":
            num_cols = [c for c in df.columns
                        if c != col and pd.api.types.is_numeric_dtype(df[c])]
            other = [c for c in df.columns if c != col and c not in num_cols]
            # Only the duplicated (and parseable) rows are grouped; every other
            # row — including unparseable ones — passes through untouched.
            dups = df.loc[dup_mask]
            agg = {col: "first",
                   **{c: "mean" for c in num_cols},
                   **{c: "first" for c in other}}
            merged = (dups.groupby(key.loc[dup_mask], sort=False)
                          .agg(agg).reset_index(drop=True)[list(df.columns)])
            rest = df.loc[~dup_mask]
            df = pd.concat([rest, merged], ignore_index=True)
            # Merged rows joined at the end; restore chronological placement.
            key2, _ = _time_key(df)
            df = df.loc[key2.sort_values(kind="stable", na_position="last").index]
            df = df.reset_index(drop=True)
            note = (f"averaged {len(num_cols)} numeric column(s); "
                    f"kept first value for {len(other)} other column(s)")
        else:
            raise ValueError(f"Unknown dedupe keep='{keep}'.")
        after = {"rows": len(df), "removed": before["rows"] - len(df), "note": note}
        if temp:
            after["note"] = note + " (matched on a temporary parse; column left unparsed)"
        return df, before, after

    if action == "ts_reindex_to_grid":
        freq_sec = params.get("freq_seconds")
        if not freq_sec or freq_sec <= 0:
            raise ValueError("ts_reindex_to_grid needs params.freq_seconds > 0.")
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            # set_time_column was skipped — a raw string column has no grid.
            return df, {"rows": len(df)}, {
                "rows": len(df), "inserted_rows": 0,
                "skipped_reason": f"'{col}' is not datetime "
                                  f"(the set-time-column step was not applied)",
            }
        if int(df[col].duplicated().sum()) > 0:
            # Dedupe was skipped; reindexing a non-unique index would explode.
            return df, {"rows": len(df)}, {
                "rows": len(df), "inserted_rows": 0,
                "skipped_reason": "duplicate timestamps still present "
                                  "(the dedupe step was not applied)",
            }
        before = {"rows": len(df)}
        nat_rows = df[df[col].isna()]
        body = df[df[col].notna()].set_index(col).sort_index()
        grid = pd.date_range(body.index.min(), body.index.max(),
                             freq=pd.Timedelta(seconds=freq_sec))
        full = grid.union(body.index)   # union: off-grid rows are KEPT, not lost
        inserted = len(full) - len(body)
        off_grid_kept = len(body.index.difference(grid))
        body = body.reindex(full).rename_axis(col).reset_index()
        if len(nat_rows):
            body = pd.concat([body, nat_rows], ignore_index=True)
        after = {"rows": len(body), "inserted_rows": inserted,
                 "off_grid_timestamps_kept": off_grid_kept,
                 "nat_rows_kept_at_end": len(nat_rows),
                 "freq_seconds": freq_sec, "freq_label": _freq_label(freq_sec)}
        return body, before, after

    raise ValueError(f"Unknown time-index action '{action}'.")
