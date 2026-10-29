"""
Time-aware cleaning: gap-structured missing values and context-aware outliers.

Analysis and execution live in the same module and share the same helpers, so
the numbers a DecisionCard cites are produced by the code that later repairs
the data (the same preview == run rule the time-index stage follows).

Missing values (time series):
  A gap's LENGTH decides its treatment — short sensor dropouts are safely
  bridged from neighbours in time, long outages are real absence and filling
  them would invent data. The apply actions therefore fill ONLY runs up to
  `run_limit` consecutive missing steps and leave longer runs NaN, and every
  filled cell is flagged in a `{col}__was_imputed` shadow column.

Outliers (time series):
  Hampel filter — a value is compared against its rolling-window median and
  MAD, not against the whole column, so a legitimate daily peak is not an
  "outlier" just because night values dominate the global distribution.
  Flagged values are REPLACED with the local median (never dropped: dropping a
  row breaks the time grid) and flagged in `{col}__was_replaced`.
  Stuck sensors — runs of an identical value far longer than the column's
  natural repeat length; masked to NaN and flagged in `{col}__was_masked`
  (they are invalid readings, not values to smooth over).

Fixed rules are constants below, each with its reason; everything else is
computed from the series at hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.preprocessing.time_index import _parse_datetime

# A "short" gap: up to this many consecutive missing steps may be bridged from
# neighbours. 4 steps = 1 hour at 15-min data. This is the stated default the
# cards use; the human can change run_limit on any card before executing.
SHORT_RUN = 4

# Hampel window: at least 25 points — a rolling MAD estimated from fewer is so
# noisy it flags ordinary values — aiming for ~2 hours of context when the
# frequency is fine enough to give more than 25 points in 2 h; capped at 97
# and forced odd (a centered window needs a middle). Irregular series (no
# detected frequency) use the 25-point floor.
_HAMPEL_TARGET_SECONDS = 7200
_HAMPEL_MIN_W, _HAMPEL_MAX_W, _HAMPEL_FALLBACK_W = 25, 97, 25

# Classic Hampel threshold: |x - local median| > K * 1.4826 * MAD.
# K=3 is the standard choice (≈3 sigma if the local noise were normal).
HAMPEL_K = 3.0

# Stuck-sensor threshold: a run of one identical value at least
# max(5, 5 × median natural run length) long. A continuous sensor's median
# run is 1 (exact repeats are rare), so ≥5 identical readings is suspicious;
# a column that naturally repeats (integer states) scales its threshold up.
_STUCK_MIN, _STUCK_FACTOR = 5, 5

TS_CLEAN_ACTIONS = {
    "ts_ffill", "ts_interpolate_time", "ts_flag_missing",
    "ts_hampel_replace", "ts_mask_stuck",
}


# ── shared helpers (analysis AND apply use these) ────────────────────────────
def _missing_run_lengths(isna: pd.Series) -> pd.Series:
    """Length of the missing-run each cell belongs to (0 where present)."""
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("size")
    return run_len.where(isna, 0)


def _fillable_mask(s: pd.Series, run_limit: int) -> pd.Series:
    """Cells that are missing AND inside a run of ≤ run_limit steps."""
    isna = s.isna()
    return isna & (_missing_run_lengths(isna) <= int(run_limit))


def hampel_window(freq_seconds: float | None) -> int:
    """Window size (steps) from the detected frequency; see the rule above."""
    if not freq_seconds or freq_seconds <= 0:
        w = _HAMPEL_FALLBACK_W
    else:
        w = int(round(_HAMPEL_TARGET_SECONDS / freq_seconds))
        w = max(_HAMPEL_MIN_W, min(_HAMPEL_MAX_W, w))
    return w if w % 2 == 1 else w + 1


def _true_window_mad(a: np.ndarray) -> float:
    """MAD of one window around ITS OWN median: median(|w − median(w)|)."""
    m = np.nanmedian(a)
    return float(np.nanmedian(np.abs(a - m)))


def _hampel_scores(s: pd.Series, window: int):
    """(local_median, score) — score = |x−med| / (1.4826·windowed MAD).

    The MAD must be the TRUE windowed MAD (median of |window − window
    median| per window). The cheaper 'rolling median of per-point
    deviations' collapses to ~0 on monotone segments — the centered window
    median IS a data point there, so per-point deviations are exactly zero —
    and a near-zero denominator flags ordinary values with absurd scores.
    The global MAD fills in where a window is constant (its MAD is 0 —
    e.g. inside a stuck run)."""
    x = pd.to_numeric(s, errors="coerce")
    mp = max(3, window // 4)
    med = x.rolling(window, center=True, min_periods=mp).median()
    abs_dev = (x - med).abs()
    mad = x.rolling(window, center=True, min_periods=mp).apply(
        _true_window_mad, raw=True)
    global_mad = float((x - x.median()).abs().median() or 0.0)
    denom = 1.4826 * mad.where(mad > 0, global_mad)
    score = abs_dev / denom.replace(0, np.nan)
    return med, score


def hampel_flags(s: pd.Series, window: int, k: float = HAMPEL_K):
    """Boolean mask of Hampel-flagged cells plus the replacement medians."""
    med, score = _hampel_scores(s, window)
    mask = (score > k) & med.notna()
    return mask, med, score


def _value_runs(s: pd.Series):
    """(run_id, run_len) over consecutive EQUAL non-null values."""
    same = s.eq(s.shift()) & s.notna() & s.shift().notna()
    run_id = (~same).cumsum()
    run_len = s.groupby(run_id).transform("size").where(s.notna(), 0)
    return run_id, run_len


def stuck_threshold(s: pd.Series) -> int:
    """max(5, 5 × median natural run length) — see the rule above.

    The median is over RUNS (one entry per run), not over cells: a per-cell
    median lets one long frozen run dominate its own detection threshold."""
    rid, run_len = _value_runs(s)
    valid = s.notna()
    per_run = run_len[valid].groupby(rid[valid]).first()
    med_run = float(per_run.median()) if len(per_run) else 1.0
    return max(_STUCK_MIN, int(_STUCK_FACTOR * max(med_run, 1.0)))


def stuck_report(s: pd.Series, threshold: int | None = None) -> dict:
    """Runs of one identical value ≥ threshold steps, grouped by value.
    The column's modal value is reported separately: long runs of the most
    common value are often a legitimate state (night zeros, 'off'), so the
    caller treats them as review-not-repair."""
    thr = threshold if threshold is not None else stuck_threshold(s)
    run_id, run_len = _value_runs(s)
    mask = (run_len >= thr) & s.notna()
    out = {"threshold": thr, "n_cells": int(mask.sum()), "values": [],
           "mode_value": None, "mode_share": 0.0}
    vc = s.dropna().value_counts()
    if len(vc):
        out["mode_value"] = vc.index[0]
        out["mode_share"] = round(float(vc.iloc[0] / vc.sum()), 4)
    if not mask.any():
        return out
    flagged = pd.DataFrame({"v": s[mask], "rid": run_id[mask]})
    per_val = (flagged.groupby("v", sort=False)
               .agg(n_cells=("rid", "size"), n_runs=("rid", "nunique")))
    longest = flagged.groupby(["v", "rid"]).size().groupby("v").max()
    for v, row in per_val.sort_values("n_cells", ascending=False).head(3).iterrows():
        out["values"].append({
            "value": v if isinstance(v, str) else float(v),
            "n_cells": int(row["n_cells"]),
            "n_runs": int(row["n_runs"]),
            "longest_run": int(longest[v]),
            "is_mode": bool(out["mode_value"] is not None and v == out["mode_value"]),
        })
    return out


# ── analysis: gap structure of one column ────────────────────────────────────
def gap_profile(s: pd.Series, run_limit: int = SHORT_RUN) -> dict:
    """Missing-value structure of a series IN TIME ORDER."""
    isna = s.isna()
    n = len(s)
    n_missing = int(isna.sum())
    if n_missing == 0 or n == 0:
        return {"n_missing": 0, "missing_rate": 0.0, "n_runs": 0, "max_run": 0,
                "median_run": 0, "share_short": 1.0, "autocorr1": None,
                "run_limit": run_limit}
    run_len = _missing_run_lengths(isna)
    runs = run_len[isna].groupby((isna != isna.shift()).cumsum()[isna]).first()
    short_cells = int((run_len[isna] <= run_limit).sum())
    obs = pd.to_numeric(s.dropna(), errors="coerce").dropna()
    try:
        ac = obs.autocorr(1) if len(obs) >= 10 else None
        autocorr1 = round(float(ac), 4) if ac is not None and pd.notna(ac) else None
    except Exception:  # noqa: BLE001 - autocorr is evidence, never a blocker
        autocorr1 = None
    return {
        "n_missing": n_missing,
        "missing_rate": round(n_missing / n, 4),
        "n_runs": int(len(runs)),
        "max_run": int(runs.max()),
        "median_run": int(runs.median()),
        "share_short": round(short_cells / n_missing, 4),
        "autocorr1": autocorr1,
        "run_limit": run_limit,
    }


# ── apply (executor) ─────────────────────────────────────────────────────────
def _add_flag(df: pd.DataFrame, col: str, suffix: str, mask: pd.Series):
    """Create/extend a 0/1 shadow column marking `mask` cells."""
    name = f"{col}{suffix}"
    prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
    df[name] = (prev | mask.fillna(False)).astype(int)
    return df


def apply_ts_clean_action(df: pd.DataFrame, column: str | None, action: str,
                          params: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Same contract as apply_action: (df, before_stats, after_stats)."""
    params = params or {}
    col = column
    if col is None or col not in df.columns:
        raise ValueError(f"Column '{col}' not found in the dataset.")
    s = df[col]

    if action in ("ts_ffill", "ts_interpolate_time"):
        run_limit = int(params.get("run_limit", SHORT_RUN))
        before = {"n_missing": int(s.isna().sum())}
        fillable = _fillable_mask(s, run_limit)

        if action == "ts_ffill":
            filled = s.ffill()
        else:
            x = pd.to_numeric(s, errors="coerce")
            tcol = params.get("time_column")
            if tcol and tcol in df.columns:
                t, _tz = _parse_datetime(df[tcol], params.get("epoch_unit"))
                if t.notna().all() and t.is_unique:
                    filled = (pd.Series(x.to_numpy(), index=pd.DatetimeIndex(t))
                              .interpolate(method="time", limit_area="inside"))
                    filled = pd.Series(filled.to_numpy(), index=s.index)
                else:
                    # NaT or duplicate timestamps: positional interpolation is
                    # the honest fallback (disclosed in the after-stats).
                    filled = x.interpolate(method="linear", limit_area="inside")
                    params = {**params, "_fallback": "linear (time axis not usable)"}
            else:
                filled = x.interpolate(method="linear", limit_area="inside")

        out = s.where(~fillable, filled)
        actually_filled = fillable & out.notna()
        df = df.copy()
        df[col] = out
        df = _add_flag(df, col, "__was_imputed", actually_filled)
        after = {
            "n_missing": int(df[col].isna().sum()),
            "n_filled": int(actually_filled.sum()),
            "n_left_nan": int(df[col].isna().sum()),
            "run_limit": run_limit,
            "flag_column": f"{col}__was_imputed",
        }
        if params.get("_fallback"):
            after["note"] = f"interpolated positionally: {params['_fallback']}"
        return df, before, after

    if action == "ts_flag_missing":
        before = {"n_missing": int(s.isna().sum())}
        df = df.copy()
        df = _add_flag(df, col, "__was_missing", s.isna())
        after = {"n_missing": before["n_missing"], "n_filled": 0,
                 "flag_column": f"{col}__was_missing",
                 "note": "values left NaN on purpose — long outages are real absence"}
        return df, before, after

    if action == "ts_hampel_replace":
        window = int(params.get("window") or _HAMPEL_FALLBACK_W)
        k = float(params.get("k", HAMPEL_K))
        mask, med, score = hampel_flags(pd.to_numeric(s, errors="coerce"), window, k)
        before = {"n_flagged": int(mask.sum()), "window": window, "k": k}
        df = df.copy()
        df[col] = pd.to_numeric(s, errors="coerce").where(~mask, med)
        df = _add_flag(df, col, "__was_replaced", mask)
        after = {"n_replaced": int(mask.sum()),
                 "flag_column": f"{col}__was_replaced",
                 "note": "flagged values replaced with their rolling-window "
                         "median; no rows dropped (dropping breaks the grid)"}
        return df, before, after

    if action == "ts_mask_stuck":
        thr = int(params.get("min_run") or stuck_threshold(s))
        exclude = params.get("exclude_value", None)
        _rid, run_len = _value_runs(s)
        mask = (run_len >= thr) & s.notna()
        if exclude is not None:
            mask &= s.ne(exclude)
        before = {"n_stuck_cells": int(mask.sum()), "min_run": thr}
        df = df.copy()
        df[col] = s.where(~mask)
        df = _add_flag(df, col, "__was_masked", mask)
        after = {"n_masked": int(mask.sum()),
                 "flag_column": f"{col}__was_masked",
                 "note": "stuck runs set to NaN and flagged — they are invalid "
                         "readings, not values to smooth over"}
        if exclude is not None:
            after["excluded_value"] = exclude
        return df, before, after

    raise ValueError(f"Unknown time-series cleaning action '{action}'.")
