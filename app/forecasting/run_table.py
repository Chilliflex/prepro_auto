"""
The run table: one row per (forecast time, period), holding only what a run at
that time would have known.

For a run at time T:
  * readings: `clean_input` of the periods whose start is at or before
    T - arrival_delay. Nothing later is read, whatever the frame holds.
  * target:   `clean_target` of each forecast period (NaN where flagged).

`build_run_table` builds the rows for many run times at once; `inputs_for_issue`
is the same function called with one run time. Training and the live service
therefore share one implementation, and tests/test_fc_run_table.py replays past
run times through the live path and checks the rows are identical.

Columns (index = period start):
  issue, k, lead_min           the run, the period's index in it, its lead
  last_value, last_age_min     newest usable reading and its age at T
  recent_mean, recent_std      over the last RECENT periods up to the cut-off
  recent_change                newest reading minus the one RECENT periods earlier
  level_day                    mean of the last day up to the cut-off
  day_ago, week_ago            the reading one day / one week before the period,
                               only where that reading had arrived by T
  degraded                     "no_reading" when no usable reading existed
  target                       what happened (never an input)

With drivers (weather models), `attach_drivers` adds per model m:
  nwp_m_<column>               the module's values for the period, from the
                               newest run of m PUBLISHED by T (older runs are
                               the fall-back when a run is not archived)
  nwp_m_run_age_h              how old that run was at T
and extends `degraded` with "no_m" (no usable run) or "m_old_run".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .description import Description

RECENT = 4                      # periods in the "recent" window
INPUT_COLUMNS = ["last_value", "last_age_min", "recent_mean", "recent_std",
                 "recent_change", "level_day", "day_ago", "week_ago"]


def issue_times(start, end, d: Description) -> pd.DatetimeIndex:
    """Run times of the delivery schedule between start and end (inclusive)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    first = start.floor("D") + pd.Timedelta(seconds=d.schedule_offset_seconds)
    t = pd.date_range(first, end, freq=pd.Timedelta(seconds=d.schedule_every_seconds))
    return t[t >= start]


def _take(a: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """a[pos] with NaN wherever pos is outside the array."""
    out = np.full(pos.shape, np.nan)
    ok = (pos >= 0) & (pos < len(a))
    out[ok] = a[pos[ok]]
    return out


def build_run_table(readings: pd.DataFrame, d: Description, issues) -> pd.DataFrame:
    """Rows for every run time in `issues`.

    `readings` is the output of quality.quality_flags on the regular grid. It
    may hold the full history: this function cuts it at each run's own
    cut-off, so a later reading can never reach an earlier run.
    """
    issues = pd.DatetimeIndex(issues).as_unit("ns")
    H, per = int(d.horizon_steps), d.period
    if readings.empty or len(issues) == 0:
        return pd.DataFrame(columns=["issue", "k", "lead_min", *INPUT_COLUMNS,
                                     "degraded", "target"])
    t0 = pd.Timestamp(readings.index[0])
    per_ns = per.value
    ci = readings["clean_input"].to_numpy(dtype=float)
    ct = readings["clean_target"].to_numpy(dtype=float)
    n = len(ci)
    spd = d.steps_per_day

    # Statistics "as of position p": each uses rows up to and including p only.
    s = pd.Series(ci)
    idx = np.where(np.isfinite(ci), np.arange(n), -1)
    last_idx = np.maximum.accumulate(idx)                       # newest usable row <= p
    recent_mean = s.rolling(RECENT, min_periods=1).mean().to_numpy()
    recent_std = s.rolling(RECENT, min_periods=2).std().to_numpy()
    level_day = s.rolling(spd, min_periods=max(1, spd // 4)).mean().to_numpy()

    # Position of the last period each run may read: start <= T - arrival_delay.
    cut = np.floor((issues.asi8 - d.arrival_delay.value - t0.value) / per_ns).astype(np.int64)
    cut = np.minimum(cut, n - 1)                                # nothing beyond the data
    has = cut >= 0
    li = np.where(has, last_idx[np.clip(cut, 0, n - 1)], -1)
    last_value = np.where(li >= 0, ci[np.clip(li, 0, n - 1)], np.nan)
    last_time = t0.value + li.astype(np.int64) * per_ns
    last_age = np.where(li >= 0, (issues.asi8 - last_time) / 60e9, np.nan)
    r_mean = np.where(has, recent_mean[np.clip(cut, 0, n - 1)], np.nan)
    r_std = np.where(has, recent_std[np.clip(cut, 0, n - 1)], np.nan)
    r_change = _take(ci, cut) - _take(ci, cut - RECENT)
    lvl = np.where(has, level_day[np.clip(cut, 0, n - 1)], np.nan)

    # One row per (run, k).
    k = np.tile(np.arange(H), len(issues))
    rep = np.repeat(np.arange(len(issues)), H)
    issue_ns = issues.asi8[rep]
    block_ns = issue_ns + k * per_ns
    pos = ((block_ns - t0.value) // per_ns).astype(np.int64)
    cut_r = cut[rep]

    def lagged(steps: int) -> np.ndarray:
        p = pos - steps
        return np.where(p <= cut_r, _take(ci, p), np.nan)       # only if it had arrived

    X = pd.DataFrame({
        "issue": pd.DatetimeIndex(issue_ns),
        "k": k,
        "lead_min": k * (d.period_seconds / 60.0),
        "last_value": last_value[rep],
        "last_age_min": last_age[rep],
        "recent_mean": r_mean[rep],
        "recent_std": r_std[rep],
        "recent_change": r_change[rep],
        "level_day": lvl[rep],
        "day_ago": lagged(spd),
        "week_ago": lagged(7 * spd),
    }, index=pd.DatetimeIndex(block_ns, name="block"))
    X["degraded"] = np.where(np.isfinite(X["last_value"].to_numpy()), "", "no_reading")
    # known-ahead columns: the value for the forecast period itself, if it was
    # published by the forecast time (hours before the period start; None = always)
    for col, hours in (getattr(d, "known_ahead", None) or {}).items():
        name = f"ka_{col}"
        if name not in readings.columns:
            continue
        v = _take(readings[name].to_numpy(dtype=float), pos)
        if hours is not None:
            published = block_ns - int(float(hours) * 3600e9)
            v = np.where(published <= issue_ns, v, np.nan)
        X[name] = v
    if "train_ok" in readings.columns:      # whole days a person left out of TRAINING only
        tok = readings["train_ok"].to_numpy(dtype=float)
        X["train_ok"] = np.where(np.isnan(_take(tok, pos)), 1.0, _take(tok, pos))
    X["target"] = _take(ct, pos)
    return X


def attach_drivers(X: pd.DataFrame, drivers, readings: pd.DataFrame | None = None,
                   d: Description | None = None) -> pd.DataFrame:
    """Add each weather model's values for every row, from the newest run that
    was published by the row's forecast time. `drivers` is a drivers.DriverSet
    (None: X is returned unchanged). A module with inputs of its own (solar:
    the sun, the recent sky) adds them from `readings`, cut at each run's
    cut-off like every other reading."""
    if drivers is None or X.empty:
        return X
    if hasattr(drivers.module, "run_inputs") and readings is not None:
        X = drivers.module.run_inputs(X, readings, d, drivers.cfg)
    if not drivers.names:
        return X
    from .drivers import MAX_RUNS_BACK, run_for_issue, to_utc
    X = X.copy()
    issue = pd.DatetimeIndex(X["issue"]).as_unit("ns")
    uniq = pd.DatetimeIndex(issue.unique())
    row_issue = uniq.get_indexer(issue)                       # row -> position in uniq
    notes = [[] for _ in range(len(uniq))]
    issue_utc = to_utc(uniq, drivers.off)
    from .drivers import is_day_old
    for name in drivers.names:
        model = drivers.models[name]
        if is_day_old(model):
            # one continuous series: each value was issued N x 24 h before its hour and
            # published by every forecast time (checked when the source is chosen)
            t = drivers.day_old_table(name, X.index.min(), X.index.max())
            if t is None:
                for i in range(len(uniq)):
                    notes[i].append(f"no_{name}")
                X[f"nwp_{name}_run_age_h"] = np.nan
                continue
            vals = t.reindex(X.index)
            for c in t.columns:
                X[f"nwp_{name}_{c}"] = vals[c].to_numpy(dtype=float)
            have = vals.notna().any(axis=1).to_numpy()
            X[f"nwp_{name}_run_age_h"] = np.where(have, 24.0 * float(model["day"]), np.nan)
            none = pd.Series(have).groupby(row_issue).any().reindex(range(len(uniq)), fill_value=False)
            for i in np.flatnonzero(~none.to_numpy()):
                notes[i].append(f"no_{name}")
            continue
        run = np.full(len(uniq), np.datetime64("NaT"), dtype="datetime64[ns]")
        for back in range(MAX_RUNS_BACK + 1):                 # newest first, then the fall-backs
            open_ = np.isnat(run)
            if not open_.any():
                break
            cand = run_for_issue(model, uniq[open_], drivers.off, back)
            ok = np.array([drivers.table(name, r) is not None for r in cand])
            idx = np.flatnonzero(open_)[ok]
            run[idx] = cand[ok].to_numpy()
            if back:
                for i in idx:
                    notes[i].append(f"{name}_old_run")
        from .drivers import fill_model
        fm = fill_model(name, model)
        filled = np.zeros(len(uniq), dtype=bool)
        if fm is not None:
            # forecast times with no published run read the day-old values instead
            ft = drivers.day_old_table(name, X.index.min(), X.index.max(), model=fm)
            if ft is not None:
                need = np.isnat(run)[row_issue]
                if need.any():
                    have = ft.reindex(X.index[need]).notna().any(axis=1).to_numpy()
                    got = pd.Series(have).groupby(row_issue[need]).any()
                    filled[got.index[got.to_numpy()].to_numpy()] = True
        for i in np.flatnonzero(np.isnat(run)):
            notes[i].append(f"{name}_day_old" if filled[i] else f"no_{name}")
        age = (issue_utc.to_numpy() - run) / np.timedelta64(1, "h")
        age = np.where(np.isnat(run), np.where(filled, 24.0 * float((fm or {}).get("day", 1)), np.nan),
                       age.astype(float))
        X[f"nwp_{name}_run_age_h"] = age[row_issue]
        if fm is not None:
            X[f"nwp_{name}_day_old"] = filled[row_issue].astype(float)
        row_run = run[row_issue]
        cols = None
        for r in pd.unique(run[~np.isnat(run)]):
            t = drivers.table(name, r)
            if cols is None:
                cols = list(t.columns)
                for c in cols:
                    X[f"nwp_{name}_{c}"] = np.nan
            rows = np.flatnonzero(row_run == r)
            vals = t.reindex(X.index[rows])
            for c in cols:
                X.iloc[rows, X.columns.get_loc(f"nwp_{name}_{c}")] = vals[c].to_numpy(dtype=float)
        if fm is not None and filled.any():
            rows = np.flatnonzero(filled[row_issue])
            vals = ft.reindex(X.index[rows])
            for c in vals.columns:
                if f"nwp_{name}_{c}" not in X:
                    X[f"nwp_{name}_{c}"] = np.nan
                X.iloc[rows, X.columns.get_loc(f"nwp_{name}_{c}")] = vals[c].to_numpy(dtype=float)
    extra = np.array([",".join(n) for n in notes], dtype=object)[row_issue]
    base = X["degraded"].to_numpy(dtype=object)
    X["degraded"] = [",".join(x for x in (a, b) if x) for a, b in zip(base, extra)]
    # keep the target as the last column
    return X[[c for c in X.columns if c != "target"] + ["target"]]


def inputs_for_issue(issue, readings: pd.DataFrame, d: Description, drivers=None) -> pd.DataFrame:
    """The rows of one run (the live path). Same code as the training table."""
    return attach_drivers(build_run_table(readings, d, [pd.Timestamp(issue)]), drivers, readings, d)


def training_table(readings: pd.DataFrame, d: Description,
                   start=None, end=None, drivers=None) -> pd.DataFrame:
    """Every scheduled run whose whole horizon lies inside the data."""
    if readings.empty:
        return build_run_table(readings, d, [])
    first = pd.Timestamp(start) if start is not None else readings.index[0]
    last = pd.Timestamp(end) if end is not None else readings.index[-1]
    last_issue = min(last, readings.index[-1] - d.horizon + d.period)
    return attach_drivers(build_run_table(readings, d, issue_times(first, last_issue, d)),
                          drivers, readings, d)
