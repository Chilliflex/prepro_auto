"""
The validation design: walk-forward folds with a time embargo, and a hold-out.

  * A fold tests the window [a, b). Its model is trained on every run whose
    time is at or before a - embargo, so no training run's horizon reaches into
    the window. The training window expands from fold to fold.
  * The embargo is a length of TIME, never a number of rows: rows can be
    missing, time cannot. It is never shorter than the horizon.
  * Settings are tuned on the last `inner_days` of each training window (with
    the same embargo), never on a test window.
  * The hold-out starts at `holdout_start`; nothing before the final read may
    load it.
  * There is no random split. This module offers none.

  * A season check holds out a season the folds do not cover, with
    SEASON_BUFFER_DAYS removed on each side, and trains on the rest. All folds
    of a short history fall in a few months of one year; a change must not
    lose in the season they miss.

A plan is a plain dict so it can be stored with the job:
  {"edges": [iso, ...], "holdout_start": iso | None, "holdout_end": iso | None,
   "embargo_seconds": float, "inner_days": int, "unit": "month" | "days", "length": int,
   "season_checks": [{"name": str, "start": iso, "end": iso}]}
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .description import Description

INNER_DAYS = 21
MIN_FOLDS = 2
DEFAULT_FOLDS = 4
# Training history required before the first test window, in fold lengths.
MIN_HISTORY_FOLDS = 2.0
# A trailing partial month becomes the hold-out only if it has this many days.
MIN_HOLDOUT_DAYS = 7
# Days removed on each side of a held-out season.
SEASON_BUFFER_DAYS = 7
# A season is only worth checking with this share of clean targets in it.
MIN_SEASON_USABLE = 0.5


def embargo(d: Description, requested_seconds: float | None = None) -> pd.Timedelta:
    """The gap between training and a test window: at least the horizon."""
    want = pd.Timedelta(seconds=float(requested_seconds or 0))
    return max(want, d.horizon)


def folds(plan: dict) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """List of (last training run time, test start, test end)."""
    edges = [pd.Timestamp(e) for e in plan["edges"]]
    emb = pd.Timedelta(seconds=plan["embargo_seconds"])
    if plan.get("holdout_start"):
        if edges[-1] > pd.Timestamp(plan["holdout_start"]):
            raise ValueError("A fold reaches into the hold-out.")
    return [(a - emb, a, b) for a, b in zip(edges[:-1], edges[1:])]


def split(X: pd.DataFrame, fold, plan: dict, inner: bool = False):
    """Row masks (train, test) for a fold. X: period index, column `issue`.
    inner=True: the test part is the last inner_days of the training window."""
    train_end, a, b = fold
    emb = pd.Timedelta(seconds=plan["embargo_seconds"])
    if inner:
        a = train_end - pd.Timedelta(days=int(plan.get("inner_days", INNER_DAYS)))
        b, train_end = train_end, a - emb
    issue = X["issue"].to_numpy()
    train = issue <= np.datetime64(train_end)
    idx = X.index.to_numpy()
    test = (idx >= np.datetime64(a)) & (idx < np.datetime64(b)) & (issue >= np.datetime64(a - emb))
    return train, test


def scored(X: pd.DataFrame, d: Description) -> np.ndarray:
    """Rows that count in a score: delivered periods with a clean target. A
    module can mark periods as not active (solar: night, where the forecast is
    0 by physics and scoring it would only dilute the error)."""
    m = (X["k"].isin(d.delivered) & X["target"].notna()).to_numpy().copy()
    if "fc_active" in X.columns:
        m &= X["fc_active"].to_numpy(dtype=bool)
    return m


def fold_ids(X: pd.DataFrame, d: Description, plan: dict) -> np.ndarray:
    """Fold number of every scored test row, -1 elsewhere."""
    fid = np.full(len(X), -1)
    sc = scored(X, d)
    for f, fold in enumerate(folds(plan)):
        _, te = split(X, fold, plan)
        fid[te & sc] = f
    return fid


def before_holdout(X: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """The rows experiments may load: every period before the hold-out."""
    if not plan.get("holdout_start"):
        return X
    return X[X.index < pd.Timestamp(plan["holdout_start"])]


def season_split(X: pd.DataFrame, d: Description, window: dict):
    """Row masks (train, test) for a season check: test = periods inside the
    window; train = runs that do not touch the window or its buffers."""
    a, b = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
    buf = pd.Timedelta(days=SEASON_BUFFER_DAYS)
    issue = pd.DatetimeIndex(X["issue"])
    last_block = issue + d.horizon - d.period
    train = np.asarray((last_block < a - buf) | (issue >= b + buf))
    idx = X.index.to_numpy()
    test = (idx >= np.datetime64(a)) & (idx < np.datetime64(b)) & np.asarray(issue >= a - d.horizon)
    return train, test


def propose_season(readings: pd.DataFrame, d: Description, plan: dict) -> dict | None:
    """A season the folds do not cover: up to two whole calendar months of the
    training history, as far in the year from the test windows as the data
    allows. None when the history before the folds has no whole month with
    enough clean targets."""
    ct = readings["clean_target"]
    usable = ct.dropna()
    if usable.empty:
        return None
    edges = [pd.Timestamp(e) for e in plan["edges"]]
    first = usable.index[0] + pd.Timedelta(days=SEASON_BUFFER_DAYS)
    last = edges[0] - pd.Timedelta(days=SEASON_BUFFER_DAYS)
    centre = edges[0] + (edges[-1] - edges[0]) / 2
    months = []
    m = (first + pd.offsets.MonthBegin(0)).normalize()
    while m + pd.offsets.MonthBegin(1) <= last:
        nxt = m + pd.offsets.MonthBegin(1)
        w = ct[(ct.index >= m) & (ct.index < nxt)]
        share = float(w.notna().mean()) if len(w) else 0.0
        mid = m + (nxt - m) / 2
        gap = abs((mid.dayofyear - centre.dayofyear + 182) % 365 - 182)   # days apart in the year
        if share >= MIN_SEASON_USABLE:
            months.append({"start": m, "end": nxt, "share": share, "gap": gap})
        m = nxt
    if not months:
        return None
    best = max(months, key=lambda r: r["gap"])
    i = months.index(best)
    block = [best]
    for j in (i + 1, i - 1):                        # the neighbouring month, if it is whole too
        if 0 <= j < len(months) and (months[j]["start"] == best["end"]
                                     or months[j]["end"] == best["start"]):
            block.append(months[j])
            break
    a, b = min(r["start"] for r in block), max(r["end"] for r in block)
    w = ct[(ct.index >= a) & (ct.index < b)]
    left = usable[(usable.index < a - pd.Timedelta(days=SEASON_BUFFER_DAYS))
                  | (usable.index >= b + pd.Timedelta(days=SEASON_BUFFER_DAYS))]
    left = left[left.index < (pd.Timestamp(plan["holdout_start"]) if plan.get("holdout_start")
                              else edges[-1])]
    return {"name": f"{a:%b %Y}" + ("" if len(block) == 1 else f"–{(b - pd.Timedelta(days=1)):%b %Y}"),
            "start": a.isoformat(), "end": b.isoformat(),
            "periods": int(len(w)), "usable": int(w.notna().sum()),
            "usable_share": round(float(w.notna().mean()), 4),
            "days_from_test_windows": int(best["gap"]),
            "training_periods_left": int(len(left))}


def with_season(plan: dict, window: dict | None) -> dict:
    """The plan with its season check set (or cleared). The window must lie
    before the first test window."""
    out = {k: v for k, v in plan.items() if k != "season_checks"}
    if window:
        if pd.Timestamp(window["end"]) > pd.Timestamp(plan["edges"][0]):
            raise ValueError("A season check must end before the first test window.")
        out["season_checks"] = [{"name": window.get("name", "season"),
                                 "start": window["start"], "end": window["end"]}]
    return out


# ── proposing a plan ─────────────────────────────────────────────────────────
def _month_edges(end: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    e = [end]
    for _ in range(n):
        e.append((e[-1] - pd.Timedelta(days=1)).to_period("M").to_timestamp())
    return e[::-1]


def propose(readings: pd.DataFrame, d: Description, unit: str = "auto",
            length: int = 1, n_folds: int = DEFAULT_FOLDS,
            holdout: bool = True) -> dict:
    """A fold plan for this data, with the numbers a reviewer needs.

    unit "month": calendar months (the hold-out is the last month with data).
    unit "days":  windows of `length` days counted back from the end.
    unit "auto":  months when at least MIN_FOLDS monthly folds, a hold-out and
                  the training history fit; otherwise 14-, then 7-day windows.
    Raises ValueError when not even MIN_FOLDS folds fit.
    """
    usable = readings["clean_target"].dropna()
    if usable.empty:
        raise ValueError("No usable target values: nothing to split.")
    first, last = usable.index[0], usable.index[-1] + d.period
    if unit == "auto":
        for u, ln in (("month", 1), ("days", 14), ("days", 7)):
            try:
                return propose(readings, d, u, ln, n_folds, holdout)
            except ValueError:
                continue
        raise ValueError(
            f"The series is too short for {MIN_FOLDS} test windows plus "
            f"training history ({(last - first).days} days of usable data).")

    if unit == "month":
        end = last.to_period("M").to_timestamp()            # start of the last month with data
        if holdout:
            if (last - end) < pd.Timedelta(days=MIN_HOLDOUT_DAYS):
                end = (end - pd.Timedelta(days=1)).to_period("M").to_timestamp()
            hold_start, hold_end = end, last
        else:
            end = last.floor("D") if last == last.to_period("M").to_timestamp() else end
            hold_start = hold_end = None
        make = lambda n: _month_edges(end, n)
    elif unit == "days":
        step = pd.Timedelta(days=int(length))
        end = last.floor("D")
        if holdout:
            end, hold_start, hold_end = end - step, end - step, last
        else:
            hold_start = hold_end = None
        make = lambda n: [end - step * i for i in range(n, -1, -1)]
    else:
        raise ValueError("unit must be 'auto', 'month' or 'days'.")

    edges = None
    for n in range(int(n_folds), MIN_FOLDS - 1, -1):
        e = make(n)
        fold_len = (e[-1] - e[0]) / n
        if e[0] - first >= fold_len * MIN_HISTORY_FOLDS:
            edges = e
            break
    if edges is None:
        raise ValueError(
            f"Not enough history for {MIN_FOLDS} test windows of this length "
            f"with {MIN_HISTORY_FOLDS:g} window lengths of training before them.")

    emb = embargo(d)
    plan = {"edges": [e.isoformat() for e in edges],
            "holdout_start": hold_start.isoformat() if hold_start is not None else None,
            "holdout_end": hold_end.isoformat() if hold_end is not None else None,
            "embargo_seconds": emb.total_seconds(), "inner_days": INNER_DAYS,
            "unit": unit, "length": int(length)}
    plan["summary"] = summarise(readings, d, plan)
    return plan


def summarise(readings: pd.DataFrame, d: Description, plan: dict) -> list[dict]:
    """Per window: its dates, the periods in it and how many have a clean target."""
    ct = readings["clean_target"]
    first = ct.dropna().index[0]
    rows = []

    def row(name, a, b):
        w = ct[(ct.index >= a) & (ct.index < b)]
        rows.append({"window": name, "start": a.isoformat(), "end": b.isoformat(),
                     "periods": int(len(w)), "usable": int(w.notna().sum()),
                     "usable_share": round(float(w.notna().mean()), 4) if len(w) else 0.0})

    fl = folds(plan)
    row("training before fold 1", first, fl[0][0])
    for i, (_te, a, b) in enumerate(fl, 1):
        row(f"fold {i} test", a, b)
    if plan.get("holdout_start"):
        row("hold-out", pd.Timestamp(plan["holdout_start"]), pd.Timestamp(plan["holdout_end"]))
    return rows
