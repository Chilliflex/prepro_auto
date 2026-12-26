"""
Quality control: flag, never edit.

A reading is never changed or deleted. Each rule adds a flag column, and two
cleaned copies are built from the flags:

  clean_target  the value to learn from and score against. Its flags may use
                hindsight (a block is judged by the whole run it belongs to).
  clean_input   what a run may read as an input. Its flags only look
                backwards: a run at 10:00 cannot know that the 09:30 zero is
                the start of a four-hour outage.

Rules (each one is a dict; `scope` says which copy it removes values from:
"both", "target", "input" or "off"):

  {"rule": "missing"}
        no value for the period. Always applied.
  {"rule": "frozen", "run": 4, "ignore_below": 0.0}
        `run` or more identical values in a row. Values with |v| at or below
        `ignore_below` are not counted (a placeholder has its own rule).
        target: the whole run is flagged. input: only from the `run`-th value on.
  {"rule": "placeholder", "value": 0.0, "run": 4}
        an exact `value` standing for "no data yet".
        target: runs of `run` or more. input: every occurrence.
  {"rule": "bounds", "tolerance": 0.02}
        above bound_max * (1 + tolerance): impossible, flagged.
        Values just outside [bound_min, bound_max] are clipped and kept.

Domain modules can add to this (solar does):
  active         boolean Series: where the placeholder rule applies (daylight)
  active_frozen  boolean Series: where the frozen rule applies (not at night)
  extra          {name: boolean Series}: more flags, removed from both copies
  force          Series: a value to use in the cleaned copies wherever it is
                 not NaN and the period is not flagged (night = 0)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .description import Description

SCOPES = ("both", "target", "input", "off")
RULES = ("missing", "frozen", "placeholder", "bounds")

DEFAULT_FROZEN_RUN = 4
DEFAULT_PLACEHOLDER_RUN = 4
DEFAULT_BOUND_TOLERANCE = 0.02
# Readings are compared after rounding to this many decimals, so float noise in
# the last digits does not hide a frozen feed.
_ROUND = 3


# ── grid ─────────────────────────────────────────────────────────────────────
def to_grid(times, values, d: Description, end=None) -> pd.DataFrame:
    """Readings onto the regular period grid, in model units.

    Off-grid stamps are floored to the period, `shift` moves each value onto
    the period it describes, and when two readings land on one period the
    later one wins. The grid starts at midnight of the first day so that
    "periods per day" arithmetic holds from the first row.
    """
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times).to_numpy()))
    if t.tz is not None:
        t = t.tz_localize(None)
    v = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").to_numpy(dtype=float)
    ok = ~pd.isna(t) & np.isfinite(v)
    s = pd.Series(v[ok] * float(d.unit_factor), index=t[ok]).sort_index(kind="stable")
    if s.empty:
        return pd.DataFrame({"value": pd.Series(dtype=float)})
    s.index = s.index.floor(d.period) + d.shift
    s = s[~s.index.duplicated(keep="last")]
    grid = pd.date_range(s.index.min().floor("D"),
                         pd.Timestamp(end) if end is not None else s.index.max(),
                         freq=d.period)
    return pd.DataFrame({"value": s.reindex(grid)})


# ── flags ────────────────────────────────────────────────────────────────────
def run_length(x: pd.Series, backward_only: bool) -> pd.Series:
    """Length of the run of equal consecutive values each point belongs to.
    backward_only=True counts only the run up to and including the point, so
    the result at time t never depends on anything after t."""
    g = (x != x.shift()).cumsum()
    if backward_only:
        return x.groupby(g).cumcount() + 1
    return x.groupby(g).transform("size")


def default_rules(d: Description) -> list[dict]:
    """The rule set before any person has reviewed it."""
    ignore = 0.005 * d.bound_max if d.bound_max else 0.0
    rules = [{"rule": "missing", "scope": "both"},
             {"rule": "frozen", "run": DEFAULT_FROZEN_RUN, "ignore_below": ignore,
              "scope": "both"}]
    if d.bound_max is not None:
        rules.append({"rule": "bounds", "tolerance": DEFAULT_BOUND_TOLERANCE,
                      "scope": "both"})
    return rules


def _rule(rules: list[dict], name: str) -> dict | None:
    for r in rules or []:
        if r.get("rule") == name and r.get("scope", "both") != "off":
            return r
    return None


def _applies(rule: dict | None, mode: str) -> bool:
    return rule is not None and rule.get("scope", "both") in ("both", mode)


def quality_flags(grid: pd.DataFrame, d: Description, rules: list[dict],
                  active: pd.Series | None = None, active_frozen: pd.Series | None = None,
                  extra: dict | None = None, force: pd.Series | None = None) -> pd.DataFrame:
    """Add flag columns, `clean_target`, `clean_input` and `usable` to a
    gridded frame (column `value`). The input frame is not modified."""
    v = grid["value"]
    out = grid.copy()
    mask = lambda m: (pd.Series(True, index=grid.index) if m is None
                      else m.reindex(grid.index).fillna(False).astype(bool))
    act = mask(active)
    act_fz = act if active_frozen is None else mask(active_frozen)

    out["missing"] = v.isna()

    bounds = _rule(rules, "bounds")
    out["out_of_bounds"] = False
    if bounds is not None and d.bound_max is not None:
        out["out_of_bounds"] = v > (1.0 + float(bounds.get("tolerance", DEFAULT_BOUND_TOLERANCE))) * d.bound_max
    lo = -np.inf if d.bound_min is None else d.bound_min
    hi = np.inf if d.bound_max is None else d.bound_max
    out["clipped"] = (v < lo) | (v > hi)          # informative: the value is clipped, not dropped

    frozen = _rule(rules, "frozen")
    place = _rule(rules, "placeholder")
    for mode in ("target", "input"):
        back = mode == "input"
        fz = pd.Series(False, index=grid.index)
        if frozen is not None:
            nz = v.round(_ROUND).where(v.abs() > float(frozen.get("ignore_below", 0.0)))
            if place is not None:                 # a placeholder is not a frozen value
                nz = nz.where(v != float(place.get("value", 0.0)))
            fz = (run_length(nz.fillna(-1e9), back) >= int(frozen.get("run", DEFAULT_FROZEN_RUN))) \
                & nz.notna() & act_fz
        ph = pd.Series(False, index=grid.index)
        if place is not None:
            hit = (v == float(place.get("value", 0.0)))
            if back:
                ph = hit & act                    # live: any exact hit may be a placeholder
            else:
                ph = hit & act & (run_length(hit.astype(int), False)
                                  >= int(place.get("run", DEFAULT_PLACEHOLDER_RUN)))
        out[f"frozen_{mode}"] = fz
        out[f"placeholder_{mode}"] = ph

    for name, flag in (extra or {}).items():
        out[name] = mask(flag)
    for mode in ("target", "input"):
        bad = out["missing"].copy()
        if _applies(frozen, mode):
            bad |= out[f"frozen_{mode}"]
        if _applies(place, mode):
            bad |= out[f"placeholder_{mode}"]
        if _applies(bounds, mode):
            bad |= out["out_of_bounds"]
        for name in (extra or {}):
            bad |= out[name]
        clean = v.clip(lo, hi).where(~bad)
        if force is not None:
            f = force.reindex(grid.index)
            clean = clean.where(~(f.notna() & ~bad), f)
        out[f"clean_{mode}"] = clean
    out["usable"] = out["clean_target"].notna()
    return out


def clean_series(times, values, d: Description, rules: list[dict],
                 end=None, active: pd.Series | None = None) -> pd.DataFrame:
    """Raw readings -> gridded, flagged frame. Training and live call this."""
    return quality_flags(to_grid(times, values, d, end), d, rules, active)


# ── measurements behind the quality cards ────────────────────────────────────
def _runs(mask: pd.Series) -> list[tuple[int, int]]:
    """(start position, length) of every run of True."""
    m = mask.to_numpy(dtype=bool)
    if not m.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], m.view(np.int8), [0]])))
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]


def frozen_profile(grid: pd.DataFrame, ignore_below: float = 0.0,
                   placeholder: float | None = None, max_run: int = 12) -> dict:
    """How many periods a frozen rule would flag at each run length N, and how
    cleanly the lengths separate. A real, moving signal repeats a value by
    chance for 2 or 3 periods; a frozen feed repeats it for many."""
    v = grid["value"]
    nz = v.round(_ROUND).where(v.abs() > ignore_below)
    if placeholder is not None:
        nz = nz.where(v != placeholder)
    rl = run_length(nz.fillna(-1e9), False).where(nz.notna(), 0)
    g = (nz.fillna(-1e9) != nz.fillna(-1e9).shift()).cumsum()
    per_run = rl[nz.notna()].groupby(g[nz.notna()]).first()
    counts = per_run.value_counts().sort_index()
    by_n = {int(n): int(per_run[per_run >= n].sum()) for n in range(2, max_run + 1)}
    return {"n_valid": int(nz.notna().sum()),
            "run_length_counts": {int(k): int(c) for k, c in counts.items() if k >= 2},
            "periods_flagged_at": by_n,
            "longest_run": int(per_run.max()) if len(per_run) else 0}


def placeholder_profile(grid: pd.DataFrame, top: int = 3) -> list[dict]:
    """Exact values that repeat in long runs: candidates for a "no data yet"
    placeholder. Each entry says how often the value occurs, how much of that
    is inside runs of DEFAULT_PLACEHOLDER_RUN or more, and how close the
    nearest other readings come to it (a real calm reads near the value, a
    placeholder is exactly it)."""
    v = grid["value"]
    n = int(v.notna().sum())
    if n == 0:
        return []
    vc = v.round(_ROUND).value_counts()
    out = []
    for val, cnt in vc.head(top).items():
        hit = v.round(_ROUND) == val
        rl = run_length(hit.astype(int), False).where(hit, 0)
        in_runs = int((rl >= DEFAULT_PLACEHOLDER_RUN).sum())
        runs = _runs(hit)
        out.append({
            "value": float(val), "count": int(cnt), "share": round(cnt / n, 4),
            "in_long_runs": in_runs,
            "share_in_long_runs": round(in_runs / cnt, 4) if cnt else 0.0,
            "n_runs": len(runs),
            "longest_run": max((length for _, length in runs), default=0),
            "exact": bool((v[hit] == val).all()),
        })
    return out


def flag_summary(q: pd.DataFrame) -> dict:
    """Counts the cards and the quality report cite."""
    n = len(q)
    cols = ["missing", "out_of_bounds", "clipped", "frozen_target", "frozen_input",
            "placeholder_target", "placeholder_input", "night", "curtailed", "dead"]
    out = {c: int(q[c].sum()) for c in cols if c in q}
    out["periods"] = n
    out["usable_target"] = int(q["clean_target"].notna().sum())
    out["usable_input"] = int(q["clean_input"].notna().sum())
    out["usable_share"] = round(out["usable_target"] / n, 4) if n else 0.0
    return out


def example_windows(q: pd.DataFrame, mask: pd.Series, context: int = 2,
                    max_windows: int = 3, max_rows: int = 12) -> list[dict]:
    """Real rows around the first flagged runs: the run itself plus `context`
    periods before and after, so a reviewer sees what the rule reacts to."""
    out = []
    for start, length in _runs(mask.fillna(False))[:max_windows]:
        a, b = max(0, start - context), min(len(q), start + length + context)
        rows = list(range(a, b))
        if len(rows) > max_rows:                  # long run: its head and its tail
            half = max_rows // 2
            rows = rows[:half] + rows[-half:]
        out.append({"start": q.index[start].isoformat(), "length": int(length),
                    "positions": rows})
    return out
