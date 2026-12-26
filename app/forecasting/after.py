"""
After the model: corrections learned from the model's own recent errors.

Only errors VERIFIED before the forecast is made are read: a period's error is
known once the period has ended and its reading has arrived (period end +
arrival delay <= forecast time). The history is the model's own out-of-sample
forecasts on scored periods. The same functions run in the backtest and live.

Bias correction (one of), from the verified periods of the last `days` days:
  ratio        forecast x the median of the daily actual/forecast ratios. A day
               counts with at least DAY_MIN_PERIODS periods and a forecast above
               DAY_MIN_SHARE of capacity on average; a ratio outside
               EVENT_RATIO is an outage or a cut-back, not a bias, and is left
               out; the factor is capped to RATIO_CAP; at least RATIO_MIN_DAYS
               days. For series that are never negative (output, demand).
  offset       forecast + the mean error (actual - forecast).
  slot_offset  the offset, plus SLOT_SHRINK of each SLOT_HOURS-hour slot's own
               departure from it (a time-of-day pattern, damped).
Fewer than MIN_ERRORS verified periods: no correction.

Ranges (P10 / P90): quantile models of the same spec, shifted by how far
their recent misses went: over the last RANGE_DAYS days, P10 moves so that
RANGE_Q of the actuals fell below it, P90 likewise above. P10 <= forecast <= P90.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .description import Description

METHODS = ("ratio", "offset", "slot_offset")
MIN_ERRORS = 20
DAY_MIN_PERIODS, DAY_MIN_SHARE = 8, 0.05
EVENT_RATIO, RATIO_CAP, RATIO_MIN_DAYS = (0.6, 1.6), (0.7, 1.3), 4
SLOT_HOURS, SLOT_SHRINK = 3, 0.5
RANGE_DAYS, RANGE_Q = 30, 0.10


class History:
    """Verified past forecasts: block start, actual and forecast columns,
    sorted by block. `rows(T, days)` gives those whose reading had arrived by
    T (block end + delay <= T) from the last `days` days."""

    def __init__(self, block, y, cols: dict, d: Description, keep=None):
        block = pd.DatetimeIndex(block)
        ok = np.isfinite(np.asarray(y, float))
        for v in cols.values():
            ok &= np.isfinite(np.asarray(v, float))
        if keep is not None:
            ok &= np.asarray(keep, bool)
        order = np.argsort(block.as_unit("ns").asi8[ok], kind="stable")
        self.block = block[ok][order]
        self.y = np.asarray(y, float)[ok][order]
        self.cols = {k: np.asarray(v, float)[ok][order] for k, v in cols.items()}
        self.lag = d.period + d.arrival_delay
        self.ns = self.block.as_unit("ns").asi8          # pandas 3 stores microseconds

    def rows(self, t, days: float) -> slice:
        t = pd.Timestamp(t)
        hi = np.searchsorted(self.ns, (t - self.lag).value, side="right")
        lo = np.searchsorted(self.ns, (t - pd.Timedelta(days=days)).value, side="left")
        return slice(lo, max(lo, hi))


def _capacity(d: Description, hist: History) -> float:
    if d.bound_max:
        return float(d.bound_max)
    return float(np.nanmax(hist.y)) if len(hist.y) else 1.0


def correction(hist: History, t, method: str, days: float, cap: float):
    """('ratio', factor) | ('offset', value) | ('slot_offset', value, {slot: extra}) | None."""
    s = hist.rows(t, days)
    y, p = hist.y[s], hist.cols["p"][s]
    if len(y) < MIN_ERRORS:
        return None
    if method == "offset":
        return ("offset", float(np.mean(y - p)))
    if method == "slot_offset":
        e = y - p
        slot = hist.block[s].hour // SLOT_HOURS
        mean = float(e.mean())
        extra = {}
        for sl in np.unique(slot):
            m = slot == sl
            if m.sum() >= MIN_ERRORS:
                extra[int(sl)] = SLOT_SHRINK * (float(e[m].mean()) - mean)
        return ("slot_offset", mean, extra)
    if method == "ratio":
        day = hist.block[s].normalize()
        g = pd.DataFrame({"y": y, "p": p, "day": day}).groupby("day")
        dd = pd.DataFrame({"y": g["y"].sum(), "p": g["p"].sum(), "n": g.size()})
        dd = dd[(dd.n >= DAY_MIN_PERIODS) & (dd.p > DAY_MIN_SHARE * cap * dd.n)]
        r = dd.y / dd.p
        r = r[(r > EVENT_RATIO[0]) & (r < EVENT_RATIO[1])]
        if len(r) < RATIO_MIN_DAYS:
            return None
        return ("ratio", float(np.clip(r.median(), *RATIO_CAP)))
    raise ValueError(f"Unknown bias correction '{method}'. Use one of {METHODS}.")


def apply(p, c, blocks=None):
    p = np.asarray(p, float)
    if c is None:
        return p
    if c[0] == "ratio":
        return p * c[1]
    if c[0] == "offset":
        return p + c[1]
    slot = pd.DatetimeIndex(blocks).hour // SLOT_HOURS
    return p + c[1] + np.array([c[2].get(int(x), 0.0) for x in slot])


def bias_corrected(issue, block, p, hist: History, d: Description, method: str, days: float,
                   cap: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(corrected forecast, factor or offset used; NaN = none) for each row,
    the correction computed once per forecast time from what was verified then."""
    issue, block = pd.DatetimeIndex(issue), pd.DatetimeIndex(block)
    p = np.asarray(p, float)
    cap = _capacity(d, hist) if cap is None else cap
    out, used = p.copy(), np.full(len(p), np.nan)
    for t in pd.unique(issue[np.isfinite(p)]):
        rows = np.flatnonzero((issue == t) & np.isfinite(p))
        c = correction(hist, t, method, days, cap)
        if c is not None:
            out[rows] = apply(p[rows], c, block[rows])
            used[rows] = c[1]
    return out, used


def calibrated_ranges(issue, q10, q90, point, hist: History, days: float = RANGE_DAYS):
    """(P10, P90): the quantile forecasts shifted by their own recent misses.
    `hist` must hold columns lo, hi (the raw quantile forecasts)."""
    issue = pd.DatetimeIndex(issue)
    lo, hi = np.asarray(q10, float).copy(), np.asarray(q90, float).copy()
    point = np.asarray(point, float)
    for t in pd.unique(issue[np.isfinite(point)]):
        rows = issue == t
        s = hist.rows(t, days)
        if s.stop - s.start < MIN_ERRORS:
            continue
        y = hist.y[s]
        lo[rows] -= float(np.quantile(hist.cols["lo"][s] - y, 1 - RANGE_Q))
        hi[rows] += float(np.quantile(y - hist.cols["hi"][s], 1 - RANGE_Q))
    lo = np.minimum(np.where(np.isfinite(lo), lo, point), point)
    hi = np.maximum(np.where(np.isfinite(hi), hi, point), point)
    return lo, hi


def range_scores(y, p10, p90) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, p10, p90))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return {"n": 0}
    return {"n": int(ok.sum()), "below_p10": float((y[ok] < lo[ok]).mean()),
            "above_p90": float((y[ok] > hi[ok]).mean()), "mean_width": float(np.mean(hi[ok] - lo[ok]))}


def breakdown(t: pd.DataFrame, names: list[str]) -> dict:
    """MAE of each named forecast column of `t` (columns target, k, fold; index
    of period starts) by test window, lead, hour of day and month."""
    out = {}
    blk = pd.DatetimeIndex(t.index)
    keys = {"window": t["fold"].to_numpy() + 1, "lead": t["k"].to_numpy() + 1, "hour": blk.hour.to_numpy(),
            "month": blk.to_period("M").astype(str).to_numpy()}
    for kname, kv in keys.items():
        rows = []
        for val in sorted(pd.unique(kv)):
            g = t[kv == val]
            row = {kname: (int(val) if isinstance(val, (np.integer, int)) else str(val)), "n": int(len(g))}
            for n in names:
                row[n] = round(float(np.mean(np.abs(g[n] - g["target"]))), 4)
            rows.append(row)
        out[kname] = rows
    return out
