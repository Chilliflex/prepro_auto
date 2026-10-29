"""
Scoring a zero-shot forecast against the baselines it has to beat.

skill = 1 − error_model / error_baseline, the same formula, in the same words,
as app.ml.forecast.baseline_holdout_scores — a TimesFM skill of +12% and a
Step-7 skill of +12% mean the same thing. Negative skill is reported as
negative: at short lead times on wind, persistence is hard to beat, and the
number has to be allowed to say so.
"""

from __future__ import annotations

import math

import numpy as np

SKILL_NOTE = ("skill = 1 − error_model/error_baseline; positive means the "
              "forecast beats this baseline, 0 means it matches it")
COVERAGE_NOMINAL = 0.8   # the q10–q90 band


def persistence_forecast(values: np.ndarray, origin: int, horizon: int) -> np.ndarray:
    """The last observed value before the origin, held flat."""
    last = np.nan
    i = origin - 1
    while i >= 0:
        if np.isfinite(values[i]):
            last = float(values[i])
            break
        i -= 1
    return np.full(horizon, last, dtype=float)


def season_length(step_seconds: float, period_seconds: float = 86_400.0) -> int | None:
    """Steps per day, or None when a day is not a whole number of steps."""
    if not step_seconds or step_seconds <= 0:
        return None
    m = period_seconds / step_seconds
    return int(round(m)) if abs(m - round(m)) < 1e-9 and m >= 1 else None


def seasonal_naive_forecast(values: np.ndarray, origin: int, horizon: int,
                            m: int) -> np.ndarray:
    """ŷ(t+h) = y(t+h − m·⌈h/m⌉): the value one (or more) whole seasons back,
    so it never reaches past the origin."""
    out = np.full(horizon, np.nan, dtype=float)
    for h in range(1, horizon + 1):
        src = origin - 1 + h - m * math.ceil(h / m)
        if 0 <= src < origin:
            out[h - 1] = values[src]
    return out


def errors(actual: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    """MAE / RMSE over the scored points only, plus how many that was."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    ok = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return {"mae": None, "rmse": None, "n": 0}
    e = a[ok] - p[ok]
    return {"mae": round(float(np.mean(np.abs(e))), 6),
            "rmse": round(float(np.sqrt(np.mean(e ** 2))), 6),
            "n": n}


def skill(model: dict, baseline: dict) -> dict:
    out = {}
    for m in ("mae", "rmse"):
        a, b = model.get(m), baseline.get(m)
        out[m] = round(1.0 - a / b, 4) if (a is not None and b) else None
    return out


def errors_by_lead(actual: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> list[dict]:
    """actual/pred/mask are (windows, horizon); one MAE per lead time."""
    rows = []
    for h in range(actual.shape[1]):
        e = errors(actual[:, h], pred[:, h], mask[:, h])
        rows.append({"lead": h + 1, "mae": e["mae"], "n": e["n"]})
    return rows


def coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray,
             mask: np.ndarray) -> dict:
    """Share of scored actuals inside [lo, hi] — measured, next to the
    nominal share the band claims."""
    a = np.asarray(actual, dtype=float)
    ok = (np.asarray(mask, dtype=bool) & np.isfinite(a)
          & np.isfinite(lo) & np.isfinite(hi))
    n = int(ok.sum())
    if n == 0:
        return {"nominal": COVERAGE_NOMINAL, "measured": None, "n": 0}
    inside = (a[ok] >= np.asarray(lo)[ok]) & (a[ok] <= np.asarray(hi)[ok])
    return {"nominal": COVERAGE_NOMINAL,
            "measured": round(float(inside.mean()), 4), "n": n}
