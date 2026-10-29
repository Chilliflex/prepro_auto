"""
Held-back windows for scoring a zero-shot forecaster.

Nothing is fit, so there is no training partition — but an unscored forecast
is a guess. The most recent N_WINDOWS stretches of H steps are held back; each
is forecast from a context that ENDS AT ITS OWN ORIGIN, so a window never sees
itself or anything after it. Earlier windows are part of the history for later
ones, exactly as they would be in operation.

Every function here is pure: arrays in, arrays out, no model, no database.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .port import MIN_CONTEXT

N_WINDOWS = 8          # held back when the history allows it
MIN_WINDOWS = 3        # below this the estimate is refused, not labelled thin

# Shadow columns the time-series cleaners write for cells they changed. Those
# cells stay in the model's context (they are the best available history) but
# are LEFT OUT of the scoring: a forecast should not be graded against a
# number the cleaner made up.
FLAG_SUFFIXES = ("__was_imputed", "__was_replaced", "__was_masked")


@dataclass(frozen=True)
class Window:
    k: int              # 1 = oldest held-back window, N = the most recent
    origin: int         # index of the first forecast step; context ends here
    start: int          # == origin
    end: int            # exclusive
    ctx_start: int      # context slice [ctx_start, origin)


def plan_windows(n_points: int, horizon: int, max_context: int,
                 n_windows: int = N_WINDOWS) -> tuple[list[Window], str | None]:
    """The held-back windows for a history of n_points, most recent last.

    Returns (windows, note). With fewer than MIN_WINDOWS possible it raises;
    between MIN_WINDOWS and n_windows it returns what fits and says so."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 step.")
    if max_context < MIN_CONTEXT:
        raise ValueError(f"max_context must be at least {MIN_CONTEXT}.")
    fit = (n_points - MIN_CONTEXT) // horizon
    note = None
    if fit < MIN_WINDOWS:
        need = MIN_WINDOWS * horizon + MIN_CONTEXT
        raise ValueError(
            f"Not enough history to score a {horizon}-step forecast: "
            f"{n_points} points, need at least {need} "
            f"({MIN_WINDOWS} windows × {horizon} + {MIN_CONTEXT} context).")
    use = min(n_windows, fit)
    if use < n_windows:
        note = (f"Only {use} of the usual {n_windows} windows fit in "
                f"{n_points} points — the estimate is thin.")
    windows = []
    for k in range(1, use + 1):
        origin = n_points - (use - k + 1) * horizon
        windows.append(Window(k=k, origin=origin, start=origin,
                              end=origin + horizon,
                              ctx_start=max(0, origin - max_context)))
    return windows, note


def context_for(values: np.ndarray, w: Window) -> np.ndarray:
    """The context a window is forecast from: strictly before its origin."""
    return np.asarray(values[w.ctx_start:w.origin], dtype=float)


def final_context(values: np.ndarray, max_context: int) -> np.ndarray:
    """The context for the forecast beyond the end of the data."""
    return np.asarray(values[max(0, len(values) - max_context):], dtype=float)


def gap_report(context: np.ndarray, step_seconds: float) -> dict:
    """What the model would silently interpolate: TimesFM fills NaN inside a
    context by straight lines without saying so, so the caller counts first."""
    isnan = ~np.isfinite(context)
    n = int(len(context))
    n_nan = int(isnan.sum())
    longest = 0
    run = 0
    for v in isnan:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return {
        "n_points": n,
        "n_missing": n_nan,
        "missing_share": round(n_nan / n, 4) if n else 0.0,
        "longest_gap_steps": int(longest),
        "longest_gap_seconds": float(longest * step_seconds),
    }


def scoring_mask(flags: pd.DataFrame | None, actual: np.ndarray,
                 start: int, end: int) -> np.ndarray:
    """True where a window point may be scored: the actual is a number and no
    cleaner flag marks it as filled, replaced or masked."""
    a = np.asarray(actual[start:end], dtype=float)
    keep = np.isfinite(a)
    if flags is not None and len(flags.columns):
        f = flags.iloc[start:end].to_numpy()
        keep &= ~(f.astype(float) > 0).any(axis=1)
    return keep


def flag_columns(df: pd.DataFrame, target: str) -> list[str]:
    return [c for c in df.columns
            if any(c == f"{target}{s}" for s in FLAG_SUFFIXES)]
