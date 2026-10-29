"""
Time-series feature engineering: lags, shifted rolling windows, calendar.

Everything here is leakage-safe BY CONSTRUCTION and the cards say so:

  * Lag k uses the value k steps in the past (shift(k), k >= 1).
  * Rolling windows are shifted by one step first — the window at time t sees
    rows up to t-1 and NEVER the current row, so a model trained on these
    features cannot peek at the value it predicts.
  * Calendar features are deterministic functions of the timestamp.

Lag suggestions are guided by partial autocorrelation (PACF) when statsmodels
is installed (`pip install prepro-auto[timeseries]`), and by plain
autocorrelation (ACF) otherwise — the card names which method produced its
numbers. PACF is preferred because it isolates each lag's DIRECT contribution
(ACF at lag 2 is inflated by lag 1's effect); the ACF fallback is still honest
evidence, just less sharp, and the difference is stated on the card.

Fixed rules are constants below, each with its reason; the actual lag/window
suggestions are computed from the series and the detected frequency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Always-considered short lags: the last few steps carry most of the signal in
# almost any sensor series. Longer candidates (daily/weekly) are added from
# the detected frequency, never hardcoded.
_SHORT_LAGS = [1, 2, 3, 4]

# A lag/period candidate must fit this many times into the data to be
# assessable at all (2 occurrences can't establish a repeating pattern).
_MIN_CYCLES = 3

# At most this many lag features are suggested per column — beyond that the
# marginal lags are noise-fitting and the column count balloons.
_MAX_SUGGESTED_LAGS = 5

# Rolling stats offered. Median/min/max exist as overrides; mean+std are the
# default because they summarise level and volatility without redundancy.
_DEFAULT_ROLL_STATS = ["mean", "std"]

TS_FEATURE_ACTIONS = {"ts_add_lags", "ts_add_rolling", "ts_add_calendar"}


# ── candidates from the detected frequency ───────────────────────────────────
def seasonal_periods(freq_seconds: float | None, n_rows: int) -> dict:
    """Daily/weekly period lengths IN STEPS, if the frequency defines them and
    the data holds at least _MIN_CYCLES of each."""
    out: dict = {}
    if not freq_seconds or freq_seconds <= 0:
        return out
    for name, seconds in (("daily", 86400.0), ("weekly", 7 * 86400.0)):
        steps = seconds / freq_seconds
        if steps >= 2 and abs(steps - round(steps)) < 0.01:
            steps = int(round(steps))
            if n_rows >= _MIN_CYCLES * steps:
                out[name] = steps
    return out


def lag_candidates(freq_seconds: float | None, n_rows: int) -> list[int]:
    """Short lags + seasonal periods, capped to lags assessable in this data."""
    cands = [l for l in _SHORT_LAGS if n_rows >= _MIN_CYCLES * l]
    for steps in seasonal_periods(freq_seconds, n_rows).values():
        if steps not in cands:
            cands.append(steps)
    return sorted(cands)


def rolling_windows(freq_seconds: float | None, n_rows: int) -> list[dict]:
    """Windows worth summarising: ~1 hour and ~1 day of steps where the
    frequency defines them (else a 4-step short window), each with the label
    that explains it."""
    out: list[dict] = []
    if freq_seconds and freq_seconds > 0:
        hour = int(round(3600.0 / freq_seconds))
        if hour >= 2 and n_rows >= _MIN_CYCLES * hour:
            out.append({"window": hour, "label": f"~1 h ({hour} steps)"})
        day = int(round(86400.0 / freq_seconds))
        if day >= 2 and day != hour and n_rows >= _MIN_CYCLES * day:
            out.append({"window": day, "label": f"~1 day ({day} steps)"})
    if not out and n_rows >= 12:
        out.append({"window": 4, "label": "4 steps (no frequency detected)"})
    return out


# ── lag significance: PACF when available, ACF fallback ──────────────────────
def lag_strengths(s: pd.Series, candidates: list[int],
                  seasonal: "list[int] | set[int] | None" = None) -> dict:
    """
    {"method": "pacf"|"acf", "strengths": {lag: coef}, "band": float,
     "method_note": str} — coef per candidate lag and the significance band
    it is measured against: ±z/√n (the white-noise bound) with z raised for
    the number of candidates tested (Bonferroni, family-wise 5 %). With five
    candidates z is 2.58 instead of 1.96; at the single-lag band a pure-noise
    column would earn a spurious lag card about one time in four.

    Short lags use PACF when statsmodels is installed (each lag's DIRECT
    contribution, shorter lags removed), plain autocorrelation otherwise.
    SEASONAL lags (the daily / weekly periods in `seasonal`) are always
    judged by plain autocorrelation: the question for them is whether the
    series repeats at that period, and a partial measure conditions on every
    intermediate lag — 95 of them for a daily lag at 15 min — none of which
    the feature set includes. Under PACF a strongly daily series scores
    ~0.03 at its daily lag and the lag would never be offered.
    """
    x = pd.to_numeric(s, errors="coerce").dropna()
    n = len(x)
    if n < 30 or not candidates:
        return {"method": "none", "strengths": {}, "band": None,
                "method_note": f"only {n} observed values — too few to "
                               f"assess lag structure (needs ≥ 30)"}
    from scipy.stats import norm
    z = float(norm.ppf(1 - 0.025 / len(candidates)))
    band = z / np.sqrt(n)
    seasonal = set(int(l) for l in (seasonal or ()))
    short = [l for l in candidates if l not in seasonal]
    seas = [l for l in candidates if l in seasonal]

    def _acf(lags):
        out = {}
        for l in lags:
            try:
                v = x.autocorr(l)
            except Exception:  # noqa: BLE001
                v = None
            if v is not None and pd.notna(v):
                out[l] = round(float(v), 4)
        return out

    strengths: dict = {}
    method = "acf"
    note = ""
    if short:
        try:
            from statsmodels.tsa.stattools import pacf
            vals = pacf(x.to_numpy(), nlags=max(short), method="ywm")
            strengths.update({l: round(float(vals[l]), 4) for l in short if l < len(vals)})
            method = "pacf"
            note = ("partial autocorrelation (statsmodels) for the short lags: each "
                    "lag's DIRECT contribution, with shorter lags' influence removed")
        except Exception:  # noqa: BLE001 - statsmodels missing or series unsuitable
            strengths.update(_acf(short))
            note = ("plain autocorrelation for the short lags — lag 2+ values are "
                    "partly echoes of lag 1; install prepro-auto[timeseries] for "
                    "PACF, which isolates each lag's direct contribution")
    if seas:
        strengths.update(_acf(seas))
        note += ("; " if note else "") + (
            f"seasonal lag(s) {seas} by plain autocorrelation — the question for "
            f"a seasonal lag is whether the series repeats at that period, and a "
            f"partial measure would condition on every intermediate lag, none of "
            f"which the feature set includes")
    note += (f"; band ±{band:.4f} = {z:.2f}/√{n}, adjusted for the "
             f"{len(candidates)} candidate lag(s) tested (Bonferroni)")
    return {"method": method, "strengths": strengths, "band": round(band, 4),
            "method_note": note}


def suggest_lags(strengths: dict) -> list[int]:
    """Significant candidates (|coef| > band), strongest first, capped."""
    if not strengths.get("strengths") or strengths.get("band") is None:
        return []
    sig = {l: v for l, v in strengths["strengths"].items()
           if abs(v) > strengths["band"]}
    top = sorted(sig, key=lambda l: -abs(sig[l]))[:_MAX_SUGGESTED_LAGS]
    return sorted(top)


# ── calendar parts from frequency + span ─────────────────────────────────────
def calendar_parts(freq_seconds: float | None, span_days: float) -> list[dict]:
    """Which calendar features this data can support, each with its reason.
    kind 'cyclical' emits sin/cos pairs (23:45 and 00:00 are neighbours on a
    circle, 23 and 0 are not on a line); kind 'plain' emits the integer."""
    parts: list[dict] = []
    sub_daily = bool(freq_seconds and freq_seconds < 86400)
    if sub_daily:
        parts.append({"part": "hour", "kind": "cyclical",
                      "reason": "sub-daily data — time-of-day is the dominant cycle"})
    if span_days >= 14:
        parts.append({"part": "dayofweek", "kind": "plain",
                      "reason": f"{span_days:.0f} days span ≥ 2 weeks — "
                                f"weekday patterns are assessable"})
    if span_days >= 60:
        parts.append({"part": "month", "kind": "plain",
                      "reason": f"{span_days:.0f} days span ≥ 2 months"})
    if span_days >= 365:
        parts.append({"part": "dayofyear", "kind": "cyclical",
                      "reason": f"{span_days:.0f} days span ≥ 1 year — "
                                f"seasonal position is assessable"})
    return parts


# ── apply (executor) ─────────────────────────────────────────────────────────
def _existing_guard(df: pd.DataFrame, names: list[str]) -> list[str]:
    """Names already present are skipped, never overwritten."""
    return [n for n in names if n in df.columns]


def apply_ts_feature_action(df: pd.DataFrame, column: str | None, action: str,
                            params: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Same contract as apply_action: (df, before, after)."""
    params = params or {}
    col = column
    if col is None or col not in df.columns:
        raise ValueError(f"Column '{col}' not found in the dataset.")
    df = df.copy()

    if action == "ts_add_lags":
        lags = [int(l) for l in (params.get("lags") or []) if int(l) >= 1]
        if not lags:
            raise ValueError("ts_add_lags needs params.lags (each ≥ 1).")
        before = {"columns": int(df.shape[1])}
        names = [f"{col}_lag{l}" for l in lags]
        skipped = _existing_guard(df, names)
        added = []
        for l, name in zip(lags, names):
            if name in skipped:
                continue
            df[name] = df[col].shift(l)
            added.append(name)
        after = {"columns": int(df.shape[1]), "added": added,
                 "n_leading_nan_per_lag": {f"lag{l}": int(l) for l in lags
                                           if f"{col}_lag{l}" in added},
                 "note": "lag k = the value k steps earlier; the first k rows "
                         "have no past and stay NaN"}
        if skipped:
            after["skipped_existing"] = skipped
        return df, before, after

    if action == "ts_add_rolling":
        windows = [int(w) for w in (params.get("windows") or []) if int(w) >= 2]
        stats = [st for st in (params.get("stats") or _DEFAULT_ROLL_STATS)
                 if st in ("mean", "std", "min", "max", "median")]
        if not windows or not stats:
            raise ValueError("ts_add_rolling needs params.windows (≥2) and stats.")
        before = {"columns": int(df.shape[1])}
        base = pd.to_numeric(df[col], errors="coerce").shift(1)  # ← leakage guard
        added, skipped = [], []
        for w in windows:
            roll = base.rolling(w, min_periods=max(2, w // 2))
            for st in stats:
                name = f"{col}_roll{w}_{st}"
                if name in df.columns:
                    skipped.append(name)
                    continue
                df[name] = getattr(roll, st)()
                added.append(name)
        after = {"columns": int(df.shape[1]), "added": added,
                 "note": "windows are shifted by ONE step: the window at time "
                         "t summarises rows up to t-1 and never sees the "
                         "current row — leakage-safe by construction"}
        if skipped:
            after["skipped_existing"] = skipped
        return df, before, after

    if action == "ts_add_calendar":
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(
                f"'{col}' is not a datetime column — execute the Time Index "
                f"stage first."
            )
        parts = params.get("parts") or []
        if not parts:
            raise ValueError("ts_add_calendar needs params.parts.")
        before = {"columns": int(df.shape[1])}
        t = df[col]
        added, skipped = [], []

        def put(name: str, values) -> None:
            if name in df.columns:
                skipped.append(name)
            else:
                df[name] = values
                added.append(name)

        for p in parts:
            part, kind = p.get("part"), p.get("kind", "plain")
            if part == "hour":
                frac = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second) / 86400.0
                if kind == "cyclical":
                    put(f"{col}_hour_sin", np.sin(2 * np.pi * frac))
                    put(f"{col}_hour_cos", np.cos(2 * np.pi * frac))
                else:
                    put(f"{col}_hour", t.dt.hour)
            elif part == "dayofweek":
                put(f"{col}_dayofweek", t.dt.dayofweek)
            elif part == "month":
                put(f"{col}_month", t.dt.month)
            elif part == "dayofyear":
                frac = (t.dt.dayofyear - 1) / 365.25
                if kind == "cyclical":
                    put(f"{col}_doy_sin", np.sin(2 * np.pi * frac))
                    put(f"{col}_doy_cos", np.cos(2 * np.pi * frac))
                else:
                    put(f"{col}_dayofyear", t.dt.dayofyear)
            else:
                raise ValueError(f"Unknown calendar part '{part}'.")
        after = {"columns": int(df.shape[1]), "added": added,
                 "note": "deterministic functions of the timestamp; sin/cos "
                         "pairs put midnight next to 23:45 (a circle, not a "
                         "line with a cliff at 0)"}
        if skipped:
            after["skipped_existing"] = skipped
        return df, before, after

    raise ValueError(f"Unknown time-series feature action '{action}'.")
