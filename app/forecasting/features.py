"""
Model inputs from a run table, in named groups.

One function builds the inputs for training rows and for live rows. Groups can
be switched off by name (spec["drop"]); a group is kept only when the fold test
says removing it hurts.

  lead       k: which period of the run
  time       hour of the period, as a number and as sine/cosine (23:00 next to 00:00)
  calendar   day of week. (Day of year is deliberately not an input: with
             less than a few years of history a tree model can only memorise
             which weeks were windy, and it then extrapolates badly into the
             next season. Seasonal change reaches the model through the recent
             readings and the weather.)
  readings   newest reading, recent mean and spread
  change     newest reading minus the one an hour of periods earlier
  age        how old the newest reading is
  level      mean of the last day
  day_ago    the reading one day before the period
  week_ago   the reading one week before the period

Returns (features, persistence forecast). Persistence is the newest usable
reading held forward: the reference every model is reported against and the
base of the "correction to persistence" target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .description import Description

GROUPS: dict[str, list[str]] = {
    "lead": ["k"],
    "time": ["hour", "hour_sin", "hour_cos"],
    "calendar": ["dow"],
    "readings": ["last_value", "recent_mean", "recent_std"],
    "change": ["recent_change"],
    "age": ["last_age_min"],
    "level": ["level_day"],
    "day_ago": ["day_ago"],
    "week_ago": ["week_ago"],
}

GROUP_LABELS = {
    "lead": "Lead time (period of the run)",
    "time": "Time of day",
    "calendar": "Day of week",
    "readings": "Newest reading, recent mean and spread",
    "change": "Recent change",
    "age": "Age of the newest reading",
    "level": "Mean of the last day",
    "day_ago": "Same time yesterday",
    "week_ago": "Same time last week",
}


def model_frame(X: pd.DataFrame, d: Description) -> tuple[pd.DataFrame, pd.Series]:
    blk = pd.DatetimeIndex(X.index)
    F = pd.DataFrame(index=X.index)
    F["k"] = X["k"].to_numpy()
    hour = blk.hour + blk.minute / 60.0
    F["hour"] = hour
    F["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    F["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    F["dow"] = blk.dayofweek
    for c in ("last_value", "recent_mean", "recent_std", "recent_change",
              "last_age_min", "level_day", "day_ago", "week_ago"):
        F[c] = X[c].to_numpy(dtype=float)
    for c in [c for c in X.columns if c.startswith("ka_")]:       # known-ahead inputs
        F[c] = X[c].to_numpy(dtype=float)
    return F, X["last_value"].astype(float)


# Columns in the target's unit: divided by each series' size when several
# series are trained together (a module adds its own through `unit_column`).
UNIT_COLUMNS = {"last_value", "recent_mean", "recent_std", "recent_change", "level_day",
                "day_ago", "week_ago"}


# Groups that are only used when a spec adds them ("add"): tested as additions
# in "Model: extra inputs", so existing models do not change by themselves.
OPT_IN = {
    "ensemble": lambda c: c in ("ens_mean", "ens_spread", "ens_range"),
    "sky_class": lambda c: c in ("sky_class", "sky_clear_share"),
}
OPT_IN_LABELS = {
    "ensemble": "Agreement of the weather models (mean, spread and range across all of them)",
    "sky_class": "Sky class from the weather models (overcast / broken / clear, and how many say clear)",
}


def ensemble(F: pd.DataFrame, module, models) -> pd.DataFrame:
    """Inputs across every weather model: mean, spread and range of the
    module's ENSEMBLE_COLUMN; for solar also a sky class from the mean clear-sky
    index and the share of models that call the sky clear."""
    col = getattr(module, "ENSEMBLE_COLUMN", None) if module is not None else None
    have = [f"{m}_{col}" for m in models if col and f"{m}_{col}" in F.columns]
    out = pd.DataFrame(index=F.index)
    if len(have) < 2:
        return out
    v = F[have].to_numpy(dtype=float)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # rows where no model has a value stay empty
        out["ens_mean"] = np.nanmean(v, axis=1)
        out["ens_spread"] = np.nanstd(v, axis=1)
        out["ens_range"] = np.nanmax(v, axis=1) - np.nanmin(v, axis=1)
    edges = getattr(module, "SKY_CLASSES", None)
    if edges:
        m = out["ens_mean"].to_numpy()
        out["sky_class"] = np.where(np.isnan(m), np.nan, np.digitize(m, edges).astype(float))
        out["sky_clear_share"] = np.where(np.isnan(m), np.nan, np.nansum(v >= edges[1], axis=1)
                                          / np.maximum(np.isfinite(v).sum(axis=1), 1))
    return out


def unit_columns(columns, module=None) -> list[str]:
    test = getattr(module, "unit_column", None) if module is not None else None
    return [c for c in columns if c in UNIT_COLUMNS or (test is not None and test(c))]


def groups(columns, module=None) -> dict[str, list[str]]:
    """Group name -> the columns of `columns` it holds: the generic groups plus
    the domain module's (weather inputs)."""
    cols = list(columns)
    out = {g: [c for c in cs if c in cols] for g, cs in GROUPS.items()}
    for c in cols:                                   # each known-ahead column is its own group
        if c.startswith("ka_"):
            out[c] = [c]
    day_old = [c for c in cols if c.endswith("_day_old")]
    if day_old:
        out["weather_day_old"] = day_old
    for c in cols:                                   # each chosen weather variable is a group
        if "_x_" in c:
            out.setdefault("x_" + c.split("_x_", 1)[1], []).append(c)
    if module is not None:
        for g, test in module.GROUPS.items():
            out[g] = [c for c in cols if test(c)]
    for g, test in OPT_IN.items():
        out[g] = [c for c in cols if test(c)]
    return {g: cs for g, cs in out.items() if cs}


def group_labels(module=None, columns=()) -> dict[str, str]:
    from .drivers import VARIABLE_CATALOG
    known = {c: f"Known-ahead input '{c[3:]}'" for c in columns if str(c).startswith("ka_")}
    wx = {}
    for c in columns:
        if "_x_" in str(c):
            v = str(c).split("_x_", 1)[1]
            wx["x_" + v] = f"Weather: {VARIABLE_CATALOG.get(v, {}).get('label', v)}"
    wx["weather_day_old"] = "Whether the weather was day-old (history before published runs)"
    return {**GROUP_LABELS, **(module.GROUP_LABELS if module is not None else {}), **known, **wx, **OPT_IN_LABELS}


def columns(F: pd.DataFrame, drop=(), module=None, models=(), use=None, add=()) -> list[str]:
    """Model columns: everything minus the dropped groups and minus the
    columns of weather models the spec does not use.

    models: every weather model present in F. use: the ones this spec reads
    (None = none of them)."""
    g = groups(F.columns, module)
    gone = {c for name in drop for c in g.get(name, [])}
    use = list(use or [])
    if module is not None:
        for m in models:
            if m not in use:
                gone.update(module.model_columns(m, F.columns))
        if "ws_spread" in F.columns and len([m for m in list(models)[:2] if m in use]) < 2:
            gone.add("ws_spread")
        if "kt_spread" in F.columns and len([m for m in list(models)[:2] if m in use]) < 2:
            gone.add("kt_spread")
        if set(models) - set(use):          # inputs across models need every model
            for test in OPT_IN.values():
                gone.update(c for c in F.columns if test(c))
    for g, test in OPT_IN.items():           # opt-in groups only when added
        if g not in (add or ()):
            gone.update(c for c in F.columns if test(c))
    return [c for c in F.columns if c not in gone]
