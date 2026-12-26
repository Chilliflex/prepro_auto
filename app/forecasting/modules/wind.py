"""
Wind module.

Weather per period
  Hourly model wind is instantaneous on the hour, so it is interpolated
  linearly to the middle of each period. Hub-height wind comes from the 100 m
  and 120 m levels: between or beyond them a power-law profile is fitted per
  hour from the two levels, so the shear the weather model itself predicts is
  used. (Check what the provider's levels really are before trusting a height:
  on Open-Meteo the "120 m" wind of some models is the 100 m wind times a
  constant.)

Fitted per fold, on training rows only
  A power curve: the median output (as a fraction of capacity) per 0.5 m/s bin
  of the primary model's hub wind, forced to be non-decreasing. It turns a
  weather model's wind into the unit the plant is measured in.

Model inputs, per weather model m
  m_ws_hub, m_ws_10m, m_shear, m_wd_sin, m_wd_cos   forecast for the period
  m_run_age_h                                        how old the run is
  m_ws_trend      forecast wind for the period minus forecast wind at run time
  m_power         forecast wind through the fitted power curve
  m_err_now       newest reading minus the weather model's power at run time:
                  how wrong the weather model is right now
  ws_spread       primary minus second model's hub wind

Settings (driver configuration): hub_height_m.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "wind"
BLOCK_COLUMNS = ["ws_hub", "ws_10m", "wd_sin", "wd_cos", "shear"]
WEATHER_UNIT = "m/s"
CONSUMES = ("wind_speed_10m", "wind_speed_100m", "wind_speed_120m", "wind_direction_100m")
KEY_COLUMN = "ws_hub"          # the column that should move with the plant
ENSEMBLE_COLUMN = "ws_hub"     # compared across weather models (Model: extra inputs)
CURVE_STEP, CURVE_MAX, CURVE_MIN_N = 0.5, 20.0, 10

GROUPS = {
    "wind_dir": lambda c: c.endswith(("_wd_sin", "_wd_cos", "_shear", "_ws_10m")),
    "spread": lambda c: c == "ws_spread",
    "trend": lambda c: c.endswith("_ws_trend"),
    "now_error": lambda c: c.endswith("_err_now"),
    "run_age": lambda c: c.endswith("_run_age_h"),
}
GROUP_LABELS = {
    "wind_dir": "Wind direction, shear and 10 m wind",
    "spread": "Difference between the first two weather models",
    "trend": "Forecast change in wind from run time to the period",
    "now_error": "Reading minus weather-model power at run time",
    "run_age": "Age of the weather runs",
}


def required_settings(cfg: dict | None = None) -> list[str]:
    return ["hub_height_m"]


def hub_speed(h: pd.DataFrame, hub_height_m: float) -> pd.Series:
    """Wind speed at hub height from the 100 m and 120 m levels."""
    w100 = h["wind_speed_100m"].astype(float)
    w120 = (h["wind_speed_120m"].astype(float) if "wind_speed_120m" in h
            else pd.Series(np.nan, index=h.index)).fillna(w100 * 1.2 ** (1 / 7))
    if hub_height_m == 120:
        return w120
    if hub_height_m == 100:
        return w100
    alpha = (np.log(np.maximum(w120, 0.1) / np.maximum(w100, 0.1)) / np.log(120 / 100)).clip(-0.2, 0.6)
    return w100 * (hub_height_m / 100.0) ** alpha


def blocks(hourly: pd.DataFrame, cfg: dict, period: pd.Timedelta) -> pd.DataFrame:
    """Hourly model wind -> one row per period (index = period start)."""
    h = hourly.set_index("time").sort_index()
    # period starts on the dataset's own grid (a half-hour clock offset puts the model's
    # hours on :30, which is not a period start when periods are an hour long)
    idx = pd.date_range((h.index.min() - pd.Timedelta(hours=1)).floor(period),
                        h.index.max().floor(period), freq=period)
    mid = (idx + period / 2).as_unit("ns").asi8.astype(float)
    x = pd.DatetimeIndex(h.index).as_unit("ns").asi8.astype(float)
    interp = lambda v: np.interp(mid, x, np.asarray(v, dtype=float), left=np.nan, right=np.nan)
    out = pd.DataFrame(index=idx)
    out["ws_hub"] = interp(hub_speed(h, float(cfg["hub_height_m"])).to_numpy())
    out["ws_10m"] = interp(h["wind_speed_10m"].to_numpy())
    rad = np.deg2rad(h["wind_direction_100m"].to_numpy(dtype=float))
    out["wd_sin"], out["wd_cos"] = interp(np.sin(rad)), interp(np.cos(rad))
    w120 = h["wind_speed_120m"] if "wind_speed_120m" in h else h["wind_speed_100m"] * 1.2 ** (1 / 7)
    out["shear"] = interp((w120 / h["wind_speed_100m"].clip(lower=0.1)).to_numpy())
    return out


# ── fitted per fold ──────────────────────────────────────────────────────────
def fit_power_curve(ws, frac) -> list[list[float]]:
    """Monotone binned-median power curve: [[wind m/s, fraction of capacity]].
    Bins with fewer than CURVE_MIN_N points are dropped."""
    d = pd.DataFrame({"ws": np.asarray(ws, float), "f": np.asarray(frac, float)}).dropna()
    edges = np.arange(0, CURVE_MAX + CURVE_STEP, CURVE_STEP)
    g = d.groupby(pd.cut(d.ws, edges), observed=True).f.agg(["median", "size"])
    g = g[g["size"] >= CURVE_MIN_N]
    xs = np.array([b.mid for b in g.index])
    ys = np.maximum.accumulate(g["median"].clip(0, 1).to_numpy()) if len(g) else np.array([])
    return [[float(x), float(y)] for x, y in zip(xs, ys)]


def apply_power_curve(ws, curve) -> np.ndarray:
    """Fraction of capacity for wind speeds (flat beyond the fitted range)."""
    c = np.asarray(curve, dtype=float)
    if c.size == 0:
        return np.full(np.shape(ws), np.nan)
    return np.interp(np.asarray(ws, float), c[:, 0], c[:, 1])


def capacity(d, X: pd.DataFrame, tr: np.ndarray) -> float:
    """The scale of the power curve: the stated upper limit, else the largest
    training target."""
    if d.bound_max:
        return float(d.bound_max)
    return float(np.nanmax(X["target"].to_numpy(dtype=float)[tr]))


def fit(X: pd.DataFrame, tr: np.ndarray, d, cfg: dict, models: list[str]) -> dict:
    """Fit on the TRAINING rows of one split only."""
    cap = capacity(d, X, tr)
    if not models:
        return {"capacity": cap, "curve": []}
    col = f"nwp_{models[0]}_ws_hub"
    rows = tr & X["target"].notna().to_numpy()
    return {"capacity": cap,
            "curve": fit_power_curve(X[col].to_numpy()[rows],
                                     X["target"].to_numpy(dtype=float)[rows] / cap)}


def features(X: pd.DataFrame, d, cfg: dict, models: list[str], fitted: dict):
    """(feature columns, weather forecast in target units or None, None).
    The third value is a module's own persistence forecast; wind has none."""
    F = pd.DataFrame(index=X.index)
    cap, curve = fitted["capacity"], fitted["curve"]
    first = lambda c: X.groupby("issue")[c].transform("first")     # the run's first period
    for m in models:
        if f"nwp_{m}_ws_hub" not in X:
            continue
        for c in ("ws_hub", "ws_10m", "shear", "wd_sin", "wd_cos", "run_age_h"):
            F[f"{m}_{c}"] = X[f"nwp_{m}_{c}"].to_numpy(dtype=float)
        F[f"{m}_ws_trend"] = (X[f"nwp_{m}_ws_hub"] - first(f"nwp_{m}_ws_hub")).to_numpy(dtype=float)
        F[f"{m}_power"] = apply_power_curve(X[f"nwp_{m}_ws_hub"], curve) * cap
        F[f"{m}_err_now"] = X["last_value"].to_numpy(dtype=float) \
            - apply_power_curve(first(f"nwp_{m}_ws_hub"), curve) * cap
    have = [m for m in models if f"{m}_ws_hub" in F]
    if len(have) >= 2:
        F["ws_spread"] = F[f"{have[0]}_ws_hub"] - F[f"{have[1]}_ws_hub"]
    weather = F[f"{have[0]}_power"].to_numpy(dtype=float) if have else None
    return F, weather, None


def unit_column(c: str) -> bool:
    """Columns in the target's unit (scaled by size when series are pooled)."""
    return c.endswith("_power") or c.endswith("_err_now")


def model_columns(name: str, columns) -> list[str]:
    """Columns that belong to one weather model."""
    return [c for c in columns if c.startswith(f"{name}_")]
