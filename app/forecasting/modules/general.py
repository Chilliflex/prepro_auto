"""
General module: weather for any series (demand, prices, temperatures, ...),
without physics of its own.

Weather per period
  Each chosen Open-Meteo variable becomes a column `x_<variable>`. Instantaneous
  values (temperature, wind, pressure, cloud cover) are interpolated to each
  period's middle. Values that are the mean or sum of the hour BEFORE their time
  stamp (radiation, precipitation) are placed at that hour's middle first.

Model inputs, per weather model m
  m_x_<variable>    the forecast for the period, one input group per variable
  m_run_age_h       how old the run is

There is no "weather alone" forecast: without physics nothing turns a
temperature into the series' unit, so the model learns that link itself.

The same `extra_blocks` adds the variables a person chose beyond what the wind
or solar module needs, so every module can carry them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "general"
WEATHER_UNIT = ""
KEY_COLUMN = None              # no single column: the Weather card uses the best-matching one
WEATHER_FORECAST = False       # no "weather alone" forecast, no "correction to the weather" target
CONSUMES: tuple = ()
GROUPS = {"run_age": lambda c: c.endswith("_run_age_h")}
GROUP_LABELS = {"run_age": "Age of the weather runs"}


def required_settings(cfg: dict | None = None) -> list[str]:
    return []


def _interp(series: pd.Series, at) -> np.ndarray:
    s = series.dropna()
    if s.empty:
        return np.full(len(at), np.nan)
    return np.interp(pd.DatetimeIndex(at).as_unit("ns").asi8.astype(float), pd.DatetimeIndex(s.index).as_unit("ns").asi8.astype(float),
                     s.to_numpy(dtype=float), left=np.nan, right=np.nan)


def extra_blocks(hourly: pd.DataFrame, variables, period: pd.Timedelta, index=None) -> pd.DataFrame:
    """Columns x_<variable> per period (period starts on the dataset's grid)."""
    from ..drivers import VARIABLE_CATALOG
    h = hourly.set_index("time").sort_index()
    if index is None:
        index = pd.date_range((h.index.min() - pd.Timedelta(hours=1)).floor(period),
                              h.index.max().floor(period), freq=period)
    mid = pd.DatetimeIndex(index) + period / 2
    out = pd.DataFrame(index=pd.DatetimeIndex(index))
    for v in variables:
        if v not in h.columns:
            out[f"x_{v}"] = np.nan
            continue
        at = h.index - pd.Timedelta(minutes=30) if VARIABLE_CATALOG.get(v, {}).get("hour_mean") else h.index
        out[f"x_{v}"] = _interp(pd.Series(h[v].to_numpy(dtype=float), index=at), mid)
    return out


def blocks(hourly: pd.DataFrame, cfg: dict, period: pd.Timedelta) -> pd.DataFrame:
    from ..drivers import variables_for
    return extra_blocks(hourly, variables_for("general", cfg.get("variables")), period)


def fit(X: pd.DataFrame, tr: np.ndarray, d, cfg: dict, models: list[str]) -> dict:
    return {}


def features(X: pd.DataFrame, d, cfg: dict, models: list[str], fitted: dict):
    """(inputs, weather forecast, persistence). The x_ columns are added for
    every module by the backtest; here only what is particular to this one."""
    F = pd.DataFrame(index=X.index)
    for m in models:
        if f"nwp_{m}_run_age_h" in X:
            F[f"{m}_run_age_h"] = X[f"nwp_{m}_run_age_h"].to_numpy(dtype=float)
    return F, None, None


def unit_column(c: str) -> bool:
    return False


def model_columns(name: str, columns) -> list[str]:
    return [c for c in columns if c.startswith(f"{name}_")]
