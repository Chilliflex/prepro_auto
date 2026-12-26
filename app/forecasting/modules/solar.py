"""
Solar module (fixed panels). Needs pvlib: pip install prepro-auto[solar].

The certain part and the uncertain part
  Where the sun is can be computed for any time; cloud cannot. Clear-sky
  sunlight on the panel plane is computed with pvlib (Ineichen clear sky,
  Hay-Davies transposition) as the mean of three instants inside each period.

Weather per period
  Open-Meteo radiation is the mean of the hour BEFORE its time stamp. Each
  hour is turned into a clear-sky index (forecast GHI / clear-sky GHI of that
  hour), placed at the hour's middle and interpolated to period middles, then
  multiplied by the period's own clear-sky values. Interpolating the index, not
  the radiation, keeps sunrise and sunset shapes right.

Fitted per fold, on training rows only
  Clear-sky power P = min(k * sunlight on the panels, cap): k (MW per kW/m2)
  and the cap come from the upper envelope of the readings (the 95th percentile
  per irradiance bin), so inverter clipping is included.

Run inputs from readings
  The ratio of recent readings to clear-sky sunlight (newest, recent mean, last
  day's daylight mean): how clear the sky really is at the plant. Divided by k
  it becomes a clear-sky index.

Model inputs
  elevation, cs_power                      the sun and the cloudless output
  last_csi, csi_recent, csi_day            the sky at the plant now
  per weather model m: m_kt, m_dni_ratio, m_cloud_cover(_low/_mid/_high),
  m_temperature_2m, m_power (radiation as plant power), m_run_age_h,
  m_err_now (the plant's index minus the model's at run time); kt_spread

Rules that follow from physics
  * Night (sun below 0 degrees): the forecast is 0 and is not scored.
  * The "simple forecast" is smart persistence: the newest clear-sky index
    held, times each period's clear-sky power.

Quality flags this module adds (reviewed as cards, like every other rule)
  night      sun more than 2 degrees below the horizon and output above a small
             share of capacity: a stale value. Unflagged night periods are 0.
  curtailed  sun above 15 degrees, the weather model says clear, and output
             far below clear-sky power: a cut-back, not weather.

Settings (driver configuration): mount ("fixed", the default, or "tracker": a
horizontal north-south single-axis tracker with max_angle (default 60), gcr
(ground-coverage ratio, default 0.4) and backtracking); for a fixed mount tilt
and azimuth (180 = south); and optionally
clearsky_power = {"mw_per_kwm2", "ac_cap", "capacity"}: the clear-sky power fit
proposed by the Plant settings stage (`propose_settings`) and approved by a
person. With it, the recent readings are expressed as a share of clear-sky
POWER (inverter cap included: a plant sitting at its cap under a clear sky
reads 1.0) and the same fit is used in every test window. Without it, the fit
is redone on each window's training rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "solar"
WEATHER_UNIT = "W/m²"
CONSUMES = ("shortwave_radiation", "direct_normal_irradiance", "cloud_cover", "cloud_cover_low",
            "cloud_cover_mid", "cloud_cover_high", "temperature_2m")
KEY_COLUMN = "ghi"              # the column that should move with the plant
ENSEMBLE_COLUMN = "kt"         # compared across weather models (Model: extra inputs)
SKY_CLASSES = (0.4, 0.8)       # clear-sky index: overcast below, broken between, clear above
SCALE_COLUMN = "cs_power"       # the "share" target predicts output / this column
SCALE_LABEL = "clear-sky power"
SUB_STEPS = (1 / 6, 3 / 6, 5 / 6)   # instants averaged into one period
MIN_SUN_W = 100.0               # below this clear-sky sunlight a ratio is noise
ENVELOPE_Q = 0.95
NIGHT_DEG, DAY_DEG, CURTAIL_DEG = -2.0, 5.0, 15.0
DEFAULT_NIGHT_FRAC, DEFAULT_CURTAIL_RATIO, DEFAULT_CURTAIL_KT = 0.005, 0.6, 0.9
RECENT, LOOKBACK = 4, 16
SHARE_MIN_CAP = 0.05            # a share of clear-sky power is computed only above 5 % of capacity
PLANE_MIN_SUN_DEG = 15.0        # the plane fit uses periods with the sun above this
PLANE_MONTH_MIN = 200           # periods a month needs to count in the plane fit
PLANE_SPAN_DEG = 25.0           # the months must differ this much in midday sun height to tell planes apart
PLANE_MIN_GAIN = 0.25           # a fitted angle replaces the entered one only if it is this much steadier

GROUPS = {
    "sun": lambda c: c in ("elevation", "cs_power"),
    "recent_sky": lambda c: c in ("last_csi", "csi_recent", "csi_day"),
    "clouds": lambda c: ("cloud_cover" in c) or c.endswith(("_dni_ratio", "_temperature_2m")),
    "spread": lambda c: c == "kt_spread",
    "now_error": lambda c: c.endswith("_err_now"),
    "run_age": lambda c: c.endswith("_run_age_h"),
}
GROUP_LABELS = {
    "sun": "Sun height and clear-sky power",
    "recent_sky": "Recent readings as a share of clear sky",
    "clouds": "Cloud cover by layer, direct share and temperature",
    "spread": "Difference between the first two weather models",
    "now_error": "The plant's clear-sky index minus the weather model's at run time",
    "run_age": "Age of the weather runs",
}
BLOCK_COLUMNS = ["kt", "dni_ratio", "cloud_cover", "cloud_cover_low", "cloud_cover_mid",
                 "cloud_cover_high", "temperature_2m", "ghi", "poa"]


TRACKER_DEFAULTS = {"max_angle": 60.0, "gcr": 0.4, "backtrack": True, "axis_azimuth": 180.0}


def is_tracker(cfg: dict) -> bool:
    return (cfg or {}).get("mount") == "tracker"


def required_settings(cfg: dict | None = None) -> list[str]:
    return [] if is_tracker(cfg) else ["tilt", "azimuth"]


def _pvlib():
    try:
        import pvlib
        return pvlib
    except ImportError as e:  # pragma: no cover - depends on the installation
        raise ValueError("The solar module needs pvlib. Install it with "
                         "`pip install prepro-auto[solar]`.") from e


# ── clear sky ────────────────────────────────────────────────────────────────
_CS: dict = {}


def clearsky(index, cfg: dict, step: pd.Timedelta) -> pd.DataFrame:
    """Period-mean clear-sky GHI, sunlight on the panels (POA) and sun
    elevation for period starts `index` on the dataset clock. Cached."""
    pv = _pvlib()
    idx = pd.DatetimeIndex(index)
    tracker = is_tracker(cfg)
    tk = {**TRACKER_DEFAULTS, **{k: cfg[k] for k in TRACKER_DEFAULTS if cfg.get(k) is not None}} if tracker else {}
    key = (float(cfg["latitude"]), float(cfg["longitude"]), float(cfg.get("tilt") or 0),
           float(cfg.get("azimuth") if cfg.get("azimuth") is not None else 180), float(cfg["utc_offset_hours"]),
           step.value, float(cfg.get("elevation_m") or 0),
           ("tracker", float(tk["max_angle"]), float(tk["gcr"]), bool(tk["backtrack"]), float(tk["axis_azimuth"]))
           if tracker else ("fixed",))
    have = _CS.get(key)
    need = idx.unique() if have is None else idx.unique().difference(have.index)
    if len(need):
        # computed in UTC: the sun does not care about the dataset's clock, and
        # pvlib versions differ in which fixed-offset time zones they accept
        loc = pv.location.Location(key[0], key[1], "UTC", key[6])
        off = pd.Timedelta(hours=float(cfg["utc_offset_hours"]))
        parts = []
        for f in SUB_STEPS:
            t = (need + step * f - off).tz_localize("UTC")
            sp = loc.get_solarposition(t)
            cs = loc.get_clearsky(t, solar_position=sp)
            if tracker:
                tr = pv.tracking.singleaxis(sp["apparent_zenith"], sp["azimuth"], axis_tilt=0.0,
                                            axis_azimuth=float(tk["axis_azimuth"]),
                                            max_angle=float(tk["max_angle"]),
                                            backtrack=bool(tk["backtrack"]), gcr=float(tk["gcr"]))
                s_tilt = tr["surface_tilt"].fillna(0.0)
                s_az = tr["surface_azimuth"].fillna(float(tk["axis_azimuth"]))
            else:
                s_tilt, s_az = key[2], key[3]
            extra = pv.irradiance.get_extra_radiation(t)
            tot = pv.irradiance.get_total_irradiance(
                s_tilt, s_az, sp["apparent_zenith"], sp["azimuth"], cs["dni"], cs["ghi"],
                cs["dhi"], dni_extra=extra, model="haydavies")
            poa = tot["poa_global"]
            cosz = np.clip(np.cos(np.radians(sp["apparent_zenith"].to_numpy())), 0, None)
            parts.append(pd.DataFrame({"cs_ghi": cs["ghi"].to_numpy(),
                                       "cs_poa": poa.fillna(0).to_numpy(),
                                       "elevation": sp["elevation"].to_numpy(),
                                       # the parts of the light, for mounts that follow the sun
                                       "cs_dhi": cs["dhi"].to_numpy(),
                                       # share of the sky dome the plane sees (1 = flat)
                                       "sky_view": (1 + np.cos(np.radians(np.asarray(s_tilt, dtype=float)))) / 2
                                       * np.ones(len(need)),
                                       "ext_h": np.asarray(extra, dtype=float) * cosz}, index=need))
        new = sum(parts) / len(parts)
        have = new if have is None else pd.concat([have, new]).sort_index()
        if len(have) > 2_000_000:              # keep the cache bounded
            have = new
        _CS[key] = have
    return have.reindex(idx)


def clearsky_power(cs_poa, fitted: dict) -> np.ndarray:
    """Output under a cloudless sky: linear in sunlight, capped by the AC limit."""
    return np.minimum(fitted["mw_per_kwm2"] * np.asarray(cs_poa, dtype=float) / 1000.0,
                      fitted["ac_cap"])


def fit_clearsky_power(power, cs_poa, capacity: float) -> dict:
    """k and the cap from the upper envelope of the given readings."""
    d = pd.DataFrame({"p": np.asarray(power, float), "poa": np.asarray(cs_poa, float)}).dropna()
    d = d[d.poa > MIN_SUN_W]
    if len(d) < 50:
        return {"mw_per_kwm2": float(capacity), "ac_cap": float(capacity), "capacity": float(capacity)}
    env = d.groupby(pd.cut(d.poa, np.arange(100, 1300, 50)), observed=True).p.quantile(ENVELOPE_Q)
    x = np.array([b.mid for b in env.index])
    y = env.to_numpy()
    best = None
    for cap in np.linspace(0.5, 1.02, 53) * capacity:
        un = y < 0.97 * cap
        if un.sum() < 3:
            continue
        k = (y[un] * x[un]).sum() / (x[un] ** 2).sum()
        err = np.mean((y - np.minimum(k * x, cap)) ** 2)
        if best is None or err < best[0]:
            best = (err, k * 1000, cap)
    if best is None:
        return {"mw_per_kwm2": float(capacity), "ac_cap": float(capacity), "capacity": float(capacity)}
    return {"mw_per_kwm2": round(float(best[1]), 2), "ac_cap": round(float(best[2]), 1),
            "capacity": float(capacity)}


# ── weather per period ───────────────────────────────────────────────────────
def _interp(series: pd.Series, at) -> np.ndarray:
    s = series.dropna()
    if s.empty:
        return np.full(len(at), np.nan)
    return np.interp(pd.DatetimeIndex(at).as_unit("ns").asi8.astype(float), pd.DatetimeIndex(s.index).as_unit("ns").asi8.astype(float),
                     s.to_numpy(), left=np.nan, right=np.nan)


def blocks(hourly: pd.DataFrame, cfg: dict, period: pd.Timedelta) -> pd.DataFrame:
    """Hourly model radiation and cloud -> one row per period."""
    h = hourly.set_index("time").sort_index()
    # period starts on the dataset's own grid (a half-hour clock offset puts the model's
    # hours on :30, which is not a period start when periods are an hour long)
    idx = pd.date_range((h.index.min() - pd.Timedelta(hours=1)).floor(period),
                        h.index.max().floor(period), freq=period)
    cs = clearsky(idx, cfg, period)
    hour_start = h.index - pd.Timedelta(hours=1)
    fine = pd.Timedelta(minutes=15)             # clear-sky GHI averaged over each model hour
    q = pd.date_range(hour_start.min(), hour_start.max() + pd.Timedelta(minutes=45), freq=fine)
    cs_hour = clearsky(q, cfg, fine)["cs_ghi"].resample("1h", origin=q[0]).mean() \
        .reindex(hour_start).to_numpy()
    mid_h, mid_b = hour_start + pd.Timedelta(minutes=30), idx + period / 2
    out = pd.DataFrame(index=idx)
    sw = h["shortwave_radiation"].to_numpy(dtype=float)
    kt = np.where(cs_hour > 20, sw / np.maximum(cs_hour, 1e-6), np.nan)
    out["kt"] = _interp(pd.Series(np.clip(kt, 0, 1.5), index=mid_h), mid_b)
    if "direct_normal_irradiance" in h:
        ratio = (h["direct_normal_irradiance"] / h["shortwave_radiation"]
                 .where(h["shortwave_radiation"] > 20)).clip(0, 5)
        out["dni_ratio"] = _interp(pd.Series(ratio.to_numpy(), index=mid_h), mid_b)
    else:
        out["dni_ratio"] = np.nan
    for c in ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
              "temperature_2m"):
        v = h[c].to_numpy(dtype=float) if c in h else np.full(len(h), np.nan)
        out[c] = _interp(pd.Series(v, index=h.index), mid_b)
    # sunrise and sunset hours have no usable index: borrow the nearest daylight
    # one of the same run (up to 2 h), and keep it only where the sun is up
    two_h = max(1, int(round(pd.Timedelta(hours=2) / period)))
    out["kt"] = out["kt"].ffill(limit=two_h).bfill(limit=two_h).where(cs["cs_ghi"].to_numpy() > 1)
    out["ghi"] = out["kt"] * cs["cs_ghi"].to_numpy()
    if is_tracker(cfg):
        out["poa"] = _poa_by_parts(out["ghi"].to_numpy(dtype=float), cs)
    else:
        out["poa"] = out["kt"] * cs["cs_poa"].to_numpy()
    return out


def _poa_by_parts(ghi: np.ndarray, cs: pd.DataFrame) -> np.ndarray:
    """Forecast sunlight on a sun-following plane. A tracker gains from DIRECT
    light only: under cloud the light is diffuse and the gain is gone, so the
    clear-sky index must not be applied to the whole clear-sky value. The
    forecast is split into direct and diffuse (Erbs: the diffuse share from how
    much of the light above the atmosphere arrives), and each part scales its
    clear-sky part: the direct share scales everything the plane gets beyond
    even sky light; diffuse light arrives evenly from the part of the sky the
    plane sees."""
    ext, cs_ghi, cs_dhi = (cs[c].to_numpy(dtype=float) for c in ("ext_h", "cs_ghi", "cs_dhi"))
    with np.errstate(all="ignore"):
        k = np.clip(np.where(ext > 1, ghi / np.where(ext > 1, ext, 1), 0), 0, 1)
        fd = np.where(k <= 0.22, 1 - 0.09 * k,
                      np.where(k <= 0.8, 0.9511 - 0.1604 * k + 4.388 * k ** 2 - 16.638 * k ** 3 + 12.336 * k ** 4, 0.165))
        dhi = np.minimum(fd * ghi, ghi)
        beam_cs = cs_ghi - cs_dhi
        s_beam = np.clip(np.where(beam_cs > 1, (ghi - dhi) / np.where(beam_cs > 1, beam_cs, 1), 0), 0, 1.5)
    view = cs["sky_view"].to_numpy(dtype=float)
    beyond = np.clip(cs["cs_poa"].to_numpy(dtype=float) - cs_dhi * view, 0, None)
    poa = s_beam * beyond + dhi * view
    return np.where(np.isfinite(ghi), poa, np.nan)


# ── run inputs from readings ─────────────────────────────────────────────────
def run_inputs(X: pd.DataFrame, readings: pd.DataFrame, d, cfg: dict) -> pd.DataFrame:
    """Columns the run table needs for a solar plant: the sun for each forecast
    period, whether it is daylight (`fc_active`), and the recent readings cut
    at each run's own cut-off: as a share of clear-sky power when the site has
    an approved clear-sky power fit (columns last_csi, csi_recent, csi_day),
    otherwise as a ratio to clear-sky sunlight (ratio_*; turned into a share
    once each window's fit is known)."""
    X = X.copy()
    cs = clearsky(X.index, cfg, d.period)
    X["elevation"] = cs["elevation"].to_numpy()
    X["cs_poa"] = cs["cs_poa"].to_numpy()
    X["fc_active"] = X["elevation"].to_numpy() > 0

    hist = clearsky(readings.index, cfg, d.period)["cs_poa"].to_numpy()
    vals = readings["clean_input"].to_numpy(dtype=float)
    fixed = cfg.get("clearsky_power")
    if fixed:
        csp = clearsky_power(hist, fixed)
        sun = csp > SHARE_MIN_CAP * float(fixed.get("capacity") or d.bound_max or fixed["ac_cap"])
        names = ("last_csi", "csi_recent", "csi_day")
        r = pd.Series(np.where(sun, vals / np.where(sun, csp, 1.0), np.nan))
    else:
        sun = hist > MIN_SUN_W                          # MW per W/m2; NaN at night
        names = ("ratio_last", "ratio_recent", "ratio_day")
        r = pd.Series(np.where(sun, vals / np.where(sun, hist, 1.0), np.nan))
    n = len(r)
    last = r.ffill(limit=LOOKBACK - 1).to_numpy()       # newest ratio of the last LOOKBACK periods
    recent = r.rolling(RECENT, min_periods=1).mean().to_numpy()
    day = r.rolling(d.steps_per_day, min_periods=1).mean().to_numpy()
    issue = pd.DatetimeIndex(X["issue"]).as_unit("ns")
    t0 = pd.Timestamp(readings.index[0]).value
    cut = np.floor((issue.asi8 - d.arrival_delay.value - t0) / d.period.value).astype(np.int64)
    cut = np.minimum(cut, n - 1)
    ok = cut >= 0
    pick = lambda a: np.where(ok, a[np.clip(cut, 0, n - 1)], np.nan)
    for name, a in zip(names, (last, recent, day)):
        X[name] = pick(a)
    return X[[c for c in X.columns if c != "target"] + ["target"]]


# ── fitted per fold, and the model inputs ────────────────────────────────────
def capacity(d, X: pd.DataFrame, tr: np.ndarray) -> float:
    if d.bound_max:
        return float(d.bound_max)
    return float(np.nanmax(X["target"].to_numpy(dtype=float)[tr]))


def fit(X: pd.DataFrame, tr: np.ndarray, d, cfg: dict, models: list[str]) -> dict:
    """The approved site fit when there is one; otherwise fitted on the
    TRAINING rows of this split only."""
    if cfg.get("clearsky_power"):
        return {**cfg["clearsky_power"], "capacity": capacity(d, X, tr)}
    rows = tr & X["target"].notna().to_numpy()
    return fit_clearsky_power(X["target"].to_numpy(dtype=float)[rows],
                              X["cs_poa"].to_numpy(dtype=float)[rows], capacity(d, X, tr))


def features(X: pd.DataFrame, d, cfg: dict, models: list[str], fitted: dict):
    """(feature columns, weather forecast, persistence forecast)."""
    F = pd.DataFrame(index=X.index)
    k = fitted["mw_per_kwm2"] / 1000.0                  # MW per W/m2
    csp = clearsky_power(X["cs_poa"], fitted)
    F["elevation"] = X["elevation"].to_numpy(dtype=float)
    F["cs_power"] = csp
    for a, b in (("last_csi", "ratio_last"), ("csi_recent", "ratio_recent"), ("csi_day", "ratio_day")):
        F[a] = X[a].to_numpy(dtype=float) if a in X else (X[b].to_numpy(dtype=float) / k).clip(0, 1.5)
    first = lambda c: X.groupby("issue")[c].transform("first")
    for m in models:
        if f"nwp_{m}_kt" not in X:
            continue
        for c in ("kt", "dni_ratio", "cloud_cover", "cloud_cover_low", "cloud_cover_mid",
                  "cloud_cover_high", "temperature_2m", "run_age_h"):
            if f"nwp_{m}_{c}" in X:
                F[f"{m}_{c}"] = X[f"nwp_{m}_{c}"].to_numpy(dtype=float)
        F[f"{m}_power"] = clearsky_power(X[f"nwp_{m}_poa"].fillna(0), fitted) \
            * (X["cs_poa"].to_numpy(dtype=float) > 0)
        F.loc[X[f"nwp_{m}_kt"].isna().to_numpy() & (X["elevation"].to_numpy() > 0), f"{m}_power"] = np.nan
        F[f"{m}_err_now"] = F["last_csi"].to_numpy() - first(f"nwp_{m}_kt").to_numpy(dtype=float)
    have = [m for m in models if f"{m}_kt" in F]
    if len(have) >= 2:
        F["kt_spread"] = F[f"{have[0]}_kt"] - F[f"{have[1]}_kt"]
    csi = F["last_csi"].fillna(F["csi_day"]).clip(0, 1.2).to_numpy()
    persist = np.where(csp > 0, csi * csp, 0.0)
    weather = F[f"{have[0]}_power"].to_numpy(dtype=float) if have else None
    return F, weather, persist


def unit_column(c: str) -> bool:
    """Columns in the target's unit (scaled by size when series are pooled)."""
    return c == "cs_power" or c.endswith("_power")


def model_columns(name: str, columns) -> list[str]:
    return [c for c in columns if c.startswith(f"{name}_")]


# ── a signal every plant of this kind has: used to check the time labels ─────
REFERENCE_SIGNAL = "clear-sky sunlight on the panels"


def reference_signal(times, cfg: dict, period: pd.Timedelta) -> pd.Series:
    """Clear-sky sunlight on the panel plane for each stamp read as a period
    START. Output moves with it, so the shift that lines the two up best tells
    whether a stamp marks the start or the end of its period."""
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(times).to_numpy()))
    return pd.Series(clearsky(t.floor(period), cfg, period)["cs_poa"].to_numpy(), index=range(len(t)))


# ── quality flags ────────────────────────────────────────────────────────────
def daylight(index, cfg: dict, period: pd.Timedelta) -> pd.Series:
    """Periods in which a zero or a repeated value is a defect, not the night."""
    return pd.Series(clearsky(index, cfg, period)["elevation"].to_numpy() > DAY_DEG, index=index)


def night_flags(grid: pd.DataFrame, cfg: dict, d, max_frac: float = DEFAULT_NIGHT_FRAC):
    """(flag, force). flag: sun more than 2 degrees below the horizon and
    output above max_frac of capacity. force: 0 for every other night period
    that has a reading (no generation at night; small noise is not information)."""
    elev = clearsky(grid.index, cfg, d.period)["elevation"].to_numpy()
    night = elev < NIGHT_DEG
    cap = d.bound_max or float(np.nanmax(grid["value"].to_numpy(dtype=float)))
    v = grid["value"].to_numpy(dtype=float)
    flag = pd.Series(night & (v > max_frac * cap), index=grid.index)
    force = pd.Series(np.where(night & ~flag.to_numpy() & np.isfinite(v), 0.0, np.nan), index=grid.index)
    return flag, force


DEAD_DEG, DEFAULT_DEAD_FRAC = 10.0, 0.001
DAY_MAX_RATIO = 1.25            # a day with more energy than this share of its clear-sky envelope is implausible


def dead_flags(grid: pd.DataFrame, cfg: dict, d, max_frac: float = DEFAULT_DEAD_FRAC) -> pd.Series:
    """Sun above 10 degrees and a reading at or below max_frac of capacity: a
    sensor or plant that is not reporting, not weather (even heavy cloud
    leaves some light)."""
    elev = clearsky(grid.index, cfg, d.period)["elevation"].to_numpy()
    cap = d.bound_max or float(np.nanmax(grid["value"].to_numpy(dtype=float)))
    v = grid["value"].to_numpy(dtype=float)
    return pd.Series((elev > DEAD_DEG) & np.isfinite(v) & (v <= max_frac * cap), index=grid.index)


def day_filter(q: pd.DataFrame, cfg: dict, d, max_ratio: float = DAY_MAX_RATIO) -> pd.DataFrame:
    """Days to leave out of TRAINING only: a day whose energy, relative to its
    clear-sky sunlight, exceeds max_ratio x that of the clearest days (a scale or
    sensor fault), or a day with a dead reading. Columns ratio, dead, exclude;
    index = days."""
    cs = clearsky(q.index, cfg, d.period)
    sun = cs["elevation"].to_numpy() > 5
    v = q["clean_target"].where(sun)
    poa = cs["cs_poa"].where(sun & q["clean_target"].notna())
    day = q.index.normalize()
    g = pd.DataFrame({"v": v, "c": poa, "n": sun.astype(int), "have": v.notna().astype(int),
                      "dead": q["dead"].astype(int) if "dead" in q else 0}).groupby(day)
    t = pd.DataFrame({"energy": g["v"].sum(min_count=1), "clear": g["c"].sum(min_count=1),
                      "share": g["have"].sum() / g["n"].sum().where(lambda x: x > 0), "dead": g["dead"].sum()})
    raw = t["energy"] / t["clear"].where(t["clear"] > 0)
    full = t["share"] >= 0.6
    # the scale of a clear day: the clearest tenth of the full days (one faulty day cannot move it)
    envelope = float(raw[full].quantile(0.9)) if full.sum() >= 10 else np.nan
    t["ratio"] = raw / envelope if np.isfinite(envelope) and envelope > 0 else np.nan
    t["exclude"] = (full & (t["ratio"] > max_ratio)) | (t["dead"] > 0)
    return t


def asof_kt(index, drivers, name: str) -> pd.Series:
    """For each period, the clear-sky index forecast by the newest run of
    `name` that was PUBLISHED before the period started (causal by construction)."""
    from ..drivers import is_day_old, run_for_issue
    idx = pd.DatetimeIndex(index)
    if is_day_old(drivers.models[name]):
        t = drivers.day_old_table(name, idx.min(), idx.max())
        return pd.Series(np.nan, index=idx) if t is None else t["kt"].reindex(idx)
    runs = run_for_issue(drivers.models[name], idx, drivers.off)
    out = pd.Series(np.nan, index=idx)
    for r in pd.unique(runs):
        t = drivers.table(name, r)
        if t is not None:
            sel = np.asarray(runs == r)
            out.iloc[np.flatnonzero(sel)] = t["kt"].reindex(idx[sel]).to_numpy()
    return out


def curtailed_flags(grid: pd.DataFrame, cfg: dict, d, kt: pd.Series, fitted: dict,
                    ratio: float = DEFAULT_CURTAIL_RATIO,
                    min_kt: float = DEFAULT_CURTAIL_KT) -> pd.Series:
    """Sun above 15 degrees, the weather model says clear (index >= min_kt),
    and output below `ratio` of clear-sky power: a cut-back, not weather."""
    cs = clearsky(grid.index, cfg, d.period)
    csp = clearsky_power(cs["cs_poa"], fitted)
    v = grid["value"].to_numpy(dtype=float)
    return pd.Series((cs["elevation"].to_numpy() > CURTAIL_DEG)
                     & (kt.reindex(grid.index).to_numpy() >= min_kt) & (v < ratio * csp),
                     index=grid.index)


# ── fixed panels or a tracker: the shape of clear days ───────────────────────
MOUNT_TIE = 0.05                # a candidate within 5 % of the best shape fits "as well"
CLEAR_DAY_SHARE = 0.2           # the clearest fifth of the full days


def shape_score(power: pd.Series, cfg: dict, period: pd.Timedelta) -> tuple[float, int]:
    """How well the shape of clear-sky sunlight on this mount matches the
    readings on the clearest full days: per day, the readings are compared
    with clear-sky sunlight scaled to them (least squares); the error is
    relative to the day's mean. Median over days, and the number of days."""
    cs = clearsky(power.index, cfg, period)
    d = pd.DataFrame({"p": power.to_numpy(dtype=float), "c": cs["cs_poa"].to_numpy(),
                      "e": cs["elevation"].to_numpy()}, index=power.index)
    d = d[d["e"] > 5]
    d["day"] = d.index.normalize()
    n = d.groupby("day").size()
    full = d.groupby("day")["p"].count() >= 0.8 * n.median()
    ratio = d.groupby("day")["p"].sum() / d.groupby("day")["c"].sum()
    ok = full & ratio.notna()
    if ok.sum() < 5:
        return float("nan"), 0
    clear = ratio[ok][ratio[ok] >= ratio[ok].quantile(1 - CLEAR_DAY_SHARE)].index
    errs = []
    for day in clear:
        g = d[(d["day"] == day) & d["p"].notna()]
        if len(g) < 8 or (g["c"] ** 2).sum() <= 0:
            continue
        # inverter clipping flattens the top of a clear day like a tracker does:
        # scale on the unclipped part only and cap the shape at the day's plateau
        top = float(g["p"].max())
        free = g[g["p"] < 0.95 * top]
        if len(free) < 6 or (free["c"] ** 2).sum() <= 0:
            continue
        a = float((free["p"] * free["c"]).sum() / (free["c"] ** 2).sum())
        fit = np.minimum(a * g["c"], top)
        errs.append(float(np.sqrt(np.mean((g["p"] - fit) ** 2)) / max(g["p"].mean(), 1e-9)))
    return (float(np.median(errs)), len(errs)) if errs else (float("nan"), 0)


def propose_mount(power: pd.Series, cfg: dict, period: pd.Timedelta, best_tilt: float) -> dict | None:
    entered = {"mount": "tracker", "max_angle": float(cfg.get("max_angle") or TRACKER_DEFAULTS["max_angle"])} \
        if is_tracker(cfg) else {"mount": "fixed", "tilt": float(cfg.get("tilt") or 0)}
    cands = [{"mount": "fixed", "tilt": float(best_tilt)}, {"mount": "tracker", "max_angle": 45.0},
             {"mount": "tracker", "max_angle": 60.0}]
    if entered not in cands:
        cands.append(entered)
    rows = []
    for c in cands:
        sc, n = shape_score(power, {**cfg, **c}, period)
        rows.append({**c, "label": (f"Fixed panels at {c['tilt']:g}°" if c["mount"] == "fixed" else
                                    f"Single-axis tracker, up to ±{c['max_angle']:g}°"),
                     "shape_error": sc, "days": n})
    t = pd.DataFrame(rows)
    if t["shape_error"].isna().all():
        return None
    best = t.loc[t["shape_error"].idxmin()]
    e_row = t[[r["mount"] == entered["mount"] and r.get("tilt", r.get("max_angle")) ==
               entered.get("tilt", entered.get("max_angle")) for r in rows]].iloc[0]
    tie = e_row["shape_error"] <= best["shape_error"] * (1 + MOUNT_TIE)
    pick = e_row if tie else best
    second = t.drop(index=best.name)["shape_error"].min() if len(t) > 1 else np.nan
    margin = (second - best["shape_error"]) / best["shape_error"] if np.isfinite(second) and best["shape_error"] > 0 else 0
    conf = 0.55 + 0.35 * min(margin / 0.3, 1.0) if not tie or pick.name == best.name else 0.6
    value = {k: pick[k] for k in ("mount", "tilt", "max_angle") if k in pick and pd.notna(pick[k])}
    others = [{"value": {k: r[k] for k in ("mount", "tilt", "max_angle") if k in r and pd.notna(r[k])},
               "label": r["label"], "why": f"clear-day shape error {r['shape_error']:.1%}"}
              for _, r in t.sort_values("shape_error").iterrows() if r.name != pick.name]
    return {"key": "mount", "title": "Mount", "value": value,
            "options": [{"value": value, "label": pick["label"],
                         "why": "the entered mount" if tie and pick.name != best.name else "the best clear-day shape"}] + others,
            "confidence": conf,
            "finding": (f"On the {int(best['days'])} clearest full days before the cut-off, clear-sky sunlight "
                        f"on each mount was scaled to the readings: the shape error is "
                        + ", ".join(f"{r['label'].lower()} {r['shape_error']:.1%}" for _, r in
                                    t.sort_values("shape_error").iterrows())
                        + (". The entered mount fits within 5 % of the best, so it is kept."
                           if tie and pick.name != best.name else ".")
                        + " A tracker gives flat-topped clear days; fixed panels a rounded peak."),
            "impact": "The mount decides the shape of a clear day. With the wrong one every clear "
                      "morning and evening looks like cloud to the model.",
            "frame": t.round(4)}


# ── settings fitted from the readings (the Plant settings stage) ─────────────
def _monthly_slopes(power: pd.Series, cfg: dict, period: pd.Timedelta, capacity_: float,
                    tilt: float, azimuth: float) -> dict:
    """MW per kW/m2 of clear-sky sunlight, fitted month by month for one plane."""
    c = {**cfg, "tilt": float(tilt), "azimuth": float(azimuth), "mount": "fixed"}
    cs = clearsky(power.index, c, period)
    ok = (cs["elevation"].to_numpy() > PLANE_MIN_SUN_DEG) & power.notna().to_numpy()
    p, poa = power[ok], cs["cs_poa"][ok]
    out = {}
    for m, idx in p.groupby(p.index.to_period("M")).groups.items():
        if len(idx) >= PLANE_MONTH_MIN:
            out[str(m)] = fit_clearsky_power(p.loc[idx], poa.loc[idx], capacity_)["mw_per_kwm2"]
    return out


def fit_plane(power: pd.Series, cfg: dict, period: pd.Timedelta, capacity_: float,
              tilts=None) -> pd.DataFrame:
    """For each candidate tilt (azimuth as entered): the month-by-month slope of
    output against clear-sky sunlight on that plane. With the right plane the
    slope does not change with the season (the sun's path does), so the plane
    with the smallest month-to-month variation is proposed."""
    az = float(cfg.get("azimuth", 180.0))
    entered = float(cfg.get("tilt", 0.0))
    tilts = sorted(set([float(t) for t in (tilts if tilts is not None else range(0, 41, 5))] + [entered]))
    cs0 = clearsky(power.index, {**cfg, "azimuth": az, "mount": "fixed", "tilt": cfg.get("tilt", 0)}, period)
    ok = power.notna().to_numpy() & (cs0["elevation"].to_numpy() > PLANE_MIN_SUN_DEG)
    el = cs0["elevation"][ok]
    counts = el.groupby(el.index.to_period("M")).size()
    noon = el.groupby(el.index.to_period("M")).max()[counts >= PLANE_MONTH_MIN]
    rows = []
    for t in tilts:
        k = _monthly_slopes(power, cfg, period, capacity_, t, az)
        v = np.array(list(k.values()), dtype=float)
        rows.append({"tilt": t, "azimuth": az, "months": len(v),
                     "variation": float(v.std() / v.mean()) if len(v) >= 2 and v.mean() > 0 else np.nan,
                     **{f"slope_{m}": round(x, 2) for m, x in k.items()}})
    out = pd.DataFrame(rows).set_index("tilt")
    out.attrs["noon_span_deg"] = float(noon.max() - noon.min()) if len(noon) else 0.0
    return out


def propose_settings(readings: pd.DataFrame, d, cfg: dict, until) -> list[dict]:
    """Settings this plug-in can fit from the readings before `until` (the
    early part of the data). Each proposal: {key, title, value, options,
    confidence, finding, impact, frame}. A person decides; nothing is stored
    without that decision."""
    power = readings["clean_target"].loc[:until].astype(float)
    cap = float(d.bound_max or np.nanmax(power.to_numpy()))
    table = fit_plane(power, {**cfg, "tilt": cfg.get("tilt", 0), "azimuth": cfg.get("azimuth", 180)}, d.period, cap)
    entered = float(cfg.get("tilt", 0.0))
    months = int(table["months"].max()) if len(table) else 0
    out = []
    span = float(table.attrs.get("noon_span_deg", 0.0))
    if months >= 3 and table["variation"].notna().any():
        fit_best = float(table["variation"].idxmin())
        v_best, v_ent = float(table.loc[fit_best, "variation"]), float(table.loc[entered, "variation"])
        gain = (v_ent - v_best) / v_ent if v_ent > 0 else 0.0
        season = min(span / PLANE_SPAN_DEG, 1.0)        # how far the data can tell planes apart
        strong = fit_best != entered and gain >= PLANE_MIN_GAIN and span >= PLANE_SPAN_DEG
        best = fit_best if strong else entered
        if fit_best == entered:
            conf = 0.6 + 0.3 * season
        elif strong:
            conf = 0.5 + 0.4 * min(gain / 0.5, 1.0) * season
        else:
            conf = 0.55 + 0.2 * (1 - season)
        finding = (f"Output against clear-sky sunlight on the panels, fitted month by month over "
                   f"{months} months before {pd.Timestamp(until):%Y-%m-%d} (sun above "
                   f"{PLANE_MIN_SUN_DEG:g}°): the steadiest slope is at {fit_best:g}° "
                   f"({v_best:.1%} month-to-month variation); the entered {entered:g}° gives "
                   f"{v_ent:.1%}. The midday sun height in these months spans {span:.1f}°"
                   + ("." if span >= PLANE_SPAN_DEG else
                      f": too little season (at least {PLANE_SPAN_DEG:g}° is needed, e.g. a winter "
                      f"and a summer month) to tell nearby angles apart, so the entered angle is kept.")
                   + ("" if strong or fit_best == entered or span < PLANE_SPAN_DEG else
                      f" The gain is under {PLANE_MIN_GAIN:.0%}, so the entered angle is kept."))
        ties = [float(t) for t, v in table["variation"].dropna().items()
                if float(t) != fit_best and v <= v_best * 1.05]
        if ties:
            conf -= 0.1
            finding += (" " + ", ".join(f"{t:g}°" for t in ties) + f" fit{'s' if len(ties) == 1 else ''} "
                        f"almost as well (within 5 % of the best variation): the data cannot separate "
                        f"{'it' if len(ties) == 1 else 'them'} from {fit_best:g}°.")
    else:
        best, conf, gain = entered, 0.55, 0.0
        finding = (f"Only {months} month(s) with enough daylight readings before "
                   f"{pd.Timestamp(until):%Y-%m-%d}: at least 3 are needed to tell panel angles "
                   f"apart by the season. The entered {entered:g}° is kept.")
    others = table["variation"].dropna().sort_values()
    options = [{"value": best, "why": "the steadiest slope across the months" if best != entered
                else "the angle that was entered"}]
    if entered != best:
        options.append({"value": entered, "why": "the angle that was entered"})
    for t in others.index:
        if len(options) >= 4:
            break
        if float(t) not in [o["value"] for o in options]:
            options.append({"value": float(t), "why": f"month-to-month variation {others[t]:.1%}"})
    out.append({"key": "tilt", "title": "Panel tilt", "value": best, "unit": "°", "options": options,
                "confidence": conf, "finding": finding,
                "impact": "The panel plane decides how much clear-sky sunlight each period gets. A "
                          "wrong plane makes winter and summer look different to the model when "
                          "only the sun's path changed.",
                "frame": table.reset_index()})
    mount = propose_mount(power, cfg, d.period, best)
    if mount is not None:
        out.insert(0, mount)
    c = {**cfg, "tilt": best, **(mount["value"] if mount else {})}
    cs = clearsky(power.index, c, d.period)
    fitted = fit_clearsky_power(power, cs["cs_poa"], cap)
    csp = clearsky_power(cs["cs_poa"], fitted)
    at_cap = int(((power.to_numpy() >= 0.98 * fitted["ac_cap"]) & (csp > 0)).sum())
    frame = pd.DataFrame({"value": power, "clear_sky_sunlight": cs["cs_poa"].round(1),
                          "clear_sky_power": np.round(csp, 3)}).loc[lambda f: f["clear_sky_power"] > 0]
    frame.index.name = "period_start"
    out.append({"key": "clearsky_power", "title": "Clear-sky power",
                "value": {**fitted, "fitted_until": str(pd.Timestamp(until)), "tilt": best,
                          **({"mount": mount["value"]} if mount else {})},
                "options": [{"value": "site", "why": "one fit, used in every test window and live"},
                            {"value": "per_window", "why": "refitted on each test window's training rows"}],
                "confidence": 0.75,
                "finding": (f"Fitted on the readings before {pd.Timestamp(until):%Y-%m-%d} "
                            + (f"for {mount['options'][0]['label'].lower()} " if mount else f"at a {best:g}° tilt ") +
                            f"(upper envelope, {ENVELOPE_Q:.0%} per sunlight bin): {fitted['mw_per_kwm2']:g} "
                            f"per kW/m² of clear-sky sunlight on the panels, capped at {fitted['ac_cap']:g} "
                            f"(capacity {cap:g}). {at_cap:,} periods sit at the cap."),
                "impact": "With one fit the recent readings become a share of clear-sky power, cap "
                          "included, so a plant at its cap under a clear sky reads as fully clear. "
                          "It is fitted on the early data only, so later test windows do not shape it.",
                "frame": frame})
    return out
