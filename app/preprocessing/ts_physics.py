"""
Renewables physics pack: wind and solar features from first principles.

Everything in the EXECUTABLE path is pure numpy/pandas — the standalone
pipeline.py export must reproduce every feature without optional
dependencies, so the sealed path uses closed-form physics:

  Wind
  ----
  * Hub-height wind speed via the two-point shear fit (the operational
    approach: fit the Hellmann exponent α from two measurement heights per
    timestep, clamp to [0, 0.5] for physical plausibility, power-law to hub
    height) with an explicit fallback hierarchy and a per-row METHOD column —
    no silent fallbacks, every row says how its value was computed.
  * Air density ρ = p / (R_dry · T); density-corrected specific power
    ½·ρ·v³ [W/m²] — the actual kinetic energy flux through the rotor.
  * Power-curve region flags (below cut-in / partial / rated / above
    cut-out). The thresholds are PARAMETERS with typical-turbine defaults
    (3/12/25 m/s), stated on the card as values to adjust, never presented
    as measured.

  Solar
  -----
  * Sun position via the NOAA closed-form algorithm (declination + equation
    of time + hour angle → elevation/zenith), accurate to ~0.1–0.3° — ample
    for features. Requires knowing what clock the timestamps are on:
    tz-aware columns convert; naive columns REQUIRE utc_offset_hours.
  * Clear-sky GHI via the Haurwitz model (pure closed form) and the
    clear-sky index kt = GHI / GHI_clear where the sun is ≥ 5° up (kt at
    grazing angles is numerically meaningless and left NaN, disclosed).
  * Cell temperature via the NOCT model: T_cell = T_amb + (NOCT−20)/800·G.

  Physics QC
  ----------
  Implausibility flags (production while the sun is down, power above rated,
  production at calm) go into `{col}__was_implausible` shadow columns —
  values are flagged, never altered; the time-series quality score counts
  them in its outliers dimension with disclosure.

Physical constants are module constants with their sources; site parameters
(latitude, hub height, rated power …) always arrive via params.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── physical constants (sources in comments) ─────────────────────────────────
R_DRY = 287.05          # specific gas constant of dry air, J/(kg·K)
RHO_0 = 1.225           # ISA sea-level air density, kg/m³ (15 °C, 1013.25 hPa)
P_STD_PA = 101_325.0    # ISA standard pressure, Pa
ALPHA_MIN, ALPHA_MAX = 0.0, 0.5   # physically plausible Hellmann exponent band
ALPHA_DEFAULT = 0.14    # neutral-conditions default (IEC 61400-12-1 uses 0.2
                        # onshore; 0.14 is the classic open-terrain value) —
                        # a stated fallback, used only when the fit can't run.

# Typical modern-turbine power-curve thresholds (m/s). PARAMETERS, not facts:
# cards show them as defaults the user should replace with the datasheet's.
CUT_IN_DEFAULT, RATED_WS_DEFAULT, CUT_OUT_DEFAULT = 3.0, 12.0, 25.0

# NOCT model: nominal operating cell temperature default (datasheet value of
# a typical crystalline module) and its reference irradiance.
NOCT_DEFAULT_C = 45.0
NOCT_REF_IRRAD = 800.0  # W/m², the NOCT test condition

# kt is only defined with the sun usefully above the horizon.
KT_MIN_ELEVATION_DEG = 5.0

TS_PHYSICS_ACTIONS = {
    "ts_wind_hub_speed", "ts_wind_features",
    "ts_solar_geometry", "ts_solar_clearsky", "ts_solar_cell_temp",
    "ts_physics_qc",
}


# ── unit normalisation (magnitude-based, disclosed by callers) ───────────────
def temperature_to_kelvin(t: pd.Series) -> tuple[pd.Series, str]:
    """°C or K by magnitude: median in [-60, 80] reads as °C."""
    x = pd.to_numeric(t, errors="coerce")
    med = float(x.median())
    if -60.0 <= med <= 80.0:
        return x + 273.15, "°C→K (+273.15)"
    return x, "already K"


def pressure_to_pa(p: pd.Series) -> tuple[pd.Series, str]:
    """hPa or Pa by magnitude: median in [800, 1100] reads as hPa."""
    x = pd.to_numeric(p, errors="coerce")
    med = float(x.median())
    if 800.0 <= med <= 1100.0:
        return x * 100.0, "hPa→Pa (×100)"
    return x, "already Pa"


# ── solar position (NOAA closed form, vectorised) ────────────────────────────
def solar_position(utc: pd.Series, lat_deg: float, lon_deg: float):
    """(elevation_deg, cos_zenith) for tz-naive UTC timestamps."""
    doy = utc.dt.dayofyear.to_numpy(dtype="float64")
    frac_hour = (utc.dt.hour + utc.dt.minute / 60.0
                 + utc.dt.second / 3600.0).to_numpy(dtype="float64")
    g = 2.0 * np.pi / 365.0 * (doy - 1.0 + (frac_hour - 12.0) / 24.0)

    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g)
                       - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                       - 0.040849 * np.sin(2 * g))          # minutes

    solar_min = frac_hour * 60.0 + eqtime + 4.0 * lon_deg   # true solar time
    ha = np.deg2rad(solar_min / 4.0 - 180.0)                # hour angle
    lat = np.deg2rad(lat_deg)
    cos_z = (np.sin(lat) * np.sin(decl)
             + np.cos(lat) * np.cos(decl) * np.cos(ha))
    cos_z = np.clip(cos_z, -1.0, 1.0)
    elev = 90.0 - np.rad2deg(np.arccos(cos_z))
    return elev, cos_z


def to_utc_naive(t: pd.Series, utc_offset_hours: float | None):
    """
    Normalise a datetime series to tz-naive UTC. tz-aware converts directly;
    naive REQUIRES utc_offset_hours (its offset FROM UTC — IST is +5.5).
    Raises when naive and no offset is given: computing sun positions on an
    unknown clock produces confidently wrong angles.
    """
    if getattr(t.dtype, "tz", None) is not None:
        return t.dt.tz_convert("UTC").dt.tz_localize(None), "tz-aware → UTC"
    if utc_offset_hours is None:
        raise ValueError(
            "Timestamps carry no timezone. Solar geometry needs to know what "
            "clock they are on — pass utc_offset_hours (the timestamps' "
            "offset FROM UTC; IST = 5.5, UTC itself = 0)."
        )
    off = float(utc_offset_hours)
    return t - pd.Timedelta(hours=off), f"naive − {off:g} h → UTC"


def haurwitz_ghi(cos_zenith: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI [W/m²]: 1098·cosZ·exp(−0.057/cosZ), 0 at night."""
    cz = np.asarray(cos_zenith, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ghi = 1098.0 * cz * np.exp(-0.057 / np.where(cz > 0, cz, np.nan))
    return np.where(cz > 0, np.nan_to_num(ghi, nan=0.0), 0.0)


# ── wind: two-point shear fit with fallback hierarchy ────────────────────────
def hub_wind_speed(v_low: pd.Series, h_low: float,
                   v_high: pd.Series | None, h_high: float | None,
                   hub_height: float, alpha_fallback: float = ALPHA_DEFAULT):
    """
    (ws_hub, alpha_used, method) — per-row values; `method` names how each
    row was computed (no silent fallbacks):

      fitted_power_law     α fit from the two heights, extrapolated to hub
      log_interp           hub lies BETWEEN the heights → log-height interp
      fixed_alpha_from_low degenerate shear layer (h_high ≤ h_low + 2 m)
      fixed_alpha_calm     near-calm lower anemometer (< 0.1 m/s)
      fixed_alpha_single   only one measurement height available
      at_hub_height        the measurement IS at hub height (±1 m)
    """
    vl = pd.to_numeric(v_low, errors="coerce").abs()
    n = len(vl)
    alpha = pd.Series(np.nan, index=vl.index)
    method = pd.Series("", index=vl.index, dtype="object")

    if v_high is None or h_high is None:
        if abs(h_low - hub_height) <= 1.0:
            return vl.copy(), pd.Series(0.0, index=vl.index), \
                pd.Series("at_hub_height", index=vl.index, dtype="object")
        ws = vl * (hub_height / h_low) ** alpha_fallback
        alpha[:] = alpha_fallback
        method[:] = "fixed_alpha_single"
        return ws, alpha, method

    vh = pd.to_numeric(v_high, errors="coerce").abs()

    if h_high <= h_low + 2.0:
        # No meaningful shear layer between the two heights.
        ws = vl * (hub_height / h_low) ** alpha_fallback
        alpha[:] = alpha_fallback
        method[:] = "fixed_alpha_from_low"
        return ws, alpha, method

    calm = vl < 0.1
    with np.errstate(divide="ignore", invalid="ignore"):
        a_fit = np.log(vh / vl) / np.log(h_high / h_low)
    a_fit = pd.Series(a_fit, index=vl.index).clip(ALPHA_MIN, ALPHA_MAX)
    a_fit = a_fit.where(~calm & vh.notna() & vl.notna(), alpha_fallback)

    if hub_height >= h_high:
        ws = vh * (hub_height / h_high) ** a_fit
        method[:] = "fitted_power_law"
    elif hub_height <= h_low:
        ws = vl * (hub_height / h_low) ** a_fit
        method[:] = "fitted_power_law"
    else:
        # Hub between the two heights: log-height linear interpolation.
        frac = (np.log(hub_height) - np.log(h_low)) / (np.log(h_high) - np.log(h_low))
        ws = vl + frac * (vh - vl)
        method[:] = "log_interp"

    ws = ws.where(~calm, vh * (hub_height / h_high) ** alpha_fallback)
    method = method.where(~calm, "fixed_alpha_calm")
    alpha = a_fit
    return ws, alpha, method


# ── apply (executor) ─────────────────────────────────────────────────────────
def _flag(df: pd.DataFrame, col: str, mask: pd.Series) -> pd.DataFrame:
    name = f"{col}__was_implausible"
    prev = (df[name].astype(bool) if name in df.columns
            else pd.Series(False, index=df.index))
    df[name] = (prev | mask.fillna(False)).astype(int)
    return df


def apply_ts_physics_action(df: pd.DataFrame, column: str | None, action: str,
                            params: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Same contract as apply_action: (df, before, after)."""
    params = params or {}
    df = df.copy()
    before = {"columns": int(df.shape[1])}

    def need(key: str) -> str:
        c = params.get(key)
        if not c or c not in df.columns:
            raise ValueError(f"{action} needs params.{key} naming an existing "
                             f"column (got {c!r}).")
        return c

    if action == "ts_wind_hub_speed":
        v_low = need("v_low_col")
        h_low = float(params["h_low"])
        v_high_col = params.get("v_high_col")
        v_high = df[v_high_col] if v_high_col else None
        h_high = float(params["h_high"]) if params.get("h_high") else None
        hub = float(params["hub_height"])
        out = params.get("out_col") or f"ws{int(round(hub))}"
        ws, alpha, method = hub_wind_speed(
            df[v_low], h_low, v_high, h_high, hub,
            float(params.get("alpha_fallback", ALPHA_DEFAULT)))
        df[out] = ws
        df[f"{out}_alpha"] = alpha
        df[f"{out}_method"] = method
        counts = method.value_counts().to_dict()
        after = {"columns": int(df.shape[1]),
                 "added": [out, f"{out}_alpha", f"{out}_method"],
                 "method_counts": {str(k): int(v) for k, v in counts.items()},
                 "note": f"hub height {hub:g} m; α clamped to "
                         f"[{ALPHA_MIN}, {ALPHA_MAX}]"}
        return df, before, after

    if action == "ts_wind_features":
        ws_col = need("wind_speed_col")
        ws = pd.to_numeric(df[ws_col], errors="coerce").abs()
        added, notes = [], []

        temp_col = params.get("temperature_col")
        pres_col = params.get("pressure_col")
        if temp_col and temp_col in df.columns:
            t_k, t_note = temperature_to_kelvin(df[temp_col])
            if pres_col and pres_col in df.columns:
                p_pa, p_note = pressure_to_pa(df[pres_col])
                notes.append(f"ρ = p/(R·T): {t_note}, {p_note}")
            else:
                p_pa = pd.Series(P_STD_PA, index=df.index)
                notes.append(f"ρ = p/(R·T): {t_note}, pressure not mapped → "
                             f"ISA standard {P_STD_PA:.0f} Pa")
            rho = p_pa / (R_DRY * t_k)
        else:
            rho = pd.Series(RHO_0, index=df.index)
            notes.append(f"no temperature mapped → ρ fixed at ISA {RHO_0} kg/m³")
        df[f"{ws_col}_rho"] = rho
        added.append(f"{ws_col}_rho")

        df[f"{ws_col}_cubed"] = ws ** 3
        # ½·ρ·v³ = kinetic power flux through 1 m² of rotor area.
        df[f"{ws_col}_specific_power"] = 0.5 * rho * ws ** 3
        added += [f"{ws_col}_cubed", f"{ws_col}_specific_power"]

        cut_in = float(params.get("cut_in", CUT_IN_DEFAULT))
        rated_ws = float(params.get("rated_ws", RATED_WS_DEFAULT))
        cut_out = float(params.get("cut_out", CUT_OUT_DEFAULT))
        region = pd.Series(
            np.select(
                [ws < cut_in, ws < rated_ws, ws <= cut_out],
                ["below_cut_in", "partial", "rated"], default="above_cut_out"),
            index=df.index)
        region = region.where(ws.notna())
        df[f"{ws_col}_region"] = region
        added.append(f"{ws_col}_region")
        notes.append(f"regions from cut-in {cut_in:g} / rated {rated_ws:g} / "
                     f"cut-out {cut_out:g} m/s (turbine parameters — replace "
                     f"defaults with the datasheet's)")
        after = {"columns": int(df.shape[1]), "added": added,
                 "note": "; ".join(notes)}
        return df, before, after

    if action == "ts_solar_geometry":
        tcol = need("time_column")
        if not pd.api.types.is_datetime64_any_dtype(df[tcol]):
            raise ValueError(f"'{tcol}' is not datetime — execute the Time "
                             f"Index stage first.")
        utc, tz_note = to_utc_naive(df[tcol], params.get("utc_offset_hours"))
        elev, cos_z = solar_position(utc, float(params["latitude"]),
                                     float(params["longitude"]))
        df[f"{tcol}_sun_elevation"] = elev
        df[f"{tcol}_cos_zenith"] = np.clip(cos_z, 0.0, None)
        df[f"{tcol}_is_day"] = (elev > 0).astype(int)
        after = {"columns": int(df.shape[1]),
                 "added": [f"{tcol}_sun_elevation", f"{tcol}_cos_zenith",
                           f"{tcol}_is_day"],
                 "note": f"NOAA closed-form solar position; clock: {tz_note}"}
        return df, before, after

    if action == "ts_solar_clearsky":
        ghi_col = need("ghi_col")
        elev_col = need("elevation_col")
        cosz_col = need("cos_zenith_col")
        ghi = pd.to_numeric(df[ghi_col], errors="coerce")
        ghi_cs = haurwitz_ghi(df[cosz_col].to_numpy(dtype="float64"))
        df[f"{ghi_col}_clearsky"] = ghi_cs
        elev = pd.to_numeric(df[elev_col], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            kt = ghi / pd.Series(ghi_cs, index=df.index)
        kt = kt.where((elev >= KT_MIN_ELEVATION_DEG) & (ghi_cs > 1.0))
        df[f"{ghi_col}_kt"] = kt
        after = {"columns": int(df.shape[1]),
                 "added": [f"{ghi_col}_clearsky", f"{ghi_col}_kt"],
                 "n_kt_defined": int(kt.notna().sum()),
                 "note": f"Haurwitz clear-sky model; kt only where the sun is "
                         f"≥ {KT_MIN_ELEVATION_DEG:g}° up (grazing-angle "
                         f"ratios are numerically meaningless)"}
        return df, before, after

    if action == "ts_solar_cell_temp":
        temp_col = need("temperature_col")
        ghi_col = need("ghi_col")
        t_k, t_note = temperature_to_kelvin(df[temp_col])
        t_c = t_k - 273.15
        ghi = pd.to_numeric(df[ghi_col], errors="coerce").clip(lower=0)
        noct = float(params.get("noct_c", NOCT_DEFAULT_C))
        df[f"{temp_col}_cell"] = t_c + (noct - 20.0) / NOCT_REF_IRRAD * ghi
        after = {"columns": int(df.shape[1]), "added": [f"{temp_col}_cell"],
                 "note": f"NOCT model, NOCT {noct:g} °C at "
                         f"{NOCT_REF_IRRAD:.0f} W/m² ({t_note}); a module "
                         f"datasheet NOCT replaces the default"}
        return df, before, after

    if action == "ts_physics_qc":
        power_col = need("power_col")
        power = pd.to_numeric(df[power_col], errors="coerce")
        rated = params.get("rated_kw")
        checks = {}
        skipped = []

        elev_col = params.get("elevation_col")
        if elev_col:
            if elev_col in df.columns:
                night = (pd.to_numeric(df[elev_col], errors="coerce") < 0)
                thresh = 0.01 * float(rated) if rated else 0.0
                mask = night & (power > thresh)
                df = _flag(df, power_col, mask)
                checks["night_production"] = int(mask.sum())
            else:
                skipped.append(f"night check: '{elev_col}' missing — the "
                               f"solar-geometry step was not applied")

        if rated:
            mask = power > 1.05 * float(rated)   # 5% headroom for metering
            df = _flag(df, power_col, mask)
            checks["above_rated"] = int(mask.sum())

        ws_col = params.get("wind_speed_col")
        if ws_col:
            if ws_col in df.columns:
                ws = pd.to_numeric(df[ws_col], errors="coerce")
                cut_in = float(params.get("cut_in", CUT_IN_DEFAULT))
                thresh = 0.02 * float(rated) if rated else 0.0
                mask = (ws < cut_in) & (power > thresh)
                df = _flag(df, power_col, mask)
                checks["production_at_calm"] = int(mask.sum())
            else:
                skipped.append(f"calm check: '{ws_col}' missing")

        if not checks:
            # A skipped prerequisite degrades with the reason, never a crash.
            return df, before, {
                "columns": int(df.shape[1]), "n_flagged": 0,
                "skipped_reason": "; ".join(skipped) or
                                  "no check had its inputs available",
            }
        flag_col = f"{power_col}__was_implausible"
        total = int(df[flag_col].sum()) if flag_col in df.columns else 0
        after = {"columns": int(df.shape[1]), "checks": checks,
                 "flag_column": flag_col,
                 "n_flagged": total,
                 "note": "values flagged, never altered — review them in the "
                         "outlier stage or mask by override"}
        if skipped:
            after["skipped"] = skipped
        return df, before, after

    raise ValueError(f"Unknown physics action '{action}'.")
