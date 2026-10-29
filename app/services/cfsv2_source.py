"""
CFSv2 long-range wind source (16–30 day horizons) — optional extra.

The Open-Meteo ECMWF feed runs out around day 15. Beyond that the only
operational source with usable skill is a seasonal system; CFSv2's 6-hourly
flxf files carry 10 m U-wind plus the lowest-model-level U-wind and its
height, which supports the same two-height shear fit the physics stage uses.
This module generalises the single-point production script to MULTIPLE farm
assets with BILINEAR grid interpolation (the script used nearest-point).

Honesty labels carried on every result:
  * ~100 km effective resolution and 6-hourly steps — COARSE; per-asset
    bilinear values are horizontal interpolations of a coarse field, not
    local measurements.
  * |U|-only wind speed (flxf files carry no V component) — a LOWER BOUND.

Requires eccodes (GRIB decoding):  pip install prepro-auto[cfsv2]
Everything importable without it except the fetch itself, which raises with
that instruction.
"""

from __future__ import annotations

import numpy as np

BASE_URL = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/cfs/prod"

RESOLUTION_NOTE = ("CFSv2 flxf: ~100 km effective resolution, 6-hourly, "
                   "|U|-only wind (lower bound) — coarse long-range guidance, "
                   "not local measurement")


def bilinear_weights(lat: float, lon: float,
                     grid_lats: np.ndarray, grid_lons: np.ndarray):
    """
    (indices, weights) of the 4 grid nodes surrounding (lat, lon) on a
    regular grid, for bilinear interpolation. grid_lats/grid_lons are the
    SORTED unique axis values of the grid. Points outside the grid clamp to
    the nearest edge cell (weight collapses to the edge — disclosed by the
    zero-distance weights, not hidden).
    """
    glats = np.asarray(grid_lats, dtype="float64")
    glons = np.asarray(grid_lons, dtype="float64")
    lon = lon % 360.0 if glons.max() > 180.0 else lon

    i1 = int(np.clip(np.searchsorted(glats, lat), 1, len(glats) - 1))
    j1 = int(np.clip(np.searchsorted(glons, lon), 1, len(glons) - 1))
    i0, j0 = i1 - 1, j1 - 1
    la0, la1 = glats[i0], glats[i1]
    lo0, lo1 = glons[j0], glons[j1]
    ty = 0.0 if la1 == la0 else float(np.clip((lat - la0) / (la1 - la0), 0, 1))
    tx = 0.0 if lo1 == lo0 else float(np.clip((lon - lo0) / (lo1 - lo0), 0, 1))
    idx = [(i0, j0), (i0, j1), (i1, j0), (i1, j1)]
    w = np.array([(1 - ty) * (1 - tx), (1 - ty) * tx,
                  ty * (1 - tx), ty * tx], dtype="float64")
    return idx, w


def interpolate_field(values_2d: np.ndarray, grid_lats: np.ndarray,
                      grid_lons: np.ndarray, lat: float, lon: float) -> float:
    """Bilinear value of a 2-D field (lat × lon) at one point."""
    idx, w = bilinear_weights(lat, lon, grid_lats, grid_lons)
    vals = np.array([values_2d[i, j] for i, j in idx], dtype="float64")
    ok = ~np.isnan(vals)
    if not ok.any():
        return float("nan")
    return float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))


def _require_eccodes():
    try:
        import eccodes  # noqa: F401
        return eccodes
    except ImportError as e:
        raise ImportError(
            "CFSv2 GRIB decoding needs eccodes. Install the optional extra: "
            "pip install prepro-auto[cfsv2]"
        ) from e


def flxf_url(valid_time: str, member: str, init_time: str) -> str:
    """URL of one 6-hourly flxf GRIB2 file on NOMADS."""
    d, c = init_time[:8], init_time[8:10]
    return (f"{BASE_URL}/cfs.{d}/{c}/6hrly_grib_01/"
            f"flxf{valid_time}.{member}.{init_time}.grb2")


def fetch_cfsv2_wind(points: list[dict], init_time: str, forecast_days: int,
                     member: str = "01", hub_height: float = 120.0,
                     alpha_fallback: float = 0.14):
    """
    Download CFSv2 flxf files and return per-point hub-height wind speed via
    the two-height shear fit (10 m U + lowest-model-level U/height), one row
    per (valid_time, point id). Needs eccodes AND network — this is an
    operational helper, not part of the sealed cleaning path, and its output
    carries RESOLUTION_NOTE.
    """
    eccodes = _require_eccodes()   # noqa: F841 - fail fast with instructions
    import io as _io
    import tempfile
    import requests
    import pandas as pd
    from datetime import datetime, timedelta
    from app.preprocessing.ts_physics import hub_wind_speed

    t0 = datetime.strptime(init_time, "%Y%m%d%H")
    valid_times = [(t0 + timedelta(hours=h)).strftime("%Y%m%d%H")
                   for h in range(6, forecast_days * 24 + 1, 6)]
    rows = []
    targets = {("10u", "heightAboveGround", 10): "u10m",
               ("u", "hybrid", 1): "u_hyb",
               ("gh", "hybrid", 1): "gh_hyb"}

    for vt in valid_times:
        url = flxf_url(vt, member, init_time)
        r = requests.get(url, timeout=180)
        if r.status_code == 404:
            break              # run not (yet) on NOMADS — stop, don't invent
        r.raise_for_status()
        fields = _extract_fields(r.content, targets)
        if set(targets.values()) - set(fields):
            continue
        for p in points:
            u10 = interpolate_field(fields["u10m"]["values"],
                                    fields["u10m"]["lats"],
                                    fields["u10m"]["lons"],
                                    p["latitude"], p["longitude"])
            uh = interpolate_field(fields["u_hyb"]["values"],
                                   fields["u_hyb"]["lats"],
                                   fields["u_hyb"]["lons"],
                                   p["latitude"], p["longitude"])
            gh = interpolate_field(fields["gh_hyb"]["values"],
                                   fields["gh_hyb"]["lats"],
                                   fields["gh_hyb"]["lons"],
                                   p["latitude"], p["longitude"])
            ws, alpha, method = hub_wind_speed(
                pd.Series([abs(u10)]), 10.0, pd.Series([abs(uh)]),
                float(gh) if np.isfinite(gh) and gh > 0 else None,
                hub_height, alpha_fallback)
            rows.append({
                "valid_time": pd.Timestamp(datetime.strptime(vt, "%Y%m%d%H")),
                "asset_id": p["id"],
                "u10m_ms": round(abs(u10), 4),
                "u_hybrid_ms": round(abs(uh), 4),
                "gh_hybrid_m": round(float(gh), 1) if np.isfinite(gh) else None,
                f"ws{int(hub_height)}_ms": round(float(ws.iloc[0]), 4),
                "alpha": round(float(alpha.iloc[0]), 4),
                "method": method.iloc[0],
            })
    out = pd.DataFrame(rows)
    out.attrs["note"] = RESOLUTION_NOTE
    return out


def _extract_fields(grib_bytes: bytes, targets: dict) -> dict:
    """Decode the target fields of one GRIB2 file into 2-D grids."""
    eccodes = _require_eccodes()
    import io as _io
    out: dict = {}
    f = _io.BytesIO(grib_bytes)
    while len(out) < len(targets):
        h = eccodes.codes_grib_new_from_file(f)
        if h is None:
            break
        try:
            key = (eccodes.codes_get(h, "shortName"),
                   eccodes.codes_get(h, "typeOfLevel"),
                   eccodes.codes_get(h, "level"))
            label = targets.get(key)
            if label is None or label in out:
                continue
            lats = np.array(eccodes.codes_get_array(h, "distinctLatitudes"))
            lons = np.array(eccodes.codes_get_array(h, "distinctLongitudes"))
            vals = np.array(eccodes.codes_get_array(h, "values"))
            order = np.argsort(lats)
            grid = vals.reshape(len(lats), len(lons))[order, :]
            out[label] = {"values": grid, "lats": lats[order], "lons": lons}
        finally:
            eccodes.codes_release(h)
    return out
