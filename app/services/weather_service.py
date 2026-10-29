"""
Farm layout + weather connectors (Open-Meteo).

Farm layout
-----------
A farm is a list of assets (turbine / inverter positions) with per-asset
facts: coordinates, rated capacity, hub height or panel tilt/azimuth. It is
validated here, stored on job.ts_meta["farm"], and summarised with computed
numbers (span, approximate weather-model grid cells covered) — a farm that
spans several 9-km cells genuinely sees different weather per asset, which
is the whole reason per-asset fetching exists.

Weather fetching
----------------
Two Open-Meteo hosts, chosen by `source`:

  * "archive" → historical-forecast-api.open-meteo.com — PAST FORECASTS.
    This is the training source: a model trained on cleaned reanalysis would
    see better weather inputs in training than production ever provides
    (train/serve skew); archived forecasts match what the live system will
    actually receive.
  * "live"    → api.open-meteo.com — the current forecast, for operations.

Disclosures baked into the audit record:
  * requested vs API-returned coordinates + elevation per asset,
  * the 15-minutely values of hourly-native models (ECMWF) are TEMPORAL
    INTERPOLATIONS by the provider, not model output,
  * the model id actually used (Open-Meteo's catalog names change; the id is
    a parameter, never assumed).

The merge into the working dataset is a versioned snapshot with a
TransformationLog row (action "weather_fetch") carrying the full request and
match-rate arithmetic — and the pipeline.py export marks the step as
network-dependent instead of silently dropping it.

All HTTP goes through `_http_get_json`, which tests monkeypatch.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.snapshot import TransformationLog
from app.services.versioning_service import load_active_dataframe, commit_dataframe

log = get_logger(__name__)

_LIVE_HOST = "https://api.open-meteo.com/v1/forecast"
_ARCHIVE_HOST = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Open-Meteo's model catalog changes; this default names their ECMWF IFS
# 0.25° feed. Pass the id your use case needs (e.g. a finer ECMWF variant if
# the catalog offers one) — the response's model id is recorded either way.
DEFAULT_MODEL = "ecmwf_ifs025"

# Default variables per domain — a starting set, always overridable and
# always recorded in the audit log.
_DOMAIN_VARIABLES = {
    "wind": ["wind_speed_10m", "wind_speed_100m", "temperature_2m",
             "surface_pressure"],
    "solar": ["shortwave_radiation", "direct_radiation", "diffuse_radiation",
              "temperature_2m", "cloud_cover"],
}

# Per-asset columns are emitted only up to this many assets — beyond that,
# 5 variables × N assets floods the frame; the capacity-weighted farm
# aggregate is always emitted. Override with per_asset=True/False.
_PER_ASSET_MAX = 8

_MAX_ASSETS = 500
_MAX_SPAN_KM = 500.0     # farms are big; continents are a coordinate typo


def _http_get_json(url: str, params: dict) -> dict:
    """The single network touchpoint (tests monkeypatch this)."""
    import requests
    r = requests.get(url, params=params, timeout=60)
    try:
        body = r.json()
    except Exception:  # noqa: BLE001
        r.raise_for_status()
        raise ValueError(f"Open-Meteo returned non-JSON (HTTP {r.status_code}).")
    if r.status_code != 200 or body.get("error"):
        raise ValueError(
            f"Open-Meteo request failed (HTTP {r.status_code}): "
            f"{body.get('reason', 'no reason given')}"
        )
    return body


# ── farm layout ──────────────────────────────────────────────────────────────
def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def farm_summary(assets: list[dict], grid_km: float = 9.0) -> dict:
    """Computed farm facts, including how many weather-model grid cells (at a
    STATED spacing, default 9 km) the assets span — >1 cell is the measured
    argument for per-asset weather."""
    lats = [a["latitude"] for a in assets]
    lons = [a["longitude"] for a in assets]
    span = _haversine_km(min(lats), min(lons), max(lats), max(lons))
    dlat = grid_km / 111.32
    cells = set()
    for a in assets:
        dlon = grid_km / (111.32 * max(0.1, math.cos(math.radians(a["latitude"]))))
        cells.add((round(a["latitude"] / dlat), round(a["longitude"] / dlon)))
    return {
        "n_assets": len(assets),
        "total_rated_kw": round(sum(a.get("rated_kw") or 0 for a in assets), 3),
        "centroid": [round(float(np.mean(lats)), 5), round(float(np.mean(lons)), 5)],
        "bbox": [min(lats), min(lons), max(lats), max(lons)],
        "span_km": round(span, 2),
        "grid_cells_at_spacing": len(cells),
        "grid_spacing_km": grid_km,
    }


def set_farm(job: PipelineJob, db: Session, farm: dict) -> dict:
    """Validate and store the farm layout; returns the stored record."""
    assets = farm.get("assets") or []
    if not assets:
        raise ValueError("farm.assets must list at least one asset.")
    if len(assets) > _MAX_ASSETS:
        raise ValueError(f"{len(assets)} assets exceeds the {_MAX_ASSETS} cap.")
    seen = set()
    for i, a in enumerate(assets):
        aid = str(a.get("id") or "").strip()
        if not aid:
            raise ValueError(f"assets[{i}] needs an id.")
        if aid in seen:
            raise ValueError(f"Duplicate asset id '{aid}'.")
        seen.add(aid)
        lat, lon = a.get("latitude"), a.get("longitude")
        if lat is None or lon is None or not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            raise ValueError(f"Asset '{aid}': implausible coordinates "
                             f"({lat}, {lon}).")
        if a.get("rated_kw") is not None and a["rated_kw"] <= 0:
            raise ValueError(f"Asset '{aid}': rated_kw must be > 0.")

    summary = farm_summary(assets, float(farm.get("grid_spacing_km") or 9.0))
    if summary["span_km"] > _MAX_SPAN_KM:
        raise ValueError(
            f"Assets span {summary['span_km']:.0f} km — more than "
            f"{_MAX_SPAN_KM:.0f} km apart is almost certainly a coordinate "
            f"typo, not one farm."
        )

    record = {"name": farm.get("name") or "farm",
              "assets": assets, "summary": summary}
    meta = dict(job.ts_meta or {})
    meta["farm"] = record
    job.ts_meta = meta
    flag_modified(job, "ts_meta")
    db.commit()
    log.info(f"Farm stored for {job.id[:8]}: {summary['n_assets']} asset(s), "
             f"{summary['span_km']} km span, "
             f"{summary['grid_cells_at_spacing']} grid cell(s) at "
             f"{summary['grid_spacing_km']} km.")
    return record


# ── Open-Meteo fetch ─────────────────────────────────────────────────────────
def _fetch_point(host: str, lat: float, lon: float, start: str, end: str,
                 variables: list[str], model: str, granularity: str) -> dict:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        granularity: ",".join(variables),
        "models": model,
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    body = _http_get_json(host, params)
    block = body.get(granularity)
    if not block or "time" not in block:
        raise ValueError(
            f"Open-Meteo returned no '{granularity}' block for model "
            f"'{model}' — the model may not serve this granularity or "
            f"variable set; try granularity='hourly'."
        )
    frame = pd.DataFrame({"time": pd.to_datetime(block["time"])})
    for v in variables:
        frame[v] = pd.to_numeric(pd.Series(block.get(v)), errors="coerce")
    return {
        "frame": frame,
        "returned_lat": body.get("latitude"),
        "returned_lon": body.get("longitude"),
        "elevation": body.get("elevation"),
    }


def fetch_farm_weather(
    job: PipelineJob,
    db: Session,
    *,
    start: str,
    end: str,
    source: str = "archive",
    variables: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    granularity: str = "minutely_15",
    per_asset: bool | None = None,
    utc_offset_hours: float | None = None,
    merge: bool = True,
) -> dict:
    """
    Fetch weather for every farm asset and (by default) merge it into the
    working dataset as a versioned, audited transformation. Returns a report
    with per-asset coordinate disclosures and the merge arithmetic.
    """
    if source not in ("archive", "live"):
        raise ValueError("source must be 'archive' (historical forecasts — "
                         "the training source) or 'live'.")
    if granularity not in ("minutely_15", "hourly"):
        raise ValueError("granularity must be 'minutely_15' or 'hourly'.")

    meta = job.ts_meta or {}
    physics = meta.get("physics") or {}
    farm = meta.get("farm")
    if not farm:
        # Single-site fallback: the physics config's coordinates become a
        # one-asset farm, disclosed as such.
        if physics.get("latitude") is not None and physics.get("longitude") is not None:
            farm = {"name": "site (from physics config)",
                    "assets": [{"id": "site",
                                "latitude": physics["latitude"],
                                "longitude": physics["longitude"],
                                "rated_kw": physics.get("rated_kw") or 1.0}],
                    "summary": None}
        else:
            raise ValueError(
                "No farm layout stored and no coordinates in the physics "
                "config. POST /datasets/{id}/farm (or session.farm(...)) "
                "first."
            )

    domain = (physics.get("domain") or "wind")
    variables = variables or _DOMAIN_VARIABLES.get(domain, _DOMAIN_VARIABLES["wind"])
    assets = farm["assets"]
    if per_asset is None:
        per_asset = len(assets) <= _PER_ASSET_MAX

    host = _ARCHIVE_HOST if source == "archive" else _LIVE_HOST
    per_asset_meta = []
    frames = {}
    for a in assets:
        got = _fetch_point(host, a["latitude"], a["longitude"], start, end,
                           variables, model, granularity)
        frames[a["id"]] = got["frame"]
        moved_km = (_haversine_km(a["latitude"], a["longitude"],
                                  got["returned_lat"], got["returned_lon"])
                    if got["returned_lat"] is not None else None)
        per_asset_meta.append({
            "id": a["id"],
            "requested": [a["latitude"], a["longitude"]],
            "returned": [got["returned_lat"], got["returned_lon"]],
            "moved_km": round(moved_km, 3) if moved_km is not None else None,
            "elevation_m": got["elevation"],
            "rows": int(len(got["frame"])),
        })

    # ── combine: per-asset columns + capacity-weighted farm aggregate ───────
    base_time = frames[assets[0]["id"]]["time"]
    wx = pd.DataFrame({"time": base_time})
    weights = np.array([float(a.get("rated_kw") or 1.0) for a in assets])
    weights = weights / weights.sum()
    for v in variables:
        stack = np.column_stack([
            frames[a["id"]][v].reindex(range(len(base_time))).to_numpy(dtype="float64")
            for a in assets
        ])
        with np.errstate(invalid="ignore"):
            wx[f"wx_{v}"] = np.nansum(stack * weights, axis=1) / np.nansum(
                np.where(~np.isnan(stack), weights, 0.0), axis=1)
        if per_asset and len(assets) > 1:
            for j, a in enumerate(assets):
                wx[f"wx_{v}__{a['id']}"] = stack[:, j]

    interp_note = (
        "minutely_15 values of hourly-native models (ECMWF) are TEMPORAL "
        "INTERPOLATIONS by Open-Meteo, not model output"
        if granularity == "minutely_15" else "hourly model output"
    )
    report: dict = {
        "provider": "open-meteo",
        "host": host,
        "source": source,
        "source_note": ("archived past forecasts — the training source (a "
                        "model trained on cleaned reanalysis would see better "
                        "inputs than production provides)" if source == "archive"
                        else "current live forecast"),
        "model": model,
        "granularity": granularity,
        "granularity_note": interp_note,
        "variables": variables,
        "aggregate": ("capacity-weighted mean across "
                      f"{len(assets)} asset(s)"),
        "per_asset_columns": bool(per_asset and len(assets) > 1),
        "assets": per_asset_meta,
        "weather_rows": int(len(wx)),
        "columns": [c for c in wx.columns if c != "time"],
    }

    if not merge:
        report["frame"] = wx
        return report

    # ── merge into the working dataset ──────────────────────────────────────
    tcol = meta.get("time_column")
    if not tcol:
        raise ValueError("Run and execute the Time Index stage first — the "
                         "merge needs the designated time column.")
    df = load_active_dataframe(job, db)
    if tcol not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError(f"Time column '{tcol}' is not datetime in the "
                         f"current data — execute the Time Index stage first.")

    if getattr(df[tcol].dtype, "tz", None) is not None:
        wx_t = wx["time"].dt.tz_localize("UTC")
        clock_note = "dataset is UTC-aware; weather joined in UTC"
    else:
        off = utc_offset_hours
        if off is None:
            off = physics.get("utc_offset_hours")
        if off is None:
            raise ValueError(
                "The dataset's timestamps carry no timezone — pass "
                "utc_offset_hours (their offset FROM UTC, e.g. IST = 5.5) so "
                "weather (UTC) lands on the right rows. Off-by-hours joins "
                "look plausible and are silently wrong."
            )
        wx_t = wx["time"] + pd.Timedelta(hours=float(off))
        clock_note = f"weather UTC + {float(off):g} h → dataset clock"

    wxm = wx.copy()
    wxm["time"] = wx_t
    existing = [c for c in wxm.columns if c != "time" and c in df.columns]
    if existing:
        raise ValueError(f"Weather columns already present: {existing[:5]} — "
                         f"undo the previous fetch or rename first.")
    merged = df.merge(wxm, how="left", left_on=tcol, right_on="time")
    merged = merged.drop(columns=["time"]) if "time" in merged.columns and "time" not in df.columns else merged
    n_matched = int(merged[f"wx_{variables[0]}"].notna().sum())
    report["merge"] = {
        "clock": clock_note,
        "dataset_rows": int(len(df)),
        "rows_matched": n_matched,
        "match_rate": round(n_matched / max(len(df), 1), 4),
    }

    snap = commit_dataframe(job, merged, "weather_fetch", db)
    tlog = TransformationLog(
        job_id=job.id, stage_name="weather_fetch", column_name=None,
        action="weather_fetch",
        params={k: report[k] for k in ("provider", "host", "source", "model",
                                       "granularity", "variables", "columns")},
        before_stats={"rows": int(len(df)), "columns": int(df.shape[1])},
        after_stats={"rows": int(len(merged)), "columns": int(merged.shape[1]),
                     "added": report["columns"], **report["merge"]},
        decided_by="user",
        snapshot_version=snap.version,
    )
    db.add(tlog)
    db.commit()
    report["snapshot_version"] = snap.version

    # Remember the fetch settings for repeatability.
    meta = dict(job.ts_meta or {})
    meta["weather"] = {k: report[k] for k in ("provider", "source", "model",
                                              "granularity", "variables")}
    job.ts_meta = meta
    flag_modified(job, "ts_meta")
    db.commit()

    log.info(f"Weather merged for {job.id[:8]}: {len(report['columns'])} "
             f"column(s), match {report['merge']['match_rate']:.1%}, "
             f"v{snap.version}.")
    return report
