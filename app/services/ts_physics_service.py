"""
Physics stage service (time-series jobs; wind or solar domain).

Unlike the other stages, physics needs SITE FACTS the data cannot supply —
hub height, latitude/longitude, rated capacity, which clock the timestamps
are on. They arrive in the stage request, are validated here, and persist on
job.ts_meta["physics"] so re-runs, the notebook, and the weather connector
(T6) reuse them.

Column mapping is suggested from evidence (name patterns + the share of
values inside the physically plausible range for each role) and every
suggestion's evidence is repeated on the card; the caller can override any
mapping. Cards are additive feature cards (values never altered) except the
QC card, which flags implausible values in a shadow column that the
time-series quality score counts.
"""

from __future__ import annotations

import re

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.services.decision_evidence import capture_card_evidence, delete_card_evidence
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.services.profiling_service import load_active_and_sync_profile
from app.services.missing_value_service import _require_ts_ready
from app.preprocessing.ts_physics import (
    ALPHA_DEFAULT, CUT_IN_DEFAULT, RATED_WS_DEFAULT, CUT_OUT_DEFAULT,
    NOCT_DEFAULT_C,
)

log = get_logger(__name__)

STAGE_NAME = "ts_physics"

# Role detection: the column NAME must match the role's pattern AND ≥ 70% of
# its values must sit in the physically plausible range. Range evidence alone
# is not enough — a temperature column lives comfortably inside the wind-speed
# range, so nameless matching would mis-map; odd names are handled by the
# explicit columns.{role} override. Both signals are cited on the card.
_ROLES = {
    "wind_speed": {"pattern": r"wind|ws\d*|speed",
                   "range": (0.0, 45.0), "unit": "m/s"},
    "temperature": {"pattern": r"temp|t2m|tamb",
                    "range": (-40.0, 60.0), "unit": "°C"},
    "pressure": {"pattern": r"pres|baro",
                 "range": (800.0, 1100.0), "unit": "hPa"},
    "ghi": {"pattern": r"ghi|irrad|radiat|solar",
            "range": (0.0, 1500.0), "unit": "W/m²"},
    "power": {"pattern": r"power|gen|inj|output|kw|mw|prod",
              "range": (-1e9, 1e9), "unit": "kW"},
}
_MIN_IN_RANGE = 0.70


def _conf(x: float) -> float:
    return round(max(0.50, min(0.95, x)), 2)


def detect_role_columns(df: pd.DataFrame, tcol: str) -> dict:
    """{role: {column, name_hit, in_range_share}} — best candidate per role."""
    out: dict = {}
    for role, spec in _ROLES.items():
        pat = re.compile(spec["pattern"], re.IGNORECASE)
        lo, hi = spec["range"]
        best = None
        for col in df.columns:
            c = str(col)
            if col == tcol or "__was_" in c or "__fc_" in c \
                    or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            name_hit = bool(pat.search(c))
            if not name_hit:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) < 30:
                continue
            share = float(((vals >= lo) & (vals <= hi)).mean())
            if share < _MIN_IN_RANGE:
                continue
            if best is None or share > best["score"]:
                best = {"column": c, "name_hit": True,
                        "in_range_share": round(share, 4), "score": share}
        if best:
            best.pop("score")
            out[role] = best
    return out


def _evidence(role: str, m: dict | None, overridden: bool) -> str:
    if m is None:
        return f"{role}: not found"
    src = "named by you" if overridden else (
        f"name matches /{_ROLES[role]['pattern']}/i" if m.get("name_hit")
        else "name does not match; range evidence alone")
    return (f"{role} → '{m['column']}' ({src}; "
            f"{m['in_range_share']:.0%} of values within the plausible "
            f"{_ROLES[role]['unit']} range)")


def run_ts_physics_stage(
    job_id: str,
    db: Session,
    config: dict,
    auto_approve_threshold: float = 0.90,
) -> list[DecisionCard]:
    """Validate the site config, map columns, create physics cards."""
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError(
            "The physics stage only applies to time-series jobs; this job "
            f"was uploaded as '{job.dataset_type or 'tabular'}'."
        )

    # No config in the request → reuse the stored one (set on a previous run),
    # so re-runs and the workbench's generic stage flow work after the first
    # configuration.
    if not config:
        stored = (job.ts_meta or {}).get("physics")
        if not stored:
            raise ValueError(
                "The physics stage needs a site configuration first "
                "(domain, and e.g. hub_height / latitude / longitude / "
                "rated_kw). Configure it in the Physics tab or POST a config "
                "body once — it is then stored and reused."
            )
        config = dict(stored)
        # The stored resolved mapping becomes explicit overrides.
        if config.get("columns"):
            config["columns"] = dict(config["columns"])

    domain = (config.get("domain") or "").lower()
    if domain not in ("wind", "solar"):
        raise ValueError("config.domain must be 'wind' or 'solar'.")

    for card in db.scalars(
        select(DecisionCard).where(DecisionCard.job_id == job_id,
                                   DecisionCard.stage_name == STAGE_NAME)
    ).all():
        delete_card_evidence(card)
        db.delete(card)
    db.commit()

    df = load_active_and_sync_profile(job, db)
    tcol = _require_ts_ready(job, df)

    # Column mapping: detection, then explicit overrides win.
    detected = detect_role_columns(df, tcol)
    overrides = config.get("columns") or {}
    mapping: dict = {}
    overridden: dict = {}
    for role in _ROLES:
        if role in overrides:
            c = overrides[role]
            if c not in df.columns:
                raise ValueError(f"columns.{role} = '{c}' is not a column of "
                                 f"the current dataset.")
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise ValueError(f"columns.{role} = '{c}' is not numeric.")
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            lo, hi = _ROLES[role]["range"]
            share = float(((vals >= lo) & (vals <= hi)).mean()) if len(vals) else 0.0
            mapping[role] = {"column": c, "name_hit": True,
                             "in_range_share": round(share, 4)}
            overridden[role] = True
        elif role in detected:
            mapping[role] = detected[role]
            overridden[role] = False

    created: list[DecisionCard] = []

    # Execution applies cards in created_at order; same-transaction clock
    # collisions could reorder them, and order is load-bearing here (the QC
    # card reads the geometry card's elevation column) — so explicit offsets.
    from datetime import datetime, timedelta, timezone as _tz
    t0 = datetime.now(_tz.utc)

    def add(card: DecisionCard, auto_allowed: bool = True) -> None:
        card.created_at = t0 + timedelta(microseconds=len(created))
        auto = auto_allowed and card.confidence >= auto_approve_threshold
        card.status = (DecisionStatus.AUTO_APPROVED if auto
                       else DecisionStatus.PENDING)
        db.add(card)
        created.append(card)

    rated_kw = config.get("rated_kw")

    if domain == "wind":
        created += _wind_cards(job, df, tcol, mapping, overridden, config, add)
    else:
        created += _solar_cards(job, df, tcol, mapping, overridden, config, add)

    # QC card (both domains) — needs a power column and at least one check.
    if "power" in mapping:
        checks, params = [], {"power_col": mapping["power"]["column"]}
        if rated_kw:
            params["rated_kw"] = float(rated_kw)
            checks.append(f"power above 105% of rated ({float(rated_kw):g} kW)")
        if domain == "solar":
            elev_col = f"{tcol}_sun_elevation"
            params["elevation_col"] = elev_col
            checks.append("production while the sun is below the horizon "
                          "(uses the geometry card's elevation — approve it "
                          "first)")
        if domain == "wind" and "wind_speed" in mapping:
            params["wind_speed_col"] = mapping["wind_speed"]["column"]
            params["cut_in"] = float(config.get("cut_in", CUT_IN_DEFAULT))
            checks.append(f"production above 2% of rated at wind below "
                          f"cut-in ({params['cut_in']:g} m/s)")
        if checks:
            conf = _conf(0.60 + 0.10 * len(checks))
            add(DecisionCard(
                job_id=job.id, stage_name=STAGE_NAME,
                column_name=mapping["power"]["column"], confidence=conf,
                finding=(
                    f"Physics plausibility checks for "
                    f"'{mapping['power']['column']}' "
                    f"({_evidence('power', mapping['power'], overridden.get('power', False))}): "
                    + "; ".join(checks) + "."
                ),
                recommendation="ts_physics_qc",
                recommendation_label="Flag physically implausible power values",
                business_impact=(
                    "Values are FLAGGED in a shadow column, never altered — "
                    "the time-series quality score counts them and the "
                    "outlier stage is where you decide their fate. Night "
                    "production usually means a timezone or metering offset; "
                    "above-rated usually means a unit mix-up."
                ),
                alternatives=[],
                params={**params, "issue_count": 0},
            ), auto_allowed=False)   # QC verdicts deserve human eyes

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)

    # Persist the site facts for re-runs, the notebook, and T6.
    meta = dict(job.ts_meta or {})
    meta["physics"] = {
        "domain": domain,
        **{k: config[k] for k in ("latitude", "longitude", "hub_height",
                                  "rated_kw", "utc_offset_hours", "cut_in",
                                  "rated_ws", "cut_out", "noct_c",
                                  "alpha_fallback", "wind_speeds")
           if config.get(k) is not None},
        "columns": {r: m["column"] for r, m in mapping.items()},
    }
    job.ts_meta = meta
    flag_modified(job, "ts_meta")
    db.commit()

    pairs = ", ".join(f"{r}->{m['column']}" for r, m in mapping.items())
    log.info(f"Physics stage ({domain}) for {job_id[:8]}: {len(created)} "
             f"cards; mapping [{pairs}]")
    return created


def _wind_cards(job, df, tcol, mapping, overridden, config, add) -> list:
    """Wind-domain cards. Returns [] — cards are added via add()."""
    if "wind_speed" not in mapping:
        raise ValueError(
            "Wind physics needs a wind-speed column. None was detected "
            "(name matching /wind|ws|speed/i with ≥70% of values in "
            "0–45 m/s) — pass columns.wind_speed explicitly."
        )
    ws = mapping["wind_speed"]
    speeds = config.get("wind_speeds") or []   # [{column, height_m}]
    hub = config.get("hub_height")

    # ── hub-height extrapolation (only when heights are known) ──────────────
    if hub and speeds:
        for s in speeds:
            if s.get("column") not in df.columns:
                raise ValueError(f"wind_speeds column '{s.get('column')}' not "
                                 f"in the dataset.")
            if not s.get("height_m"):
                raise ValueError("every wind_speeds entry needs height_m.")
        speeds = sorted(speeds, key=lambda s: float(s["height_m"]))
        low = speeds[0]
        high = speeds[-1] if len(speeds) > 1 else None
        two = high is not None and float(high["height_m"]) > float(low["height_m"])
        params = {
            "v_low_col": low["column"], "h_low": float(low["height_m"]),
            "hub_height": float(hub),
            "alpha_fallback": float(config.get("alpha_fallback", ALPHA_DEFAULT)),
        }
        if two:
            params["v_high_col"] = high["column"]
            params["h_high"] = float(high["height_m"])
            method_txt = (
                f"per-timestep shear fit from {low['height_m']:g} m and "
                f"{high['height_m']:g} m (α clamped to [0, 0.5]); fallback "
                f"hierarchy: degenerate layer → fixed α from the low level, "
                f"near-calm → fixed α from the high level"
            )
            conf = _conf(0.80)
        else:
            method_txt = (
                f"single height {low['height_m']:g} m → fixed "
                f"α = {params['alpha_fallback']:g} power law (one height "
                f"cannot fit the shear; add a second measurement height for "
                f"the per-timestep fit)"
            )
            conf = _conf(0.62)
        add(DecisionCard(
            job_id=job.id, stage_name=STAGE_NAME,
            column_name=low["column"], confidence=conf,
            finding=(
                f"Hub height {float(hub):g} m; {method_txt}. Measurement "
                f"heights configured: "
                + ", ".join(f"'{s['column']}' at {float(s['height_m']):g} m"
                            for s in speeds) + "."
            ),
            recommendation="ts_wind_hub_speed",
            recommendation_label=(
                f"Compute ws{int(round(float(hub)))} (+ per-row α and method "
                f"columns)"
            ),
            business_impact=(
                "Wind power scales with the CUBE of hub-height speed, so the "
                "extrapolation quality dominates every downstream feature. "
                "Every row records WHICH method produced it — no silent "
                "fallbacks."
            ),
            alternatives=[],
            params={**params, "issue_count": 3},
        ))

    # ── density / v³ / regions ──────────────────────────────────────────────
    ev = [_evidence("wind_speed", ws, overridden.get("wind_speed", False))]
    for role in ("temperature", "pressure"):
        if role in mapping:
            ev.append(_evidence(role, mapping[role], overridden.get(role, False)))
    have_t = "temperature" in mapping
    params = {"wind_speed_col": ws["column"],
              "cut_in": float(config.get("cut_in", CUT_IN_DEFAULT)),
              "rated_ws": float(config.get("rated_ws", RATED_WS_DEFAULT)),
              "cut_out": float(config.get("cut_out", CUT_OUT_DEFAULT))}
    if have_t:
        params["temperature_col"] = mapping["temperature"]["column"]
    if "pressure" in mapping:
        params["pressure_col"] = mapping["pressure"]["column"]
    conf = _conf(0.62 + 0.10 * have_t + 0.05 * ("pressure" in mapping))
    add(DecisionCard(
        job_id=job.id, stage_name=STAGE_NAME,
        column_name=ws["column"], confidence=conf,
        finding=(
            "Wind power features: air density ρ "
            + ("from p/(R·T)" if have_t else f"fixed at ISA 1.225 kg/m³ (no "
                                            f"temperature column mapped)")
            + ", v³, specific power ½ρv³ [W/m²], and power-curve region "
              f"flags at cut-in {params['cut_in']:g} / rated "
              f"{params['rated_ws']:g} / cut-out {params['cut_out']:g} m/s "
              f"(defaults of a typical turbine — replace with the "
              f"datasheet's). "
            + "; ".join(ev) + "."
        ),
        recommendation="ts_wind_features",
        recommendation_label="Add ρ, v³, ½ρv³ and power-curve region flags",
        business_impact=(
            "½ρv³ is the actual kinetic energy flux through the rotor — the "
            "physically correct predictor a model would otherwise have to "
            "discover. Cold dense air carries ~10% more power at the same "
            "speed; the density correction encodes that."
        ),
        alternatives=[],
        params={**params, "issue_count": 4},
    ))
    return []


def _solar_cards(job, df, tcol, mapping, overridden, config, add) -> list:
    """Solar-domain cards. Returns [] — cards are added via add()."""
    lat, lon = config.get("latitude"), config.get("longitude")
    if lat is None or lon is None:
        raise ValueError("Solar physics needs latitude and longitude.")
    if not (-90 <= float(lat) <= 90 and -180 <= float(lon) <= 180):
        raise ValueError(f"Implausible coordinates ({lat}, {lon}).")

    tz_aware = getattr(df[tcol].dtype, "tz", None) is not None
    utc_off = config.get("utc_offset_hours")
    if not tz_aware and utc_off is None:
        raise ValueError(
            "Timestamps carry no timezone. Solar geometry needs to know what "
            "clock they are on — pass utc_offset_hours (offset FROM UTC; "
            "IST = 5.5, UTC itself = 0)."
        )

    clock = ("timezone-aware → UTC" if tz_aware
             else f"naive − {float(utc_off):g} h → UTC")
    geo_params = {"time_column": tcol, "latitude": float(lat),
                  "longitude": float(lon)}
    if not tz_aware:
        geo_params["utc_offset_hours"] = float(utc_off)
    add(DecisionCard(
        job_id=job.id, stage_name=STAGE_NAME, column_name=tcol,
        confidence=_conf(0.88),
        finding=(
            f"Sun position for ({float(lat):.4f}, {float(lon):.4f}) via the "
            f"NOAA closed-form algorithm (~0.1–0.3° accuracy); clock: "
            f"{clock}. Adds elevation, cos(zenith), and a day/night flag."
        ),
        recommendation="ts_solar_geometry",
        recommendation_label="Add sun elevation, cos(zenith), is_day",
        business_impact=(
            "The sun's position is deterministic — these features carry the "
            "dominant driver of solar production with zero leakage risk. A "
            "wrong utc_offset_hours shifts the sun by hours; check the "
            "day/night flag against known sunrise before trusting anything "
            "downstream."
        ),
        alternatives=[],
        params={**geo_params, "issue_count": 3},
    ))

    if "ghi" in mapping:
        ghi = mapping["ghi"]
        add(DecisionCard(
            job_id=job.id, stage_name=STAGE_NAME, column_name=ghi["column"],
            confidence=_conf(0.60 + 0.25 * ghi["in_range_share"]),
            finding=(
                f"Clear-sky GHI (Haurwitz closed-form model) and clear-sky "
                f"index kt = GHI/GHI_clear where the sun is ≥ 5° up. "
                f"{_evidence('ghi', ghi, overridden.get('ghi', False))}. "
                f"Install prepro-auto[solar] later for the Ineichen model "
                f"and plane-of-array transposition (T6)."
            ),
            recommendation="ts_solar_clearsky",
            recommendation_label="Add clear-sky GHI and clear-sky index kt",
            business_impact=(
                "kt separates WEATHER from GEOMETRY: it strips the "
                "deterministic sun-angle component so a model (or your eye) "
                "sees cloudiness alone. kt near 1 = clear sky; the residual "
                "unpredictability of solar lives in this number."
            ),
            alternatives=[],
            params={"ghi_col": ghi["column"],
                    "elevation_col": f"{tcol}_sun_elevation",
                    "cos_zenith_col": f"{tcol}_cos_zenith",
                    "issue_count": 2},
        ))

    if "temperature" in mapping and "ghi" in mapping:
        t = mapping["temperature"]
        noct = float(config.get("noct_c", NOCT_DEFAULT_C))
        add(DecisionCard(
            job_id=job.id, stage_name=STAGE_NAME, column_name=t["column"],
            confidence=_conf(0.58 + 0.20 * t["in_range_share"]),
            finding=(
                f"Cell temperature via the NOCT model "
                f"(T_cell = T_amb + (NOCT−20)/800 · GHI, NOCT {noct:g} °C — "
                f"a typical crystalline-module default; the datasheet value "
                f"replaces it). "
                f"{_evidence('temperature', t, overridden.get('temperature', False))}."
            ),
            recommendation="ts_solar_cell_temp",
            recommendation_label="Add estimated cell temperature",
            business_impact=(
                "Panels lose ~0.3–0.4% of output per °C of cell temperature — "
                "a hot clear afternoon produces LESS than the irradiance "
                "alone suggests. This feature encodes that loss driver."
            ),
            alternatives=[],
            params={"temperature_col": t["column"],
                    "ghi_col": mapping["ghi"]["column"],
                    "noct_c": noct, "issue_count": 1},
        ))
    return []
