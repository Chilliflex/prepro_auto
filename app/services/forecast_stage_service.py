"""
Forecasting stages: the engine's measurements as DecisionCards.

Every step proposes; a person decides. A card carries the measured finding, a
confidence that comes from a named measurement, the alternatives, and real
rows saved as evidence. Nothing runs until the card is approved or overridden
and the stage is executed.

Stages (in order; each refuses to run until the one before it is executed):

  fc_describe      what the series is and how forecasts are delivered
  fc_quality       quality flags -> clean_target / clean_input (no reading is edited)
  fc_drivers       weather models (optional): which to use, read only once published
  fc_split         the walk-forward folds and the hold-out
  fc_exp_target    what the model predicts, against the best simple forecast
  fc_exp_features  which input groups earn their place
  fc_exp_loss      the loss
  fc_exp_settings  the learner's settings

State lives on job.ts_meta["forecast"]:
  inputs        what the person entered for the Describe stage
  description   the confirmed description (app.forecasting.description)
  rules         the approved quality rules; summary of what they flag
  plan          the fold plan
  baseline      the best simple forecast on the folds
  spec          the current model candidate ("incumbent")
  log           every candidate tried, kept or not

Fixed by the validation contract (no card offers a way around them): no random
split; the embargo is never shorter than the horizon; every compared forecast
is scored on the same periods; every candidate tried is logged.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.core.logging import get_logger
from app.forecasting import after as AF
from app.forecasting import backtest as BT
from app.forecasting import compare as CP
from app.forecasting import drivers as DR
from app.forecasting import features as FT
from app.forecasting import folds as FD
from app.forecasting import learner as LN
from app.forecasting import profile as PF
from app.forecasting import quality as QL
from app.forecasting import run_table as RT
from app.forecasting import modules as MODULES
from app.forecasting.description import Description
from app.models.decision import DecisionCard, DecisionStatus
from app.models.job import PipelineJob
from app.models.snapshot import TransformationLog
from app.services.decision_evidence import (_jsonable, capture_frame_evidence,
                                             delete_card_evidence)
from app.services.storage import storage
from app.services.versioning_service import commit_dataframe, load_active_dataframe

log = get_logger(__name__)

STAGES = ["fc_describe", "fc_quality", "fc_site", "fc_drivers", "fc_known", "fc_split", "fc_exp_target", "fc_exp_lead",
          "fc_exp_drivers", "fc_exp_pool", "fc_exp_extra", "fc_exp_features", "fc_exp_loss", "fc_exp_settings",
          "fc_after", "fc_holdout"]
EXPERIMENT_STEPS = ("target", "lead", "drivers", "pool", "extra", "features", "loss", "settings")
STAGE_LABELS = {"fc_describe": "Describe", "fc_quality": "Quality flags",
                "fc_site": "Plant settings", "fc_known": "Known-ahead inputs",
                "fc_after": "After the model",
                "fc_split": "Split plan", "fc_exp_target": "Model: target",
                "fc_exp_lead": "Model: lead structure", "fc_drivers": "Weather",
                "fc_exp_drivers": "Model: weather models",
                "fc_exp_pool": "Model: several series", "fc_exp_extra": "Model: extra inputs",
                "fc_exp_features": "Model: inputs", "fc_exp_loss": "Model: loss",
                "fc_exp_settings": "Model: settings", "fc_holdout": "Hold-out read"}
# Shadow columns the older time-series repair cards write when they EDIT a
# column. A forecast target must not carry any of them.
EDIT_FLAGS = {"__was_imputed": "missing values were filled",
              "__was_replaced": "values were replaced by a rolling median",
              "__was_masked": "values were masked"}
# Columns the Quality stage writes next to the target (never over it).
QUALITY_COLUMNS = ["missing", "out_of_bounds", "clipped", "frozen_target", "frozen_input",
                   "placeholder_target", "placeholder_input", "clean_target", "clean_input"]
_FLOOR, _CEIL = 0.30, 0.95


def _conf(x: float) -> float:
    return round(float(max(_FLOOR, min(_CEIL, x))), 2)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ── state ────────────────────────────────────────────────────────────────────
def _job(job_id: str, db: Session) -> PipelineJob:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError(
            f"The forecasting stages apply to time-series datasets; this job was "
            f"uploaded as '{job.dataset_type or 'tabular'}'.")
    return job


def get_state(job: PipelineJob) -> dict:
    return dict((job.ts_meta or {}).get("forecast") or {})


def _save_state(job: PipelineJob, state: dict, db: Session) -> None:
    meta = dict(job.ts_meta or {})
    meta["forecast"] = state
    job.ts_meta = meta
    flag_modified(job, "ts_meta")
    db.commit()


def _time_column(job: PipelineJob, df: pd.DataFrame) -> str:
    tcol = (job.ts_meta or {}).get("time_column")
    if not tcol or tcol not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError("Run and execute the Time Index stage first: the forecasting "
                         "stages need the parsed time column.")
    return tcol


def _description(state: dict, ready: bool = True) -> Description:
    if not state.get("description"):
        raise ValueError("Run and execute the Describe stage first.")
    d = Description.from_dict(state["description"])
    if ready:
        d.require_ready()
    return d


def forecast_target(job: PipelineJob) -> str | None:
    """The column this job forecasts, once the Describe stage has set it."""
    desc = ((job.ts_meta or {}).get("forecast") or {}).get("description") or {}
    return desc.get("target_column") or None


def is_forecast_column(col) -> bool:
    """Columns the Quality flags stage wrote (flags and the cleaned copies):
    derived from the target, never something to clean, scale or model on."""
    return "__fc_" in str(col)


def target_handoff_card(job: PipelineJob, stage: str, column: str, found: str) -> DecisionCard:
    """Shown by the Missing Values / Outliers stages in place of a repair card
    for the forecast target: flagged in Forecast · Quality flags, never edited."""
    return DecisionCard(
        job_id=job.id, stage_name=stage, column_name=column, confidence=0.95,
        finding=(f"'{column}' is the series this job forecasts. {found} It is left exactly "
                 f"as measured here."),
        recommendation="none",
        recommendation_label="Leave as measured (handled in Forecast · Quality flags)",
        business_impact=("A filled gap rewards a model for predicting the fill, and uses the "
                         "value after the gap, which a live run does not have. A replaced "
                         "spike may be a real event the forecast is judged on. The forecast "
                         "target is therefore flagged, not repaired: its missing periods, "
                         "frozen runs, placeholders and impossible values are reviewed in "
                         "Forecast · Quality flags, and the readings stay untouched."),
        alternatives=[{"action": "none",
                       "label": "Leave as measured (handled in Forecast · Quality flags)",
                       "confidence": 0.95,
                       "why": "Editing the forecast target is not offered: the forecasting "
                              "stages refuse a target that was filled or replaced."}],
        params={"issue_count": 0, "forecast_target": True},
        status=DecisionStatus.AUTO_APPROVED)


# Audit-trail actions that leave the column they are logged on untouched
# (they add other columns, or do nothing). Anything else logged on the target
# has changed its values.
_NON_EDITING = ("fc_", "ts_add_", "ts_wind_", "ts_solar_", "ts_physics_qc",
                "ts_flag_missing", "none")


def edited_target_reasons(df: pd.DataFrame, target: str,
                          job: PipelineJob | None = None) -> list[str]:
    """Why the target column is no longer the readings as delivered (empty =
    untouched). Other stages can fill, replace, cap or rescale values; a
    forecast target has to stay as measured and be flagged instead.

    Two sources: the shadow columns the time-series repairs write, and the
    audit trail of the versions that built the current dataset."""
    out = []
    for suffix, what in EDIT_FLAGS.items():
        col = f"{target}{suffix}"
        if col in df.columns:
            n = int(pd.to_numeric(df[col], errors="coerce").fillna(0).astype(bool).sum())
            if n:
                out.append(f"{n:,} {what}")
    if job is not None:
        from sqlalchemy.orm import object_session
        db = object_session(job)
        if db is not None:
            active = job.active_version or 0
            logs = db.scalars(select(TransformationLog).where(
                TransformationLog.job_id == job.id,
                TransformationLog.snapshot_version.isnot(None),
                TransformationLog.snapshot_version <= active)).all()
            seen = set()
            for lg in logs:
                on_target = lg.column_name == target or (
                    lg.action == "expression" and (lg.params or {}).get("target") == target)
                if not on_target or lg.action.startswith(_NON_EDITING) or lg.action in seen:
                    continue
                if lg.action in ("ts_ffill", "ts_interpolate_time", "ts_hampel_replace",
                                 "ts_mask_stuck") and out:
                    continue                      # already reported from its shadow column
                seen.add(lg.action)
                out.append(f"'{lg.action}' was applied to it at version {lg.snapshot_version}")
        if not out:
            n = _values_changed_from_upload(job, df, target)
            if n:
                out.append(f"{n:,} of its values differ from the uploaded file")
    return out


def _values_changed_from_upload(job: PipelineJob, df: pd.DataFrame, target: str) -> int:
    """How many target values are no longer what the uploaded file holds at the
    same timestamp. Catches any edit, whatever made it (a transform, an
    expression, a notebook edit). Timestamps that are duplicated in the upload
    are left out: the Time Index stage may have merged them. Returns 0 when the
    upload cannot be compared (the check then relies on the audit trail)."""
    try:
        from app.preprocessing.time_index import _parse_datetime
        from app.services.file_reader import read_dataframe
        meta = job.ts_meta or {}
        tcol = meta.get("time_column")
        raw = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
        if not tcol or tcol not in raw.columns or target not in raw.columns or tcol not in df.columns:
            return 0
        rt, _ = _parse_datetime(raw[tcol], meta.get("epoch_unit"))
        ct = pd.to_datetime(df[tcol])
        strip = lambda t: t.dt.tz_localize(None) if getattr(t.dt, "tz", None) is not None else t
        r = pd.Series(pd.to_numeric(raw[target], errors="coerce").to_numpy(), index=strip(rt))
        r = r[r.index.notna()]
        r = r[~r.index.duplicated(keep=False)]
        c = pd.Series(pd.to_numeric(df[target], errors="coerce").to_numpy(), index=strip(ct))
        c = c[c.index.notna()]
        c = c[~c.index.duplicated(keep=False)]
        idx = c.index.union(r.index)
        a, b = r.reindex(idx).to_numpy(float), c.reindex(idx).to_numpy(float)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
        return int((~same).sum())
    except Exception as e:  # noqa: BLE001 - an unreadable upload must not block the stage
        log.warning(f"Could not compare the target with the upload for {job.id[:8]}: {e}")
        return 0


def _assert_target_unedited(df: pd.DataFrame, target: str,
                            job: PipelineJob | None = None) -> None:
    reasons = edited_target_reasons(df, target, job)
    if reasons:
        raise ValueError(
            f"The forecast target '{target}' was edited by an earlier cleaning stage "
            f"({'; '.join(reasons)}). A filled, replaced or rescaled value is not a reading: "
            f"the model would be trained and scored on numbers the plant never produced. Undo "
            f"that stage (the Undo button) and use Forecast · Quality flags, which flags "
            f"values and never edits them.")


SITE_KEYS = ("domain", "latitude", "longitude", "utc_offset_hours", "hub_height_m", "tilt", "clearsky_power",
             "mount", "max_angle", "gcr", "backtrack",
             "azimuth", "elevation_m", "models", "cache_dir", "site_name", "offline", "day_old", "variables")
MODULE_RULES = ("night", "curtailed", "dead", "day_filter")    # quality rules a domain module owns


def _solar_site(state: dict) -> dict | None:
    """The site facts when this is a solar plant and they are complete."""
    site = state.get("site") or {}
    if site.get("domain") != "solar":
        return None
    from app.forecasting.modules import solar
    need = ["latitude", "longitude", "utc_offset_hours"] + solar.required_settings(site)
    return site if all(site.get(k) is not None for k in need) else None


def _flag(state: dict, d: Description, grid: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    """Flags and cleaned copies for a gridded series. For a solar plant with
    site facts, zero and repeated values count as defects in daylight only,
    and the module's own rules (night values, curtailment) are applied."""
    core = [r for r in rules if r.get("rule") in QL.RULES]
    cfg = _solar_site(state)
    if cfg is None:
        return QL.quality_flags(grid, d, core)
    from app.forecasting.modules import solar
    elev = solar.clearsky(grid.index, cfg, d.period)["elevation"].to_numpy()
    active = pd.Series(elev > solar.DAY_DEG, index=grid.index)
    not_night = pd.Series(elev >= solar.NIGHT_DEG, index=grid.index)
    extra, force = {}, None
    by = {r["rule"]: r for r in rules if r.get("rule") in MODULE_RULES and r.get("scope", "both") != "off"}
    if "night" in by:
        extra["night"], force = solar.night_flags(grid, cfg, d, float(by["night"].get("max_frac",
                                                                 solar.DEFAULT_NIGHT_FRAC)))
    if "curtailed" in by:
        r = by["curtailed"]
        ds = driver_set(_driver_cfg(state), d)
        if ds is None or r["model"] not in ds.names:
            raise ValueError(f"The curtailment rule reads the weather model '{r['model']}', which "
                             f"is no longer used. Re-run the Weather stage.")
        kt = solar.asof_kt(grid.index, ds, r["model"])
        extra["curtailed"] = solar.curtailed_flags(grid, cfg, d, kt, r["fitted"], float(r["ratio"]),
                                                   float(r["min_kt"]))
    if "dead" in by:
        extra["dead"] = solar.dead_flags(grid, cfg, d, float(by["dead"].get("max_frac", solar.DEFAULT_DEAD_FRAC)))
    q = QL.quality_flags(grid, d, core, active, not_night, extra, force)
    if "day_filter" in by:
        t = solar.day_filter(q, cfg, d, float(by["day_filter"].get("max_ratio", solar.DAY_MAX_RATIO)))
        bad = set(t.index[t["exclude"]])
        q["train_ok"] = (~q.index.normalize().isin(bad)).astype(float)
    return q


def _readings(job: PipelineJob, df: pd.DataFrame, d: Description, rules: list[dict],
              state: dict | None = None) -> pd.DataFrame:
    """The gridded, flagged series: recomputed from the raw column and the
    approved rules, so the rules are the single source of truth."""
    _assert_target_unedited(df, d.target_column, job)
    grid = QL.to_grid(df[d.time_column], df[d.target_column], d)
    q = _flag(state if state is not None else get_state(job), d, grid, rules)
    known = [c for c in (d.known_ahead or {}) if c in df.columns]
    if known:
        q = pd.concat([q, _known_grid(df, d, known).reindex(q.index)], axis=1)
    return q


def _runs_of(mask: pd.Series) -> list[list]:
    """[[first period, number of periods], ...] for the True runs of a mask."""
    m = mask.fillna(False).astype(bool).to_numpy()
    if not m.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
    idx = mask.index
    return [[idx[a].isoformat(), int(b - a)] for a, b in zip(edges[::2], edges[1::2])]


def _stored_module_masks(state: dict, d: Description, q: pd.DataFrame) -> dict | None:
    """What the plug-in decided for each period (daylight, night, its flags),
    as runs, so the exported script reproduces these cleaned copies without
    the sun's position or the weather runs. New data needs this application."""
    cfg = _solar_site(state)
    if cfg is None:
        return None
    from app.forecasting.modules import solar
    elev = pd.Series(solar.clearsky(q.index, cfg, d.period)["elevation"].to_numpy(), index=q.index)
    out = {"active": _runs_of(elev > solar.DAY_DEG), "not_night": _runs_of(elev >= solar.NIGHT_DEG),
           "night_zero": _runs_of(elev < solar.NIGHT_DEG), "flags": {}}
    for c in MODULE_RULES:
        if c in q.columns and q[c].dtype == bool:
            out["flags"][c] = _runs_of(q[c])
    return out


def _quality_columns_log(job, state, d, rules, q, df, new, db) -> dict:
    """One audit row holds everything needed to rebuild the quality columns,
    so the exported pipeline script reproduces them without this application."""
    return _log(job, "fc_quality", d.target_column, "fc_quality_columns",
                {"time_column": d.time_column, "period_seconds": d.period_seconds,
                 "unit_factor": d.unit_factor, "shift_seconds": d.shift_seconds,
                 "bound_min": d.bound_min, "bound_max": d.bound_max, "rules": rules,
                 "stored": _stored_module_masks(state, d, q)},
                {"columns": int(df.shape[1])},
                {"columns": int(new.shape[1]),
                 "added": [f"{d.target_column}__fc_{c}" for c in quality_columns(q)]},
                "system", db, new_version=True)


def _write_quality_columns(df: pd.DataFrame, d: Description, q: pd.DataFrame) -> pd.DataFrame:
    """Flag columns and the two cleaned copies next to the target, joined on
    each row's own period. The target column itself is never written."""
    t = pd.to_datetime(df[d.time_column])
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    own = t.dt.floor(d.period) + d.shift       # the period each row's own reading describes
    new = df.drop(columns=[c for c in df.columns
                           if str(c).startswith(f"{d.target_column}__fc_")]).copy()
    for c in quality_columns(q):
        col = q[c].reindex(own).to_numpy()
        new[f"{d.target_column}__fc_{c}"] = (col.astype(float) if c.startswith("clean_")
                                             else np.where(pd.isna(col), False, col).astype(bool))
    return new


def quality_columns(q: pd.DataFrame) -> list[str]:
    cols = [c for c in QUALITY_COLUMNS if not c.startswith("clean_")]
    return cols + [c for c in MODULE_RULES if c in q.columns] + ["clean_target", "clean_input"]


def _clear_cards(job_id: str, stage: str, db: Session) -> None:
    for c in db.scalars(select(DecisionCard).where(
            DecisionCard.job_id == job_id, DecisionCard.stage_name == stage)).all():
        delete_card_evidence(c)
        db.delete(c)
    db.commit()


class _Adder:
    """Creates cards in a stable order, each with its own evidence."""

    def __init__(self, job: PipelineJob, stage: str, db: Session, threshold: float):
        self.job, self.stage, self.db, self.thr = job, stage, db, threshold
        self.cards: list[DecisionCard] = []
        self.t0 = _now()
        self.pending_evidence: list[tuple] = []

    def add(self, *, column, confidence, finding, action, label, impact, alternatives,
            params, auto_allowed, evidence: dict) -> DecisionCard:
        card = DecisionCard(
            job_id=self.job.id, stage_name=self.stage, column_name=column,
            confidence=_conf(confidence), finding=finding[:2040],
            recommendation=action, recommendation_label=label[:500],
            business_impact=(impact or "")[:2040], alternatives=_jsonable(alternatives),
            params=_jsonable(params))
        card.created_at = self.t0 + timedelta(microseconds=len(self.cards))
        auto = auto_allowed and card.confidence >= self.thr
        card.status = DecisionStatus.AUTO_APPROVED if auto else DecisionStatus.PENDING
        self.db.add(card)
        self.cards.append(card)
        self.pending_evidence.append((card, evidence))
        return card

    def finish(self) -> list[DecisionCard]:
        self.db.flush()
        for card, ev in self.pending_evidence:
            capture_frame_evidence(card, self.job, **ev)
        self.db.commit()
        for c in self.cards:
            self.db.refresh(c)
        return self.cards


def _alts(recommended: dict, others: list[dict]) -> list[dict]:
    """Recommended option first; the rest capped just below its confidence."""
    ceiling = max(_FLOOR, recommended["confidence"] - 0.01)
    for o in others:
        o["confidence"] = round(max(_FLOOR, min(float(o["confidence"]), ceiling)), 2)
    return [recommended] + sorted(others, key=lambda o: -o["confidence"])


def _sample_positions(n: int, k: int = 5) -> list[int]:
    return [int(i) for i in np.unique(np.linspace(0, max(n - 1, 0), min(k, n), dtype=int))] if n else []


# ═════════════════════════════════════════════════════════════════════════════
# Stage 1a: Describe
# ═════════════════════════════════════════════════════════════════════════════
_DESCRIBE_ACTIONS = {"target_column": "fc_set_target", "period_seconds": "fc_set_period",
                     "unit_factor": "fc_set_units", "label": "fc_set_label",
                     "arrival_delay_seconds": "fc_set_arrival_delay",
                     "bounds": "fc_set_bounds", "delivery": "fc_set_delivery"}


def run_describe_stage(job_id: str, db: Session, inputs: dict | None = None,
                       auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """Propose the dataset description. `inputs` (all optional) are the facts
    only a person has: target, capacity, driver_column, arrival_column,
    delivery {schedule_every_seconds, schedule_offset_seconds, horizon_steps,
    delivered_from, delivered_to}. An empty call reuses the stored inputs."""
    job = _job(job_id, db)
    df = load_active_dataframe(job, db)
    tcol = _time_column(job, df)
    state = get_state(job)
    inputs = dict(inputs or {})
    site_in = inputs.pop("site", None) or {}
    if site_in:
        state["site"] = {**(state.get("site") or {}),
                         **{k: v for k, v in site_in.items() if v is not None and k in SITE_KEYS}}
    inputs = {**(state.get("inputs") or {}),
              **{k: v for k, v in inputs.items() if v is not None}}
    for c in ("driver_column", "arrival_column"):
        if inputs.get(c) and inputs[c] not in df.columns:
            raise ValueError(f"{c} '{inputs[c]}' is not a column of this dataset.")
    state["inputs"] = inputs
    _save_state(job, state, db)
    _clear_cards(job_id, "fc_describe", db)

    t = pd.to_datetime(df[tcol])
    props = [PF.propose_target(df, tcol, inputs.get("target"))]
    target = props[0]["value"]
    props.append(PF.propose_period(t))
    period = props[1]["value"]
    props.append(PF.propose_units(df[target], period, inputs.get("capacity")))
    factor = props[2]["value"]
    ordered = df.sort_values(tcol, kind="stable")
    driver, driver_name = None, "the driver"
    if inputs.get("driver_column"):
        driver, driver_name = ordered[inputs["driver_column"]], f"the column '{inputs['driver_column']}'"
    else:
        # a plug-in may know a signal every series of its kind follows (solar: clear-sky sunlight)
        site = state.get("site") or {}
        module = MODULES.get(site.get("domain")) if site.get("domain") else None
        if module is not None and hasattr(module, "reference_signal") and all(
                site.get(k) is not None for k in ["latitude", "longitude", "utc_offset_hours"]
                + module.required_settings(site)):
            ref = module.reference_signal(ordered[tcol], site, pd.Timedelta(seconds=period))
            driver_name = module.REFERENCE_SIGNAL
    if driver is None and driver_name != "the driver":
        props.append(PF.propose_label_by_shape(ordered[target], ordered[tcol], ref, period, driver_name))
    else:
        props.append(PF.propose_label(ordered[target], period, driver, driver_name=driver_name))
    arrival = df[inputs["arrival_column"]] if inputs.get("arrival_column") else None
    props.append(PF.propose_arrival_delay(df[tcol], period, arrival))
    props.append(PF.propose_bounds(pd.to_numeric(df[target], errors="coerce") * factor,
                                   inputs.get("capacity")))
    props.append(PF.propose_delivery(period, inputs.get("delivery")))

    frame = ordered[[tcol, target] + [c for c in (inputs.get("driver_column"),
                                                  inputs.get("arrival_column")) if c]]
    frame = frame.reset_index(drop=True)
    v = pd.to_numeric(frame[target], errors="coerce")
    adder = _Adder(job, "fc_describe", db, auto_approve_threshold)
    for p in props:
        action = _DESCRIBE_ACTIONS[p["field"]]
        val = {"value": p["value"], **({"units": p["units"]} if "units" in p else {})}
        rec = {"action": action, "label": p["label"], "confidence": p["confidence"],
               "why": "Recommended from the measurement above.", "params": val}
        others = [{"action": action, "label": a["label"], "confidence": a["confidence"],
                   "why": a.get("why", ""), "params": {"value": a["value"]}}
                  for a in p["alternatives"]]
        if p["field"] in ("unit_factor", "bounds") and v.notna().any():
            pos = list(v.sort_values(kind="stable").index[np.unique(
                np.linspace(0, int(v.notna().sum()) - 1, min(5, int(v.notna().sum())), dtype=int))])
            criterion = ("Readings spanning the column's range, lowest to highest; the "
                         "statistics use every row.")
        else:
            pos = _sample_positions(len(frame))
            criterion = ("Rows spread over the dataset for context; this card concerns the "
                         "whole series, not individual rows.")
        adder.add(column=target if p["field"] != "target_column" else None,
                  confidence=p["confidence"], finding=p["finding"], action=action,
                  label=p["label"], impact=p["impact"], alternatives=_alts(rec, others),
                  params={**val, "field": p["field"], "issue_count": 0},
                  auto_allowed=p["auto_allowed"],
                  evidence=dict(frame=frame, positions=pos, kind="context", criterion=criterion,
                                statistics=p["stats"], focus_columns=[target, tcol],
                                row_number_note="Row numbers are 1-based positions in the analysed "
                                                "dataset version, in time order."))
    cards = adder.finish()
    log.info(f"Describe stage for {job_id[:8]}: {len(cards)} card(s), all need a person.")
    return cards


def _apply_describe(desc: dict, field: str, value) -> None:
    if field == "target_column":
        desc["target_column"] = str(value)
    elif field == "period_seconds":
        desc["period_seconds"] = float(value)
    elif field == "unit_factor":
        desc["unit_factor"] = float(value)
    elif field == "label":
        desc["label"] = value["label"]
        desc["shift_seconds"] = float(value.get("shift_seconds", 0.0))
    elif field == "arrival_delay_seconds":
        desc["arrival_delay_seconds"] = float(value)
    elif field == "bounds":
        desc["bound_min"], desc["bound_max"] = value.get("bound_min"), value.get("bound_max")
    elif field == "delivery":
        for k in ("schedule_every_seconds", "schedule_offset_seconds", "horizon_steps",
                  "delivered_from", "delivered_to"):
            if k in value:
                desc[k] = value[k]
    else:
        raise ValueError(f"Unknown description field '{field}'.")


_FIELD_OF_ACTION = {a: f for f, a in _DESCRIBE_ACTIONS.items()}
# description fields each card confirms
_CONFIRMS = {"target_column": ["target_column", "time_column"],
             "period_seconds": ["period_seconds"], "unit_factor": ["unit_factor"],
             "label": ["label"], "arrival_delay_seconds": ["arrival_delay_seconds"],
             "bounds": [], "delivery": ["schedule_every_seconds", "horizon_steps",
                                        "delivered_from", "delivered_to"]}


def _execute_describe(job, decisions, skipped_pending, df, db) -> dict:
    state = get_state(job)
    old = dict(state.get("description") or {})
    desc = dict(old)
    desc.setdefault("time_column", (job.ts_meta or {}).get("time_column"))
    confirmed = dict(desc.get("confirmed") or {})
    out = []
    for card, action, params, decided_by in decisions:
        field = _FIELD_OF_ACTION.get(action)
        if field is None:
            raise ValueError(f"'{action}' is not a Describe action.")
        value = params.get("value")
        _apply_describe(desc, field, value)
        if field == "unit_factor" and params.get("units"):
            desc["units"] = params["units"]
        for f in _CONFIRMS[field]:
            confirmed[f] = {"by": decided_by, "at": _now().isoformat()}
        out.append(_log(job, "fc_describe", card.column_name, action, params,
                        {"previous": {k: old.get(k) for k in _fields_of(field)}},
                        {"set": {k: desc.get(k) for k in _fields_of(field)}}, decided_by, db))
    desc["confirmed"] = confirmed
    d = (Description.from_dict(desc)
         if desc.get("target_column") and desc.get("period_seconds") else None)
    problems = d.problems() if d else ["The target and the period are not set yet."]
    open_fields = d.unconfirmed() if d else ["target_column", "period_seconds"]
    changed = {k: v for k, v in desc.items() if k != "confirmed"} != \
              {k: v for k, v in old.items() if k != "confirmed"}
    state["description"] = desc
    state["description_ready"] = bool(d and not problems and not open_fields)
    if changed and old:
        # Everything downstream was computed for the previous description.
        for k in ("rules", "quality_summary", "quality_executed", "plan", "baseline",
                  "baseline_table", "spec"):
            state.pop(k, None)
        state.setdefault("log", []).append(
            {"at": _now().isoformat(), "event": "description changed: later stages reset"})
    _save_state(job, state, db)
    db.commit()
    return _result(job, df, out, skipped_pending,
                   extra={"ready": state["description_ready"], "problems": problems,
                          "open_fields": open_fields})


def _fields_of(field: str) -> list[str]:
    return {"label": ["label", "shift_seconds"], "bounds": ["bound_min", "bound_max"],
            "delivery": ["schedule_every_seconds", "schedule_offset_seconds", "horizon_steps",
                         "delivered_from", "delivered_to"],
            "unit_factor": ["unit_factor", "units"]}.get(field, [field])


# ═════════════════════════════════════════════════════════════════════════════
# Stage 1b: Quality flags
# ═════════════════════════════════════════════════════════════════════════════
def _quality_frame(q: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    f = q[["value", *cols, "clean_target", "clean_input"]].copy()
    f.index.name = "period_start"
    return f


def _scope_alts(rule: dict, base_label: str, conf: float, extra: list[dict]) -> list[dict]:
    rec = {"action": "fc_flag", "label": base_label, "confidence": conf,
           "why": "Removes the flagged periods from the targets and from the inputs.",
           "params": {"rule": {**rule, "scope": "both"}}}
    others = [
        {"action": "fc_flag", "label": "Flag for targets only (inputs keep the values)",
         "confidence": conf - 0.25, "params": {"rule": {**rule, "scope": "target"}},
         "why": "The model is not trained or scored on them, but a live run may still read them."},
        {"action": "fc_flag", "label": "Flag for inputs only (targets keep the values)",
         "confidence": conf - 0.30, "params": {"rule": {**rule, "scope": "input"}},
         "why": "A run never reads them, but they stay as values to learn and score against."},
        {"action": "fc_flag", "label": "Leave these values in (rule off)",
         "confidence": _FLOOR, "params": {"rule": {**rule, "scope": "off"}},
         "why": "The values are treated as real readings everywhere."},
    ] + extra
    return _alts(rec, others)


def run_quality_stage(job_id: str, db: Session,
                      auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    job = _job(job_id, db)
    state = get_state(job)
    d = _description(state)
    df = load_active_dataframe(job, db)
    _time_column(job, df)
    _assert_target_unedited(df, d.target_column, job)
    _clear_cards(job_id, "fc_quality", db)
    grid = QL.to_grid(df[d.time_column], df[d.target_column], d)
    if grid.empty:
        raise ValueError("The target column has no readings.")
    n = len(grid)
    v = grid["value"]
    ignore = 0.005 * d.bound_max if d.bound_max else 0.0
    adder = _Adder(job, "fc_quality", db, auto_approve_threshold)
    tgt = d.target_column
    solar_cfg = _solar_site(state)
    state = {**state, "drivers": None}        # no weather is read while proposing these rules
    prof_grid = grid                          # what the run-length profiles look at
    if solar_cfg is not None:
        from app.forecasting.modules import solar
        day = solar.daylight(grid.index, solar_cfg, d.period)
        prof_grid = grid.assign(value=grid["value"].where(day))      # a zero at night is not a defect

    # ── missing ──────────────────────────────────────────────────────────────
    rule = {"rule": "missing"}
    q = _flag(state, d, grid, [rule])
    n_miss = int(q["missing"].sum())
    runs = QL._runs(q["missing"])
    longest = max((ln for _, ln in runs), default=0)
    wins = QL.example_windows(q, q["missing"])
    adder.add(
        column=tgt, confidence=0.95,
        finding=(f"{n_miss:,} of {n:,} periods ({n_miss / n:.1%}) have no reading, in "
                 f"{len(runs):,} gap(s); the longest is {longest:,} periods. They stay empty: "
                 f"nothing is interpolated."
                 if n_miss else f"Every one of the {n:,} periods has a reading."),
        action="fc_flag", label="Flag periods with no reading",
        impact="A period with no reading cannot be a target or an input. Filling it would "
               "reward the model for predicting the fill, and would use the value after the "
               "gap, which a live run does not have.",
        alternatives=[{"action": "fc_flag", "label": "Flag periods with no reading",
                       "confidence": 0.95, "why": "A missing value cannot be used; this rule "
                       "has no alternative.", "params": {"rule": {**rule, "scope": "both"}}}],
        params={"rule": {**rule, "scope": "both"}, "issue_count": n_miss},
        auto_allowed=True,
        evidence=dict(frame=_quality_frame(q, ["missing"]),
                      positions=[p for w in wins for p in w["positions"]][:15],
                      kind="issue" if n_miss else "context",
                      criterion="Periods with no reading, with the periods around each gap.",
                      statistics={"missing_periods": n_miss, "gaps": len(runs),
                                  "longest_gap_periods": longest, "periods": n},
                      matching_rows=n_miss, focus_columns=["value", "missing"]))

    # ── placeholder ──────────────────────────────────────────────────────────
    place_value = None
    span = float(v.max() - v.min()) if v.notna().any() else 0.0
    for cand in QL.placeholder_profile(prof_grid):
        if cand["share_in_long_runs"] < 0.5 or cand["in_long_runs"] < 2 * QL.DEFAULT_PLACEHOLDER_RUN:
            continue
        val = cand["value"]
        near = int(((v - val).abs() <= 0.01 * span).sum() - (v == val).sum()) if span else 0
        rule = {"rule": "placeholder", "value": val, "run": QL.DEFAULT_PLACEHOLDER_RUN}
        q = _flag(state, d, grid, [{"rule": "missing"}, rule])
        nt, ni = int(q["placeholder_target"].sum()), int(q["placeholder_input"].sum())
        conf = _conf(0.50 + 0.40 * cand["share_in_long_runs"])
        wins = QL.example_windows(q, q["placeholder_target"])
        extra = [{"action": "fc_flag",
                  "label": f"Only runs of {2 * QL.DEFAULT_PLACEHOLDER_RUN} or more",
                  "confidence": conf - 0.20,
                  "params": {"rule": {**rule, "run": 2 * QL.DEFAULT_PLACEHOLDER_RUN, "scope": "both"}},
                  "why": "Stricter: shorter runs of the value stay as targets."}]
        adder.add(
            column=tgt, confidence=conf,
            finding=(f"The exact value {val:g} occurs {cand['count']:,} times "
                     f"({cand['share']:.1%} of readings); {cand['share_in_long_runs']:.0%} of "
                     f"those are inside runs of {QL.DEFAULT_PLACEHOLDER_RUN} or more (longest "
                     f"{cand['longest_run']:,} periods). {near:,} other readings lie within 1 % "
                     f"of the range of {val:g} without being exactly it"
                     + (", so real low readings do not land exactly on it."
                        if near else ".")),
            action="fc_flag",
            label=f"Treat an exact {val:g} as “no data yet”",
            impact=(f"As a target, runs of {QL.DEFAULT_PLACEHOLDER_RUN} or more are removed "
                    f"({nt:,} periods). As an input, every exact {val:g} is removed ({ni:,}): a "
                    f"live run cannot know whether a single {val:g} starts a long run."),
            alternatives=_scope_alts(rule, f"Treat an exact {val:g} as “no data yet”", conf, extra),
            params={"rule": {**rule, "scope": "both"}, "issue_count": nt},
            auto_allowed=False,
            evidence=dict(frame=_quality_frame(q, ["placeholder_target", "placeholder_input"]),
                          positions=[p for w in wins for p in w["positions"]][:18],
                          kind="issue",
                          criterion=f"Runs of the exact value {val:g}, with the periods before "
                                    f"and after each run.",
                          statistics={**cand, "near_but_not_exact": near,
                                      "flagged_as_target": nt, "flagged_as_input": ni},
                          matching_rows=nt,
                          focus_columns=["value", "placeholder_target", "placeholder_input"]))
        place_value = val
        break                       # one placeholder value per series

    # ── frozen ───────────────────────────────────────────────────────────────
    prof = QL.frozen_profile(prof_grid, ignore, place_value)
    common = [k for k, c in prof["run_length_counts"].items() if c >= 0.001 * max(prof["n_valid"], 1)]
    run_n = max(QL.DEFAULT_FROZEN_RUN, (max(common) if common else 0) + 2)
    rule = {"rule": "frozen", "run": run_n, "ignore_below": ignore}
    rules_so_far = [{"rule": "missing"}] + ([{"rule": "placeholder", "value": place_value,
                                              "run": QL.DEFAULT_PLACEHOLDER_RUN}]
                                            if place_value is not None else [])
    q = _flag(state, d, grid, rules_so_far + [rule])
    nt, ni = int(q["frozen_target"].sum()), int(q["frozen_input"].sum())
    long_share = (prof["periods_flagged_at"].get(min(2 * run_n, 12), 0) / nt) if nt else 1.0
    conf = _conf(0.90 if nt == 0 else 0.60 + 0.30 * long_share)
    wins = QL.example_windows(q, q["frozen_target"])
    counts = ", ".join(f"{c:,} of length {k}" for k, c in sorted(prof["run_length_counts"].items())[:6])
    extra = [{"action": "fc_flag", "label": f"Runs of {m} or more identical values",
              "confidence": conf - 0.15, "params": {"rule": {**rule, "run": m, "scope": "both"}},
              "why": (f"Would flag {prof['periods_flagged_at'].get(m, 0):,} periods as targets.")}
             for m in (run_n - 1, run_n + 2) if m >= 2 and m != run_n]
    adder.add(
        column=tgt, confidence=conf,
        finding=(f"Runs of identical non-zero values: {counts or 'none'}. A moving signal "
                 f"repeats a value by chance for a period or two; a feed that is not updated "
                 f"repeats it for many. At {run_n} or more in a row, {nt:,} periods are flagged"
                 + (f" (longest run {prof['longest_run']:,})." if nt else
                    ": nothing today, and the rule stays on for new data.")),
        action="fc_flag", label=f"Flag {run_n} or more identical values in a row as a frozen feed",
        impact=("As a target the whole run is removed. As an input only the values from the "
                f"{run_n}th on are removed ({ni:,}): a live run cannot see that a run will "
                "continue."),
        alternatives=_scope_alts(rule, f"Flag {run_n} or more identical values in a row", conf, extra),
        params={"rule": {**rule, "scope": "both"}, "issue_count": nt},
        auto_allowed=nt == 0,
        evidence=dict(frame=_quality_frame(q, ["frozen_target", "frozen_input"]),
                      positions=([p for w in wins for p in w["positions"]][:18]
                                 or _sample_positions(n)),
                      kind="issue" if nt else "context",
                      criterion=(f"Runs of {run_n} or more identical non-zero readings, with the "
                                 f"periods around them." if nt else
                                 "No run reaches the limit; rows shown for context."),
                      statistics={**prof, "run": run_n, "flagged_as_target": nt,
                                  "flagged_as_input": ni},
                      matching_rows=nt, focus_columns=["value", "frozen_target", "frozen_input"]))

    # ── bounds ───────────────────────────────────────────────────────────────
    if d.bound_max is not None:
        rule = {"rule": "bounds", "tolerance": QL.DEFAULT_BOUND_TOLERANCE}
        q = _flag(state, d, grid, [{"rule": "missing"}, rule])
        nb, ncl = int(q["out_of_bounds"].sum()), int(q["clipped"].sum())
        limit = (1 + QL.DEFAULT_BOUND_TOLERANCE) * d.bound_max
        pos = list(np.flatnonzero(q["out_of_bounds"].to_numpy())[:8]) or \
            list(np.flatnonzero(q["clipped"].to_numpy())[:8]) or _sample_positions(n)
        conf = _conf(0.95 - 20.0 * nb / n)
        adder.add(
            column=tgt, confidence=conf,
            finding=(f"{nb:,} reading(s) lie above {limit:,.3f} (the upper limit "
                     f"{d.bound_max:g} plus 2 %); the largest reading is {float(v.max()):,.3f}. "
                     f"{ncl:,} reading(s) lie just outside the limits and are clipped to them "
                     f"in the cleaned copies (the reading itself is kept)."),
            action="fc_flag", label=f"Flag readings above {limit:,.3f} as impossible",
            impact="A value above the physical limit is a data error; learning from it would "
                   "teach the model impossible outputs.",
            alternatives=_scope_alts(rule, f"Flag readings above {limit:,.3f}", conf, []),
            params={"rule": {**rule, "scope": "both"}, "issue_count": nb},
            auto_allowed=True,
            evidence=dict(frame=_quality_frame(q, ["out_of_bounds", "clipped"]),
                          positions=[int(p) for p in pos],
                          kind="issue" if (nb or ncl) else "context",
                          criterion="Readings above the limit, else readings clipped to the "
                                    "limits, else rows for context.",
                          statistics={"above_limit": nb, "clipped": ncl, "limit": limit,
                                      "maximum": float(v.max()), "minimum": float(v.min())},
                          matching_rows=nb, focus_columns=["value", "out_of_bounds", "clipped"]))

    # ── solar: values at night ───────────────────────────────────────────────
    if solar_cfg is not None:
        rule = {"rule": "night", "max_frac": solar.DEFAULT_NIGHT_FRAC}
        q = _flag(state, d, grid, [{"rule": "missing"}, rule])
        nn = int(q["night"].sum())
        elev = solar.clearsky(grid.index, solar_cfg, d.period)["elevation"].to_numpy()
        n_night = int((elev < solar.NIGHT_DEG).sum())
        cap = d.bound_max or float(v.max())
        wins = QL.example_windows(q, q["night"])
        conf = _conf(0.90 if nn == 0 else 0.80)
        adder.add(
            column=tgt, confidence=conf,
            finding=(f"{n_night:,} periods fall at night (sun more than 2° below the horizon). "
                     f"{nn:,} of them show output above {solar.DEFAULT_NIGHT_FRAC:.1%} of capacity "
                     f"({solar.DEFAULT_NIGHT_FRAC * cap:,.3f}): a solar plant cannot produce "
                     f"then, so these are stale values. Every other night reading is used as 0."),
            action="fc_flag", label="Flag output at night as a stale value; night = 0",
            impact="A value repeated into the night is not output. Zero and repeated values "
                   "are judged as defects in daylight only, so the night's zeros are not "
                   "mistaken for placeholders.",
            alternatives=_alts(
                {"action": "fc_flag", "label": "Flag output at night; night = 0", "confidence": conf,
                 "params": {"rule": {**rule, "scope": "both"}},
                 "why": "Physics: no sunlight, no generation."},
                [{"action": "fc_flag", "label": "Leave night values as they are (rule off)",
                  "confidence": _FLOOR, "params": {"rule": {**rule, "scope": "off"}},
                  "why": "Night readings are kept as real values, including stale ones."}]),
            params={"rule": {**rule, "scope": "both"}, "issue_count": nn},
            auto_allowed=nn == 0,
            evidence=dict(frame=_quality_frame(q, ["night"]),
                          positions=([p for w in wins for p in w["positions"]][:18]
                                     or _sample_positions(n)),
                          kind="issue" if nn else "context",
                          criterion="Night periods with output, and the periods around them."
                          if nn else "No night period shows output; rows shown for context.",
                          statistics={"night_periods": n_night, "flagged": nn,
                                      "threshold": solar.DEFAULT_NIGHT_FRAC * cap},
                          matching_rows=nn, focus_columns=["value", "night"]))

    # ── solar: dead readings, and days left out of training only ─────────────
    if solar_cfg is not None:
        rule = {"rule": "dead", "max_frac": solar.DEFAULT_DEAD_FRAC}
        q = _flag(state, d, grid, [{"rule": "missing"}, rule])
        nd = int(q["dead"].sum())
        cap = d.bound_max or float(v.max())
        wins = QL.example_windows(q, q["dead"])
        conf = _conf(0.85 if nd else 0.90)
        adder.add(
            column=tgt, confidence=conf,
            finding=(f"{nd:,} periods have the sun more than {solar.DEAD_DEG:g}° up and a reading at or "
                     f"below {solar.DEFAULT_DEAD_FRAC:.1%} of capacity ({solar.DEFAULT_DEAD_FRAC * cap:,.3f}). "
                     f"Even heavy cloud leaves some light: a reading that low under a high sun is a "
                     f"sensor or plant that is not reporting."),
            action="fc_flag", label="Flag readings near zero under a high sun (dead sensor or outage)",
            impact="A dead reading teaches the model that a sunny day can give nothing. Flagged "
                   "periods are left out of the targets and the inputs; nothing is filled in.",
            alternatives=_alts(
                {"action": "fc_flag", "label": "Flag them", "confidence": conf,
                 "params": {"rule": {**rule, "scope": "both"}}, "why": "Not weather."},
                [{"action": "fc_flag", "label": "Leave them as they are (rule off)", "confidence": _FLOOR,
                  "params": {"rule": {**rule, "scope": "off"}}, "why": "Kept as real readings."}]),
            params={"rule": {**rule, "scope": "both"}, "issue_count": nd}, auto_allowed=nd == 0,
            evidence=dict(frame=_quality_frame(q, ["dead"]),
                          positions=([p for w in wins for p in w["positions"]][:18] or _sample_positions(n)),
                          kind="issue" if nd else "context",
                          criterion="Dead readings under a high sun, with the periods around them."
                          if nd else "No dead reading; rows shown for context.",
                          statistics={"flagged": nd, "threshold": solar.DEFAULT_DEAD_FRAC * cap},
                          matching_rows=nd, focus_columns=["value", "dead"]))
        rule_d = {"rule": "day_filter", "max_ratio": solar.DAY_MAX_RATIO}
        q2 = _flag(state, d, grid, [{"rule": "missing"}, {**rule, "scope": "both"}])
        t = solar.day_filter(q2, solar_cfg, d)
        nx = int(t["exclude"].sum())
        n_hi, n_dead = int(((t["ratio"] > solar.DAY_MAX_RATIO) & (t["share"] >= 0.6)).sum()), int((t["dead"] > 0).sum())
        conf = _conf(0.70 if nx else 0.85)
        frame = t[t["exclude"]].head(40) if nx else t.head(10)
        frame.index.name = "day"
        adder.add(
            column=tgt, confidence=conf,
            finding=(f"{nx:,} of {len(t):,} days would be left out of TRAINING: {n_hi:,} with more energy "
                     f"than {solar.DAY_MAX_RATIO:g} x their clear-sky envelope (a scale or sensor fault) and "
                     f"{n_dead:,} with a dead reading. They stay in every test window and the hold-out: a "
                     f"live forecast cannot know in advance that a day will be faulty, so leaving such days "
                     f"out of a test would flatter it."),
            action="fc_flag", label="Leave implausible days out of training only",
            impact="A faulty day pulls the model towards numbers the plant never produced. Removing it "
                   "from training only keeps every score honest.",
            alternatives=_alts(
                {"action": "fc_flag", "label": "Leave them out of training only", "confidence": conf,
                 "params": {"rule": {**rule_d, "scope": "both"}}, "why": "Training learns from plausible days."},
                [{"action": "fc_flag", "label": "Train on every day (rule off)", "confidence": _conf(1 - conf),
                  "params": {"rule": {**rule_d, "scope": "off"}}, "why": "The flagged periods are removed already."}]),
            params={"rule": {**rule_d, "scope": "both"}, "issue_count": nx}, auto_allowed=False,
            evidence=dict(frame=frame.round(3), positions=list(range(len(frame))),
                          kind="issue" if nx else "context",
                          criterion="Days that would be left out of training, with their energy ratio.",
                          statistics={"days": len(t), "excluded": nx, "too_bright": n_hi, "dead": n_dead},
                          matching_rows=nx, focus_columns=["ratio", "dead", "exclude"]))

    # ── sudden changes: listed, never removed automatically ──────────────────
    step = v.diff().abs()
    scale = d.bound_max if d.bound_max else span
    if scale:
        big = step > 0.5 * scale
        nj = int(big.sum())
        if nj:
            q = _flag(state, d, grid, [{"rule": "missing"}])
            q["sudden_change"] = big
            wins = QL.example_windows(q, big, context=3, max_windows=4)
            adder.add(
                column=tgt, confidence=0.50,
                finding=(f"{nj:,} period(s) change by more than half the range "
                         f"({0.5 * scale:,.3f}) from one period to the next. A fault, a "
                         f"cut-back and a real event look alike in the numbers, so none is "
                         f"removed."),
                action="fc_keep_values", label="Keep these readings (review the examples)",
                impact="Sudden rises and falls are real and are what the forecast is judged "
                       "on. Remove one only when a known fault or data rule explains it.",
                alternatives=[{"action": "fc_keep_values", "label": "Keep these readings",
                               "confidence": 0.50, "params": {},
                               "why": "No statistical rule removes a real event."}],
                params={"issue_count": nj}, auto_allowed=False,
                evidence=dict(frame=_quality_frame(q, ["sudden_change"]),
                              positions=[p for w in wins for p in w["positions"]][:20],
                              kind="issue",
                              criterion="Changes larger than half the range between two "
                                        "periods, with three periods either side.",
                              statistics={"sudden_changes": nj, "threshold": 0.5 * scale},
                              matching_rows=nj, focus_columns=["value", "sudden_change"]))
    cards = adder.finish()
    log.info(f"Quality stage for {job_id[:8]}: {len(cards)} card(s).")
    return cards


def _execute_quality(job, decisions, skipped_pending, df, db) -> dict:
    state = get_state(job)
    d = _description(state)
    rules, out = [{"rule": "missing", "scope": "both"}], []
    for card, action, params, decided_by in decisions:
        if action == "fc_keep_values":
            out.append(_log(job, "fc_quality", card.column_name, action, {}, {},
                            {"note": "readings kept; nothing removed"}, decided_by, db,
                            new_version=True))
            continue
        if action != "fc_flag":
            raise ValueError(f"'{action}' is not a Quality action.")
        rule = dict(params.get("rule") or {})
        if rule.get("rule") not in QL.RULES + ("night", "dead", "day_filter") or rule.get("scope", "both") not in QL.SCOPES:
            raise ValueError(f"Not a valid quality rule: {rule}.")
        if rule["rule"] != "missing":
            rules.append(rule)
    q = _readings(job, df, d, rules, {**state, "drivers": None})
    summary = QL.flag_summary(q)
    for card, action, params, decided_by in decisions:
        if action != "fc_flag":
            continue
        rule = params["rule"]
        key = {"missing": ["missing"], "bounds": ["out_of_bounds", "clipped"],
               "frozen": ["frozen_target", "frozen_input"], "night": ["night"], "dead": ["dead"],
               "day_filter": [],
               "placeholder": ["placeholder_target", "placeholder_input"]}[rule["rule"]]
        key = [k for k in key if k in summary]
        out.append(_log(job, "fc_quality", card.column_name, action, {"rule": rule},
                        {"periods": summary["periods"]},
                        {k: summary[k] for k in key} | {"scope": rule.get("scope", "both")},
                        decided_by, db, new_version=True))

    new = _write_quality_columns(df, d, q)
    out.append(_quality_columns_log(job, state, d, rules, q, df, new, db))
    db.commit()                 # the rows must exist before the commit below stamps them
    snap = commit_dataframe(job, new, "fc_quality", db)
    state.update(rules=rules, quality_summary=summary, quality_executed=True)
    for k in ("plan", "baseline", "baseline_table", "spec"):
        state.pop(k, None)
    _save_state(job, state, db)
    job.row_count, job.column_count = snap.row_count, snap.column_count
    db.commit()
    return _result(job, new, out, skipped_pending, snapshot=snap,
                   extra={"summary": summary, "rules": rules})


# ═════════════════════════════════════════════════════════════════════════════
# Stage 4: Weather (drivers)
# ═════════════════════════════════════════════════════════════════════════════
MAX_RUNS_PER_STAGE = 12000        # a guard against asking the service for years of runs by accident
EVIDENCE_SHARE = 2 / 3            # the early part of the data: the later part is left for testing


# ── the Weather stage in the background: downloads can take minutes ─────────
_WEATHER_PROGRESS: dict = {}


def weather_progress(job_id: str) -> dict:
    """{"state": idle|running|done|failed, "done", "total", "message", "error"}."""
    p = _WEATHER_PROGRESS.get(job_id)
    if not p:
        return {"state": "idle", "done": 0, "total": 0}
    out = {k: v for k, v in p.items() if k != "store"}
    if p.get("store") is not None and p["state"] == "running":
        out["done"] = min(int(p["store"].downloaded), int(p.get("total") or 0)) if p.get("total") else int(p["store"].downloaded)
    return out


def start_drivers_stage(job_id: str, inputs: dict | None = None,
                        auto_approve_threshold: float = 0.90) -> dict:
    """Start the Weather stage in a background thread; follow it with
    weather_progress(). The cards appear when it is done."""
    import threading
    from app.db.session import SessionLocal
    if (_WEATHER_PROGRESS.get(job_id) or {}).get("state") == "running":
        raise ValueError("The Weather stage is already running for this dataset.")
    _WEATHER_PROGRESS[job_id] = {"state": "running", "done": 0, "total": 0,
                                 "message": "Checking which weather runs are needed…", "store": None}

    def work():
        db = SessionLocal()
        try:
            cards = run_drivers_stage(job_id, db, inputs, auto_approve_threshold)
            _WEATHER_PROGRESS[job_id].update(state="done", message=f"{len(cards)} card(s) to review",
                                             cards=len(cards), store=None)
        except Exception as e:                    # reported to the page, never swallowed
            _WEATHER_PROGRESS[job_id].update(state="failed", error=str(e), store=None)
        finally:
            db.close()

    threading.Thread(target=work, name=f"weather-{job_id[:8]}", daemon=True).start()
    return weather_progress(job_id)


def run_drivers_stage(job_id: str, db: Session, inputs: dict | None = None,
                      auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """Propose the weather models. `inputs` are site facts only a person has:
    domain ("wind" | "solar"), latitude, longitude, utc_offset_hours, the
    domain's settings (wind: hub_height_m; solar: tilt, azimuth), and optionally
    models (names from the catalog; default: all), cache_dir, site_name, offline.
    The stage downloads the runs it does not hold yet, then measures each model
    against the plant's own readings."""
    job = _job(job_id, db)
    state, d, readings = _ready_readings(job, db)
    site = {**(state.get("site") or {}),
            **{k: v for k, v in (inputs or {}).items() if v is not None}}
    need = ["domain", "latitude", "longitude", "utc_offset_hours"]
    missing = [k for k in need if site.get(k) is None]
    if missing:
        raise ValueError("The Weather stage needs these site facts first: " + ", ".join(missing) + ".")
    module = MODULES.get(site["domain"])
    missing = [k for k in module.required_settings(site) if site.get(k) is None]
    if missing:
        raise ValueError(f"The {site['domain']} module needs: " + ", ".join(missing) + ".")
    if not (-90 <= float(site["latitude"]) <= 90 and -180 <= float(site["longitude"]) <= 180):
        raise ValueError("Latitude or longitude is out of range.")
    names = list(site.get("models") or DR.DEFAULT_MODELS)
    unknown = [n for n in names if n not in DR.CATALOG]
    if unknown:
        raise ValueError(f"Unknown weather model(s) {unknown}. Known: {list(DR.CATALOG)}.")
    state["site"] = site
    _save_state(job, state, db)
    _clear_cards(job_id, "fc_drivers", db)

    horizon_h = d.horizon.total_seconds() / 3600.0
    sources = {}                                  # catalog name -> {"runs": name, "day_old": name}
    models_cfg = {}
    for n in names:
        only = bool(DR.CATALOG[n].get("day_old_only"))
        sources[n] = {}
        if not only:
            models_cfg[n] = {k: v for k, v in DR.CATALOG[n].items()}
            sources[n]["runs"] = n
        if site.get("day_old", True) or only:
            try:
                dn, dm = DR.day_old(n, horizon_h)
                models_cfg[dn] = dm
                sources[n]["day_old"] = dn
            except ValueError:
                pass                              # horizon too long for day-old values
    cfg = {**{k: v for k, v in site.items() if k != "models"}, "models": models_cfg}
    ds = driver_set(cfg, d)
    usable = readings["clean_target"].dropna()
    cut = usable.index[int(len(usable) * EVIDENCE_SHARE)]
    X = RT.training_table(readings, d)
    issues = pd.DatetimeIndex(X["issue"].unique())
    todo = sum(len(ds.store.downloads_needed(n, models_cfg[n], ds.runs_needed(n, issues)))
               for n in names if "runs" in sources[n])
    if todo > MAX_RUNS_PER_STAGE:
        raise ValueError(f"{todo:,} weather runs would have to be downloaded for {len(names)} model(s). "
                         f"Name fewer models, or use a shorter history (limit {MAX_RUNS_PER_STAGE:,}).")
    prog = _WEATHER_PROGRESS.get(job_id)
    if prog is not None and prog.get("state") == "running":
        ds.store.downloaded = 0
        months = sum(len(pd.period_range(issues.min(), issues.max(), freq="M"))
                     for n in models_cfg if DR.is_day_old(models_cfg[n]))
        prog.update(total=todo + months, store=ds.store,
                    message="Downloading weather runs (each is kept, so this happens once)…")
    counts = ds.ensure(issues)
    if prog is not None and prog.get("state") == "running":
        prog.update(message="Measuring each weather model against the readings…", store=None,
                    done=prog.get("total", 0))
    X = RT.attach_drivers(X, ds, readings, d)
    early = X[(X.index < cut) & X["k"].isin(d.delivered) & X["target"].notna()]
    key_col = module.KEY_COLUMN
    first_issue, last_issue = issues.min(), issues.max()

    def measure(name):
        age = X.groupby("issue")[f"nwp_{name}_run_age_h"].first()
        covered = age.notna()
        first = age.index[covered.to_numpy()].min() if covered.any() else None
        if key_col:
            col = f"nwp_{name}_{key_col}"
        else:                          # no single column: the variable that moves most with the target
            best, col = -1.0, f"nwp_{name}_run_age_h"
            for c in [c for c in early.columns if c.startswith(f"nwp_{name}_x_")]:
                pr = early[["target", c]].dropna()
                r = abs(float(pr["target"].corr(pr[c], method="spearman"))) if len(pr) >= 50 else -1.0
                if np.isfinite(r) and r > best:
                    best, col = r, c
        pair = early[["target", col]].dropna() if col in early else pd.DataFrame()
        corr = float(pair["target"].corr(pair[col], method="spearman")) if len(pair) >= 50 else float("nan")
        if not key_col and np.isfinite(corr):
            corr = abs(corr)           # a temperature may move against demand: the strength counts
        return {"name": name, "coverage": float(covered.mean()), "first": first,
                "since": float(covered[age.index >= first].mean()) if first is not None else 0.0,
                "corr": corr, "periods": int(len(pair)), "col": col}

    adder = _Adder(job, "fc_drivers", db, auto_approve_threshold)
    for n in names:
        only = "runs" not in sources[n]
        model = models_cfg[n] if not only else dict(DR.CATALOG[n])
        label = model.get("label", n)
        mr = measure(n) if not only else {"name": n, "coverage": 0.0, "first": None, "since": 0.0,
                                          "corr": float("nan"), "periods": 0, "col": ""}
        md = measure(sources[n]["day_old"]) if "day_old" in sources[n] else None
        ok = lambda m: m is not None and np.isfinite(m["corr"]) and m["corr"] > 0.2
        # fresher runs when they cover most of the history; day-old values when they
        # reach much further back
        both = mr["coverage"]                     # forecast times covered by runs or day-old values
        if md is not None and only:
            both = md["coverage"]
        elif md is not None:
            a1 = X.groupby("issue")[f"nwp_{mr['name']}_run_age_h"].first().notna()
            a2 = X.groupby("issue")[f"nwp_{md['name']}_run_age_h"].first().notna()
            both = float((a1 | a2).mean())
        if only:
            choice = "day_old" if ok(md) and md["coverage"] >= 0.5 else "skip"
        elif ok(mr) and mr["coverage"] >= 0.6 and both < mr["coverage"] + 0.2:
            choice = "runs"
        elif ok(md) and both > mr["coverage"] + 0.2 and mr["first"] is not None and mr["since"] >= 0.5                 and md["coverage"] < both - 0.1:
            choice = "mixed"                      # each form covers a part the other does not
        elif ok(md) and md["coverage"] > mr["coverage"] + 0.2:
            # runs where they exist and day-old values before: fresh weather for the
            # recent part (and live), the long history for training
            # (same model: the day-old values already show it moves with the series; the
            # runs only have to be there reliably once their archive begins)
            choice = "mixed" if mr["first"] is not None and mr["since"] >= 0.5 else "day_old"
        elif ok(mr) and mr["since"] >= 0.5:
            choice = "runs"
        else:
            choice = "skip"
        chosen = (md if only and md is not None else mr) if choice in ("runs", "skip") else md
        if choice == "mixed":
            chosen = {**md, "coverage": both}
        corr_c = chosen["corr"] if np.isfinite(chosen["corr"]) else 0.0
        conf = _conf(0.35 + 0.25 * chosen["coverage"] + 0.35 * max(corr_c, 0.0))
        if choice == "skip":
            conf = _conf(max(0.55, 1 - conf))
        dname = sources[n].get("day_old")
        dm = models_cfg.get(dname) if dname else None

        def text(m, what):
            if m is None:
                return ""
            head = (f"{what}: {counts[m['name']]['cached']:,} of {counts[m['name']]['runs']:,} "
                    f"{'months' if what.startswith('Day-old') else 'runs'} held; "
                    f"{m['coverage']:.1%} of all forecast times have a value"
                    + (f" (from {m['first']:%Y-%m-%d})" if m["first"] is not None else "") + ". ")
            return head + (f"Rank correlation with what the plant did (first two thirds of the "
                           f"data, delivered periods): {m['corr']:+.2f} on {m['periods']:,} periods. "
                           if np.isfinite(m["corr"]) else "Too few periods to measure how it moves "
                                                          "with the plant. ")

        use_runs = {"action": "fc_use_driver", "label": f"Use {label}, as published runs",
                    "confidence": conf if choice == "runs" else _conf(min(1 - conf, 0.6)),
                    "params": {"model": n, "settings": model},
                    "why": f"The newest run published at least {model['delay_h']:g} h before each "
                           f"forecast: the freshest weather, but archived only for recent months."}
        margin = {"action": "fc_use_driver",
                  "label": f"Use {label}, as published runs, with a longer publication delay "
                           f"({model['delay_h'] + 1:g} h)",
                  "confidence": use_runs["confidence"] - 0.10,
                  "params": {"model": n, "settings": {**model, "delay_h": model["delay_h"] + 1}},
                  "why": "A wider safety margin: an older run is read when the newest one is close "
                         "to its publication time."}
        alts = [] if only else [use_runs, margin]
        day_alt = None
        if dm is not None:
            alts.append({"action": "fc_use_driver", "label": f"Use {label}, day-old (longer history)",
                         "confidence": conf if choice == "day_old" else _conf(min(1 - conf, 0.6)),
                         "params": {"model": dname, "settings": dm},
                         "why": f"For each hour, the forecast issued {dm['day']} x 24 h before it "
                                f"(Open-Meteo's free Previous Runs service): staler, but archived "
                                f"for about two years, so far more history can be used."})
        day_alt = alts[-1] if dm is not None else None
        mixed_alt = None
        if dm is not None and not only:
            alts.append({"action": "fc_use_driver",
                         "label": f"Use {label}: published runs, and day-old values before them (longest history)",
                         "confidence": conf if choice == "mixed" else _conf(min(1 - conf, 0.6)),
                         "params": {"model": n, "settings": {**model, "fill_day_old": dm["day"]}},
                         "why": "Fresh runs wherever they exist (and always live); before the archive of "
                                "runs begins, the day-old values, marked by a flag the model can use."})
        skip = {"action": "fc_skip_driver", "label": f"Do not use {label}",
                "confidence": conf if choice == "skip" else _conf(1 - conf), "params": {"model": n},
                "why": "The model is not downloaded for live runs and never reaches the forecast."}
        alts.append(skip)
        mixed_alt = alts[-2] if dm is not None and not only else None
        rec = {"runs": use_runs, "day_old": day_alt or use_runs, "mixed": mixed_alt or use_runs,
               "skip": skip}[choice]
        alts = [rec] + [a for a in alts if a is not rec]
        sample = early[early[chosen["col"]].notna()] if chosen["col"] in early else early
        day = sample.index.normalize().unique()
        day = day[len(day) // 2] if len(day) else None
        cols = ["issue", "k", "target", chosen["col"], f"nwp_{chosen['name']}_run_age_h"]
        frame = sample[sample.index.normalize() == day][[c for c in cols if c in sample]].copy() \
            if day is not None else pd.DataFrame({"target": []})
        frame.index.name = "period_start"
        adder.add(
            column=None, confidence=conf,
            finding=(f"{label}. " + ("" if only else text(mr, "Published runs")) + text(md, "Day-old values")
                     + ("It is offered as day-old values only: its publication delay has not been measured. "
                        if only else "")
                     + (f"Together they cover {both:.1%} of all forecast times. " if md is not None else "")
                     + f"Your data runs from {first_issue:%Y-%m-%d} to {last_issue:%Y-%m-%d}. "
                     + f"Publication delay used for runs: {model['delay_h']:g} h after the run starts"
                     + (f"; day-old values are issued {dm['day']} x 24 h before their hour, which is "
                        f"enough for this {horizon_h:g} h horizon." if dm is not None else ".")),
            action=rec["action"], label=rec["label"],
            impact="Weather is read only once it was published, in training exactly as live, so "
                   "the backtest never sees a forecast a live run could not have had. Whether the "
                   "model then improves the forecast is tested in “Model: weather models”; this "
                   "card decides whether it is available at all, and in which form.",
            alternatives=alts,
            params={**rec["params"], "issue_count": 0,
                    "numbers": {"runs": {k: v for k, v in mr.items() if k not in ("first", "col")},
                                "day_old": ({k: v for k, v in md.items() if k not in ("first", "col")}
                                            if md else None),
                                "rank_correlation": chosen["corr"], "recommended_source": choice}},
            auto_allowed=False,
            evidence=dict(frame=frame.round(4), positions=list(range(min(len(frame), 16))),
                          kind="context",
                          criterion="One day of delivered periods: what the plant did and what "
                                    "the recommended form of this weather model had forecast for "
                                    "the same period, with the age of what was read.",
                          statistics={"runs": counts.get(n), "day_old": counts.get(dname),
                                      "rank_correlation": None if not np.isfinite(chosen["corr"])
                                      else round(chosen["corr"], 4),
                                      "publication_delay_h": model["delay_h"],
                                      "evidence_ends": cut.isoformat()},
                          matching_rows=None, focus_columns=["target", chosen["col"]],
                          row_number_note="Rows are delivered periods of one day, in time order.",
                          sample_note="Real values: the plant's cleaned readings and the weather "
                                      "model's forecast a forecast at that time could have read."))
    # ── solar: output cut back under a sky the weather model calls clear ─────
    primary = next((n for n in names if (counts.get(n) or {}).get("cached")), None) or next(
        (sources[n]["day_old"] for n in names if "day_old" in sources[n]
         and counts[sources[n]["day_old"]]["cached"]), None)
    if site["domain"] == "solar" and primary is not None:
        from app.forecasting.modules import solar
        grid = readings[["value"]]
        cs = solar.clearsky(grid.index, cfg, d.period)
        ev = np.asarray(grid.index < cut)
        cap = d.bound_max or float(np.nanmax(grid["value"].to_numpy(dtype=float)))
        fitted = ({k: v for k, v in site["clearsky_power"].items() if k in ("mw_per_kwm2", "ac_cap", "capacity")}
                  if site.get("clearsky_power") else
                  solar.fit_clearsky_power(readings["clean_target"].to_numpy(dtype=float)[ev],
                                           cs["cs_poa"].to_numpy()[ev], cap))
        kt = solar.asof_kt(grid.index, ds, primary)
        flag = solar.curtailed_flags(grid, cfg, d, kt, fitted)
        clear = (cs["elevation"].to_numpy() > solar.CURTAIL_DEG) \
            & (kt.to_numpy() >= solar.DEFAULT_CURTAIL_KT) & grid["value"].notna().to_numpy()
        nc, n_clear = int(flag.sum()), int(clear.sum())
        runs = QL._runs(flag)
        in_runs = sum(ln for _, ln in runs if ln >= 4)
        conf = _conf(0.50 + 0.35 * (in_runs / nc)) if nc else 0.80
        rule = {"rule": "curtailed", "ratio": solar.DEFAULT_CURTAIL_RATIO,
                "min_kt": solar.DEFAULT_CURTAIL_KT, "model": primary, "fitted": fitted}
        frame = pd.DataFrame({"value": grid["value"], "clear_sky_power": solar.clearsky_power(cs["cs_poa"], fitted),
                              "forecast_clear_sky_index": kt, "curtailed": flag}).round(3)
        frame.index.name = "period_start"
        wins = QL.example_windows(frame, flag, context=3)
        on = {"action": "fc_flag_curtailed", "confidence": conf,
              "label": "Flag these periods as curtailed (not weather)",
              "params": {"rule": {**rule, "scope": "both"}},
              "why": "They are removed from the targets and from the inputs."}
        off = {"action": "fc_flag_curtailed", "confidence": _conf(1 - conf) if nc else _FLOOR,
               "label": "Leave them in (rule off)", "params": {"rule": {**rule, "scope": "off"}},
               "why": "They are treated as ordinary output: the model will learn that clear "
                      "skies sometimes give low output."}
        adder.add(
            column=d.target_column, confidence=conf,
            finding=(f"Clear-sky power fitted on the early data: {fitted['mw_per_kwm2']:g} per kW/m² "
                     f"of sunlight on the panels, capped at {fitted['ac_cap']:g}. Of {n_clear:,} "
                     f"periods with the sun above {solar.CURTAIL_DEG:g}° and a forecast clear-sky "
                     f"index of at least {solar.DEFAULT_CURTAIL_KT:g} ({models_cfg[primary]['label']}, "
                     f"from a run published before the period), {nc:,} show output below "
                     f"{solar.DEFAULT_CURTAIL_RATIO:.0%} of clear-sky power"
                     + (f", {in_runs:,} of them in runs of 4 or more." if nc else
                        ": none today, and the rule stays on for new data.")),
            action="fc_flag_curtailed", label=on["label"],
            impact="A cut-back by the grid or a limit is not weather. No weather model can "
                   "explain it, so these periods must not teach the model that clear skies give "
                   "low output. The flag reads only weather published before each period, so "
                   "a live run can compute it too.",
            alternatives=[on, off], params={"rule": {**rule, "scope": "both"}, "issue_count": nc},
            auto_allowed=False,
            evidence=dict(frame=frame, positions=([p for w in wins for p in w["positions"]][:20]
                                                  or _sample_positions(len(frame))),
                          kind="issue" if nc else "context",
                          criterion="Periods flagged as curtailed with three periods either side: "
                                    "output, clear-sky power and the forecast clear-sky index.",
                          statistics={"flagged": nc, "clear_periods": n_clear, "in_runs_of_4": in_runs,
                                      "clear_sky_power": fitted},
                          matching_rows=nc, focus_columns=["value", "clear_sky_power", "curtailed"]))
    cards = adder.finish()
    log.info(f"Weather stage for {job_id[:8]}: {len(cards)} card(s), "
             f"{ds.store.downloaded} run(s) downloaded.")
    return cards


def _execute_drivers(job, decisions, skipped_pending, df, db) -> dict:
    state = get_state(job)
    site = state.get("site") or {}
    models, out, curtail = {}, [], None
    for card, action, params, decided_by in decisions:
        if action == "fc_flag_curtailed":
            curtail = (dict(params.get("rule") or (card.params or {}).get("rule") or {}), decided_by)
            continue
        name = params.get("model") or (card.params or {}).get("model")
        if action == "fc_use_driver":
            models[name] = params.get("settings") or (card.params or {}).get("settings")
        elif action != "fc_skip_driver":
            raise ValueError(f"'{action}' is not a Weather action.")
        out.append(_log(job, "fc_drivers", None, action, {"model": name,
                        **({"settings": models[name]} if name in models else {})}, {},
                        {"used": name in models}, decided_by, db))
    base = lambda n: (models[n] or {}).get("base") or n
    order = list(DR.CATALOG)
    ordered = {n: models[n] for n in sorted(models, key=lambda n: (order.index(base(n))
                                                                  if base(n) in order else 99, n))}
    cfg = ({**{k: v for k, v in site.items() if k != "models"}, "models": ordered}
           if ordered or site.get("domain") == "solar" else None)
    if (cfg or None) != (state.get("drivers") or None):
        for k in ("baseline", "baseline_table", "spec", "model_table"):
            state.pop(k, None)
    state["drivers"] = cfg
    snap, new = None, df
    if curtail is not None:
        rule, decided_by = curtail
        d = _description(state)
        rules = [r for r in state.get("rules", []) if r.get("rule") != "curtailed"]
        if rule.get("scope", "both") != "off":
            if rule.get("model") not in ordered:
                raise ValueError(f"The curtailment rule reads the weather model '{rule.get('model')}'. "
                                 f"Use that model, or switch the rule off.")
            rules.append(rule)
        q = _readings(job, df, d, rules, state)
        summary = QL.flag_summary(q)
        new = _write_quality_columns(df, d, q)
        out.append(_log(job, "fc_drivers", d.target_column, "fc_flag_curtailed", {"rule": rule},
                        {"periods": summary["periods"]},
                        {"curtailed": summary.get("curtailed", 0), "scope": rule.get("scope", "both"),
                         "usable_target": summary["usable_target"],
                         "note": "stored for the exported script: new data needs the weather runs"},
                        decided_by, db, new_version=True))
        out.append(_quality_columns_log(job, state, d, rules, q, df, new, db))
        db.commit()
        snap = commit_dataframe(job, new, "fc_drivers", db)
        state.update(rules=rules, quality_summary=summary)
        for k in ("plan", "baseline", "baseline_table", "spec", "model_table"):
            state.pop(k, None)
    _save_state(job, state, db)
    return _result(job, new, out, skipped_pending, snapshot=snap,
                   extra={"drivers": cfg, "primary": next(iter(ordered), None),
                          "quality_summary": state.get("quality_summary")})


# ═════════════════════════════════════════════════════════════════════════════
# Stage 2b: Plant settings (optional) - settings a plug-in fits from the readings
# ═════════════════════════════════════════════════════════════════════════════
def _site_inputs(state: dict, inputs: dict | None) -> dict:
    site = {**(state.get("site") or {}),
            **{k: v for k, v in (inputs or {}).items() if v is not None and k in SITE_KEYS}}
    need = ["domain", "latitude", "longitude", "utc_offset_hours"]
    missing = [k for k in need if site.get(k) is None]
    if missing:
        raise ValueError("Plant settings need these site facts first: " + ", ".join(missing) + ".")
    module = MODULES.get(site["domain"])
    missing = [k for k in module.required_settings(site) if site.get(k) is None]
    if missing:
        raise ValueError(f"The {site['domain']} plug-in needs: " + ", ".join(missing) + ".")
    return site


def _evidence_end(readings: pd.DataFrame) -> pd.Timestamp:
    usable = readings["clean_target"].dropna()
    return usable.index[int(len(usable) * EVIDENCE_SHARE)]


def run_site_stage(job_id: str, db: Session, inputs: dict | None = None,
                   auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """Settings the series' plug-in can fit from its own readings (solar: the
    panel plane and the clear-sky power fit), each proposed as a card with the
    numbers behind it. Fitted on the early part of the data only."""
    job = _job(job_id, db)
    state, d, readings = _ready_readings(job, db)
    site = _site_inputs(state, inputs)
    module = MODULES.get(site["domain"])
    if not hasattr(module, "propose_settings"):
        raise ValueError(f"The {site['domain']} plug-in has no settings to fit from the readings. "
                         f"This stage is optional: go on to the next one.")
    state["site"] = site
    _save_state(job, state, db)
    _clear_cards(job_id, "fc_site", db)
    until = _evidence_end(readings)
    cfg = {k: v for k, v in site.items() if k not in ("models", "clearsky_power")}
    adder = _Adder(job, "fc_site", db, auto_approve_threshold)
    for p in module.propose_settings(readings, d, cfg, until):
        key, conf = p["key"], _conf(p["confidence"])
        frame = p["frame"]
        if key == "clearsky_power":
            fitted = p["value"]
            opts = [{"action": "fc_set_setting", "confidence": conf,
                     "label": f"Use one clear-sky power fit ({fitted['mw_per_kwm2']:g} per kW/m², cap "
                              f"{fitted['ac_cap']:g})",
                     "params": {"key": key, "mode": "site", "value": fitted, "until": str(until)},
                     "why": p["options"][0]["why"]},
                    {"action": "fc_set_setting", "confidence": _conf(1 - conf),
                     "label": "Fit it again within every test window",
                     "params": {"key": key, "mode": "per_window", "value": None},
                     "why": p["options"][1]["why"]}]
            label = opts[0]["label"]
        else:
            unit = p.get("unit", "")
            opts = []
            for i, o in enumerate(p["options"]):
                opts.append({"action": "fc_set_setting",
                             "confidence": conf if i == 0 else _conf(min(1 - conf, conf - 0.05)),
                             "label": o.get("label") or f"{p['title']}: {o['value']:g}{unit}",
                             "params": {"key": key, "value": o["value"]}, "why": o["why"]})
            label = opts[0]["label"]
        frame = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
        positions = (list(range(min(len(frame), 20))) if key != "clearsky_power" else
                     _sample_positions(len(frame), 12))
        adder.add(column=d.target_column, confidence=conf, finding=p["finding"],
                  action="fc_set_setting", label=label, impact=p["impact"], alternatives=opts,
                  params={**opts[0]["params"], "issue_count": 0}, auto_allowed=False,
                  evidence=dict(frame=frame, positions=positions, kind="context",
                                criterion=(f"{p['title']}: the numbers behind the proposal, from "
                                           f"readings before {until:%Y-%m-%d}."),
                                statistics={"fitted_until": str(until), "proposed": p["value"]},
                                focus_columns=[c for c in ("variation", "value", "clear_sky_power")
                                               if c in frame.columns],
                                row_number_note=("One row per candidate." if key != "clearsky_power"
                                                 else "Daylight periods spread over the early data."),
                                sample_note="Computed from the cleaned target of the analysed "
                                            "dataset version."))
    cards = adder.finish()
    log.info(f"Plant settings for {job_id[:8]}: {len(cards)} card(s).")
    return cards


def _execute_site(job, decisions, skipped_pending, df, db) -> dict:
    state = get_state(job)
    site = dict(state.get("site") or {})
    d = _description(state)
    chosen, out = {}, []
    for card, action, params, decided_by in decisions:
        if action != "fc_set_setting":
            raise ValueError(f"'{action}' is not a Plant settings action.")
        p = {**(card.params or {}), **(params or {})}
        chosen[p["key"]] = (p, decided_by)
    module = MODULES.get(site.get("domain"))
    if "mount" in chosen:
        v = dict(chosen["mount"][0]["value"])
        site["mount"] = v.get("mount", "fixed")
        if site["mount"] == "tracker":
            site["max_angle"] = float(v.get("max_angle", 60))
        elif v.get("tilt") is not None:
            site["tilt"] = float(v["tilt"])
    if "tilt" in chosen:
        site["tilt"] = float(chosen["tilt"][0]["value"])
    if "clearsky_power" in chosen:
        p = chosen["clearsky_power"][0]
        if p.get("mode") == "site":
            readings = _readings(job, df, d, state["rules"], state)
            until = pd.Timestamp(p.get("until") or _evidence_end(readings))
            # fitted again with the plane that was finally chosen, on the same early data
            site["clearsky_power"] = _refit_clearsky(module, readings, d, site, until)
        else:
            site.pop("clearsky_power", None)
    for key, (p, decided_by) in chosen.items():
        out.append(_log(job, "fc_site", d.target_column, "fc_set_setting",
                        {"key": key, **({"mode": p.get("mode")} if p.get("mode") else {})}, {},
                        {"value": site.get(key)}, decided_by, db))
    changed = any(site.get(k) != (state.get("site") or {}).get(k)
                  for k in ("tilt", "clearsky_power", "mount", "max_angle"))
    state["site"] = site
    if state.get("drivers"):
        state["drivers"] = {**state["drivers"], **{k: site.get(k) for k in ("tilt", "azimuth", "mount", "max_angle", "gcr")},
                            "clearsky_power": site.get("clearsky_power")}
        if not site.get("clearsky_power"):
            state["drivers"].pop("clearsky_power", None)
    if changed:
        for k in ("baseline", "baseline_table", "spec", "model_table"):
            state.pop(k, None)
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending, extra={"site": site})


def _refit_clearsky(module, readings, d, site, until) -> dict:
    """The clear-sky power fit for the chosen plane (when it differs from the proposed one)."""
    cs = module.clearsky(readings.index, site, d.period)
    power = readings["clean_target"].astype(float)
    ev = np.asarray(readings.index <= until)
    cap = float(d.bound_max or np.nanmax(power.to_numpy()))
    fitted = module.fit_clearsky_power(power.to_numpy()[ev], cs["cs_poa"].to_numpy()[ev], cap)
    return {**fitted, "fitted_until": str(until), "tilt": float(site.get("tilt", 0))}


# ═════════════════════════════════════════════════════════════════════════════
# Stage 2d: Known-ahead inputs (optional) - columns known before the period
# ═════════════════════════════════════════════════════════════════════════════
KNOWN_TOO_CLOSE = 0.98         # a column this close to the target is probably a measurement


def _known_grid(df: pd.DataFrame, d: Description, cols) -> pd.DataFrame:
    out = {}
    for c in cols:
        g = QL.to_grid(df[d.time_column], pd.to_numeric(df[c], errors="coerce") / d.unit_factor, d)
        out[f"ka_{c}"] = g["value"]
    return pd.DataFrame(out)


def run_known_stage(job_id: str, db: Session, inputs: dict | None = None,
                    auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """`inputs`: {"columns": {name: hours before the period start it is
    published, or null for "known any time ahead"}}. Whether a column is known
    ahead is a business fact; the stage measures what the data can show: how it
    moves with the target, and whether it looks like a measurement of the
    target itself (which would leak)."""
    job = _job(job_id, db)
    state, d, readings = _ready_readings(job, db)
    df = load_active_dataframe(job, db)
    cols = dict((inputs or {}).get("columns") or state.get("known_named") or {})
    if not cols:
        raise ValueError("Name the columns whose values are known before their period (a schedule, "
                         "a price forecast, a holiday flag) and how many hours before the period "
                         "each is published. This stage is optional.")
    bad = [c for c in cols if c not in df.columns or c in (d.target_column, d.time_column)]
    if bad:
        raise ValueError(f"Not usable as known-ahead inputs: {bad} (not a column, or the target / time).")
    state["known_named"] = cols
    _save_state(job, state, db)
    _clear_cards(job_id, "fc_known", db)
    grid = _known_grid(df, d, cols).reindex(readings.index)
    usable = readings["clean_target"].dropna()
    cut = usable.index[int(len(usable) * EVIDENCE_SHARE)]
    early = pd.concat([readings[["clean_target"]], grid], axis=1).loc[:cut]
    adder = _Adder(job, "fc_known", db, auto_approve_threshold)
    for c, hours in cols.items():
        v, y = early[f"ka_{c}"], early["clean_target"]
        ok = v.notna() & y.notna()
        corr = float(v[ok].corr(y[ok], method="spearman")) if ok.sum() >= 50 else float("nan")
        lagged = float(v[ok].corr(y.shift(int(d.steps_per_day))[ok], method="spearman")) \
            if ok.sum() >= 50 else float("nan")
        cover = float(grid[f"ka_{c}"].notna().mean())
        too_close = np.isfinite(corr) and abs(corr) >= KNOWN_TOO_CLOSE
        if too_close:
            conf, use = 0.85, False
        else:
            strength = abs(corr) if np.isfinite(corr) else 0.0
            conf, use = 0.45 + 0.4 * min(strength / 0.5, 1.0) * min(cover / 0.8, 1.0), True
        when = ("known any time ahead" if hours is None else
                f"published {float(hours):g} h before the period starts")
        h_note = ""
        if hours is not None and float(hours) * 3600 < d.horizon.total_seconds():
            h_note = (f" It is published less than the {PF._dur(d.horizon.total_seconds())} horizon "
                      f"ahead, so the furthest periods of a run read it as missing.")
        use_alt = {"action": "fc_use_known", "label": f"Use '{c}' as an input ({when})",
                   "confidence": _conf(conf if use else 1 - conf),
                   "params": {"column": c, "hours": hours},
                   "why": "Read at the forecast period, only when it was published by the forecast time."}
        skip_alt = {"action": "fc_skip_known", "label": f"Do not use '{c}'",
                    "confidence": _conf(1 - conf if use else conf), "params": {"column": c},
                    "why": "The column stays in the dataset but never reaches the model."}
        frame = pd.concat([readings[["clean_target"]], grid[[f"ka_{c}"]]], axis=1).loc[:cut].dropna()
        frame.index.name = "period_start"
        adder.add(
            column=c, confidence=conf,
            finding=(f"'{c}' is {when} (as entered). It has a value for {cover:.1%} of the periods. "
                     + (f"Over the first two thirds of the data it moves with the target: rank "
                        f"correlation {corr:+.2f} at the same period, {lagged:+.2f} with the target "
                        f"one day later. " if np.isfinite(corr) else
                        "Too few periods with both values to measure how it moves with the target. ")
                     + ("It follows the target almost exactly: it looks like a measurement of the "
                        "target, not something known in advance, and would leak the answer. "
                        if too_close else "") + h_note),
            action="fc_use_known" if use else "fc_skip_known",
            label=use_alt["label"] if use else skip_alt["label"],
            impact="Only you can say when this value is really known. If it is known later than "
                   "entered, the backtest looks better than any live forecast can be. Whether it "
                   "improves the model is then tested in “Model: inputs”.",
            alternatives=[use_alt, skip_alt] if use else [skip_alt, use_alt],
            params={**(use_alt if use else skip_alt)["params"], "issue_count": 0,
                    "numbers": {"rank_correlation": corr, "coverage": cover, "too_close": too_close}},
            auto_allowed=False,
            evidence=dict(frame=frame.round(4), positions=_sample_positions(len(frame), 12),
                          kind="context",
                          criterion=f"The target and '{c}' on the same periods, spread over the early data.",
                          statistics={"rank_correlation": None if not np.isfinite(corr) else round(corr, 4),
                                      "coverage": round(cover, 4), "published_hours_before": hours},
                          focus_columns=["clean_target", f"ka_{c}"],
                          row_number_note="Periods spread over the early data.",
                          sample_note="Real values of the analysed dataset version."))
    cards = adder.finish()
    log.info(f"Known-ahead inputs for {job_id[:8]}: {len(cards)} card(s).")
    return cards


def _execute_known(job, decisions, skipped_pending, df, db) -> dict:
    state = get_state(job)
    desc = dict(state.get("description") or {})
    known, out = dict(desc.get("known_ahead") or {}), []
    for card, action, params, decided_by in decisions:
        p = {**(card.params or {}), **(params or {})}
        c = p["column"]
        if action == "fc_use_known":
            known[c] = p.get("hours")
        elif action == "fc_skip_known":
            known.pop(c, None)
        else:
            raise ValueError(f"'{action}' is not a Known-ahead action.")
        out.append(_log(job, "fc_known", c, action, {"column": c, "hours": p.get("hours")}, {},
                        {"used": c in known}, decided_by, db))
    if known != (desc.get("known_ahead") or {}):
        desc["known_ahead"] = known
        state["description"] = desc
        for k in ("baseline", "baseline_table", "spec", "model_table"):
            state.pop(k, None)
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending, extra={"known_ahead": known})


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3a: Split plan
# ═════════════════════════════════════════════════════════════════════════════
def _ready_readings(job: PipelineJob, db: Session):
    state = get_state(job)
    d = _description(state)
    if not state.get("quality_executed"):
        raise ValueError("Review and execute the Quality flags stage first.")
    df = load_active_dataframe(job, db)
    return state, d, _readings(job, df, d, state["rules"], state)


def run_split_stage(job_id: str, db: Session,
                    auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    job = _job(job_id, db)
    state, d, readings = _ready_readings(job, db)
    _clear_cards(job_id, "fc_split", db)
    options = []
    for unit, length in (("month", 1), ("days", 14), ("days", 7)):
        for hold in (True, False):
            try:
                p = FD.propose(readings, d, unit, length, FD.DEFAULT_FOLDS, hold)
            except ValueError:
                continue
            options.append(({"unit": unit, "length": length, "n_folds": len(p["edges"]) - 1,
                             "holdout": hold}, p))
    if not options:
        raise ValueError("The series is too short for two test windows plus training "
                         "history before them. More history is needed before a model can "
                         "be checked honestly.")

    def describe(opt, p):
        unit = "calendar month" if opt["unit"] == "month" else f"{opt['length']}-day"
        return (f"{opt['n_folds']} {unit} test windows"
                + (", then a hold-out" if opt["holdout"] else ", no hold-out"))

    def confidence(opt, p):
        tests = [r for r in p["summary"] if r["window"].startswith("fold")]
        share = min(r["usable_share"] for r in tests)
        c = 0.45 + 0.30 * share + 0.05 * opt["n_folds"]
        return _conf(c if opt["holdout"] else c - 0.30)

    best_opt, best = options[0]
    emb = pd.Timedelta(seconds=best["embargo_seconds"])
    rec = {"action": "fc_set_plan", "label": describe(best_opt, best),
           "confidence": confidence(best_opt, best), "params": {"plan": best_opt},
           "why": "The longest windows the data supports, with a hold-out for a final check."}
    others = [{"action": "fc_set_plan", "label": describe(o, p), "confidence": confidence(o, p),
               "params": {"plan": o},
               "why": ("Shorter windows: more of them fit, each says less about a whole season."
                       if o["holdout"] else
                       "Nothing is kept back for a final check on data no decision was made on.")}
              for o, p in options[1:]]
    tests = [r for r in best["summary"] if r["window"].startswith("fold")]
    frame = pd.DataFrame(best["summary"]).set_index("window")
    adder = _Adder(job, "fc_split", db, auto_approve_threshold)
    adder.add(
        column=None, confidence=rec["confidence"],
        finding=(f"Usable data runs from {best['summary'][0]['start'][:10]} to "
                 f"{(best['holdout_end'] or best['edges'][-1])[:10]}. Proposed: "
                 f"{describe(best_opt, best)}. Each window is forecast by a model trained only "
                 f"on runs at least {PF._dur(emb.total_seconds())} before it (the horizon), so "
                 f"no training run reaches into a test window. The test windows hold "
                 f"{min(r['usable'] for r in tests):,} to {max(r['usable'] for r in tests):,} "
                 f"usable periods each." + _fitted_overlap(state, best)),
        action="fc_set_plan", label=describe(best_opt, best),
        impact="A forecast is always made for the future, so each test window lies after its "
               "training data. A random split is not offered: neighbouring rows share weather "
               "and readings, and would put near-copies of test rows into training.",
        alternatives=_alts(rec, others),
        params={"plan": best_opt, "issue_count": 0}, auto_allowed=False,
        evidence=dict(frame=frame, positions=list(range(len(frame))), kind="context",
                      criterion="Every window of the proposed plan, with its periods and how "
                                "many have a clean target.",
                      statistics={"embargo": PF._dur(emb.total_seconds()),
                                  "tuning_window_days": best["inner_days"],
                                  "holdout_start": best["holdout_start"]},
                      focus_columns=["usable", "usable_share"],
                      row_number_note="One row per window of the plan.",
                      sample_note="Counts computed from the cleaned target of the analysed "
                                  "dataset version."))

    # ── season check: a season the test windows do not cover ─────────────────
    season = FD.propose_season(readings, d, best)
    if season is not None:
        window = {k: season[k] for k in ("name", "start", "end")}
        conf = _conf(0.40 + 0.30 * season["usable_share"]
                     + 0.20 * season["days_from_test_windows"] / 182.0)
        rec = {"action": "fc_set_season", "label": f"Hold out {season['name']} as a season check",
               "confidence": conf, "params": {"season": window},
               "why": "A change must not lose in a season the test windows miss."}
        none = {"action": "fc_set_season", "label": "No season check", "confidence": conf - 0.25,
                "params": {"season": None},
                "why": "Changes are judged on the test windows only; they all fall in "
                       "one part of the year."}
        a, b = pd.Timestamp(season["start"]), pd.Timestamp(season["end"])
        ct = readings["clean_target"]
        w = ct[(ct.index >= a) & (ct.index < b)].to_frame("clean_target")
        w.index.name = "period_start"
        fold_months = sorted({pd.Timestamp(e).strftime("%b") for e in best["edges"][:-1]})
        adder.add(
            column=None, confidence=conf,
            finding=(f"The test windows start in {', '.join(fold_months)}; {season['name']} is "
                     f"about {season['days_from_test_windows']} days away from them in the year "
                     f"and no window covers it. It holds {season['usable']:,} usable periods "
                     f"({season['usable_share']:.0%} of the window). Held out with "
                     f"{FD.SEASON_BUFFER_DAYS} days removed on each side, "
                     f"{season['training_periods_left']:,} usable periods remain to train on."),
            action="fc_set_season", label=rec["label"],
            impact="For this check the model is trained on the rest of the data, before and "
                   "after the season, so it is not a forecast test. It answers one question: "
                   "does a change that wins on the test windows lose in another season? A "
                   "change that loses there is not recommended.",
            alternatives=_alts(rec, [none]),
            params={"season": window, "issue_count": 0}, auto_allowed=False,
            evidence=dict(frame=w, positions=_sample_positions(len(w), 8), kind="context",
                          criterion="Periods spread over the proposed season, with their "
                                    "cleaned target.",
                          statistics=season, focus_columns=["clean_target"]))
    return adder.finish()


def _fitted_overlap(state: dict, plan: dict) -> str:
    """A sentence when a setting fitted from the readings saw part of a test window."""
    cs = (state.get("site") or {}).get("clearsky_power") or {}
    until = cs.get("fitted_until")
    if until and pd.Timestamp(until) > pd.Timestamp(plan["edges"][0]):
        return (f" Note: the clear-sky power fit approved in Plant settings used readings up to "
                f"{pd.Timestamp(until):%Y-%m-%d}, after the first test window starts "
                f"({pd.Timestamp(plan['edges'][0]):%Y-%m-%d}); windows before that date are "
                f"slightly optimistic. Refit it per window in Plant settings to avoid this.")
    return ""


def _execute_split(job, decisions, skipped_pending, df, db) -> dict:
    state, d, readings = _ready_readings(job, db)
    out = []
    for card, action, params, decided_by in decisions:
        if action == "fc_set_season":
            if not state.get("plan"):
                raise ValueError("Decide the test windows before the season check.")
            window = params.get("season")
            state["plan"] = FD.with_season(state["plan"], window)
            for k in ("baseline", "baseline_table", "spec"):
                state.pop(k, None)
            out.append(_log(job, "fc_split", None, action, {"season": window}, {},
                            {"season_checks": state["plan"].get("season_checks", [])},
                            decided_by, db))
            continue
        if action != "fc_set_plan":
            raise ValueError(f"'{action}' is not a Split plan action.")
        o = params.get("plan") or {}
        plan = FD.propose(readings, d, o.get("unit", "auto"), int(o.get("length", 1)),
                          int(o.get("n_folds", FD.DEFAULT_FOLDS)), bool(o.get("holdout", True)))
        state["plan"] = plan
        for k in ("baseline", "baseline_table", "spec"):
            state.pop(k, None)
        out.append(_log(job, "fc_split", None, action, {"plan": o}, {},
                        {"edges": plan["edges"], "holdout_start": plan["holdout_start"],
                         "embargo_seconds": plan["embargo_seconds"]}, decided_by, db))
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending, extra={"plan": state.get("plan")})


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3b: experiments (target, features, loss, settings)
# ═════════════════════════════════════════════════════════════════════════════
_FRAMES: dict = {}          # (job id, version, description, rules, plan) -> (Frames, store)


def weather_cache_dir(cfg: dict) -> str:
    """Where a site's weather runs are kept: the directory named in the
    configuration, else one per site under the local storage folder."""
    if cfg.get("cache_dir"):
        return cfg["cache_dir"]
    from pathlib import Path
    from app.core.config import settings
    return str(Path(settings.LOCAL_STORAGE_DIR) / "weather_runs" / cfg["domain"]
               / f"{float(cfg['latitude']):.4f}_{float(cfg['longitude']):.4f}")


_DRIVER_SETS: dict = {}       # driver configuration -> DriverSet (its tables are costly to load)


SUGGEST_MONTHS = 12            # at most this many months of day-old values are read to rank variables
SUGGEST_MIN_CORR = 0.2


def suggest_weather_variables(job_id: str, db: Session, inputs: dict | None = None) -> dict:
    """Rank every Open-Meteo variable by how it moves with this series, from
    day-old values over (at most) the last SUGGEST_MONTHS months of the early
    data: one request per month for one weather model. The person chooses;
    this only suggests, and says why."""
    from app.forecasting.modules import general as GEN
    job = _job(job_id, db)
    state, d, readings = _ready_readings(job, db)
    site = {**(state.get("site") or {}),
            **{k: v for k, v in (inputs or {}).items() if v is not None and k in SITE_KEYS}}
    site.setdefault("domain", "general")
    missing = [k for k in ("latitude", "longitude", "utc_offset_hours") if site.get(k) is None]
    if missing:
        raise ValueError("To suggest weather variables these site facts are needed: " + ", ".join(missing) + ".")
    domain = site["domain"]
    MODULES.get(domain)
    name = (list(site.get("models") or []) or ["ecmwf"])[0]
    if name not in DR.CATALOG:
        raise ValueError(f"Unknown weather model '{name}'.")
    _, model = DR.day_old(name, d.horizon.total_seconds() / 3600.0)
    candidates = [v for v, m in DR.VARIABLE_CATALOG.items() if m.get("day_old")]
    cfg = {**site, "models": {}}
    store = DR.RunStore(weather_cache_dir(cfg), site["latitude"], site["longitude"], site["utc_offset_hours"],
                        candidates, fetch=not site.get("offline"), site_name=site.get("site_name"))
    cut = _evidence_end(readings)
    early = readings.loc[:cut]
    start = max(early.index.min(), cut - pd.DateOffset(months=SUGGEST_MONTHS))
    months = pd.period_range(DR.to_utc(start, site["utc_offset_hours"]), DR.to_utc(cut, site["utc_offset_hours"]), freq="M")
    parts = [store.month(model, m) for m in months]
    got = [p for p in parts if p is not None]
    y = early["clean_target"].loc[start:]
    mask = y.notna()
    if domain == "solar" and _solar_site({"site": site}) is not None:
        from app.forecasting.modules import solar
        mask &= solar.daylight(y.index, site, d.period).to_numpy()     # night says nothing about the sky
    corr = {}
    if got:
        h = pd.concat(got).drop_duplicates("time").sort_values("time").reset_index(drop=True)
        x = GEN.extra_blocks(h, candidates, d.period, y.index)
        for v in candidates:
            pair = pd.DataFrame({"y": y[mask], "x": x.loc[mask[mask].index, f"x_{v}"]}).dropna()
            if len(pair) >= 100 and pair["x"].std() > 0:
                corr[v] = (float(pair["y"].corr(pair["x"], method="spearman")), int(len(pair)))
    required = set(DR.DOMAIN_REQUIRED.get(domain, []))
    usual = set(DR.DOMAIN_SUGGESTED.get(domain, []))
    rows = []
    for v, meta in DR.VARIABLE_CATALOG.items():
        c, n = corr.get(v, (float("nan"), 0))
        measured = np.isfinite(c)
        strong = measured and abs(c) >= SUGGEST_MIN_CORR
        if v in required:
            reason = f"Needed by the {domain} plug-in."
        elif strong:
            reason = (f"Moves with your readings: rank correlation {c:+.2f} over {n:,} periods "
                      f"(day-old {DR.CATALOG[name]['label']}).")
        elif measured:
            reason = (f"Hardly moves with your readings (rank correlation {c:+.2f} over {n:,} periods)"
                      + ("; usual for this kind of series, so the model step can still test it." if v in usual else "."))
        elif not meta.get("day_old"):
            reason = ("Not available as day-old values, so it could not be measured"
                      + ("; usual for this kind of series." if v in usual else "."))
        else:
            reason = "Could not be measured: no day-old values for these months."
        rows.append({"name": v, "label": meta["label"], "unit": meta["unit"], "family": meta["family"],
                     "required": v in required, "usual": v in usual, "day_old": bool(meta.get("day_old")),
                     "rank_correlation": c if measured else None, "periods": n,
                     "suggested": bool(v in required or strong or (v in usual and not measured)),
                     "reason": reason})
    rows.sort(key=lambda r: (not r["required"], not r["suggested"],
                             -abs(r["rank_correlation"]) if r["rank_correlation"] is not None else 1))
    return {"domain": domain, "model": DR.CATALOG[name]["label"],
            "months_read": len(got), "months_wanted": len(months),
            "from": str(start), "to": str(cut), "variables": rows,
            "note": ("Measured on day-old values of the early part of your data only; the later part "
                     "is kept for testing. Whether a variable improves the forecast is decided later, "
                     "in “Model: inputs”, under the keep rule.")}


def _driver_cfg(state: dict) -> dict | None:
    """The job's outside-input configuration. Without a Weather stage, a plug-in
    whose site facts are complete still applies (solar: the sun, clear-sky
    persistence, night = 0); it simply has no weather models."""
    cfg = state.get("drivers")
    if cfg:
        return cfg
    site = state.get("site") or {}
    if not site.get("domain"):
        return None
    try:
        module = MODULES.get(site["domain"])
    except ValueError:
        return None
    if not hasattr(module, "run_inputs"):
        return None                     # nothing to add without weather (wind)
    need = ["latitude", "longitude", "utc_offset_hours"] + module.required_settings(site)
    if any(site.get(k) is None for k in need):
        return None
    return {**{k: v for k, v in site.items() if k != "models"}, "models": {}}


def driver_set(cfg: dict | None, d: Description, fetch: bool = True):
    """The DriverSet for a stored driver configuration (None when the job uses
    no weather)."""
    if not cfg or (not cfg.get("models") and cfg.get("domain") != "solar"):
        return None
    key = (BT.key(cfg), d.period_seconds, fetch)
    if key not in _DRIVER_SETS:
        if len(_DRIVER_SETS) > 4:
            _DRIVER_SETS.clear()
        module = MODULES.get(cfg["domain"])
        store = DR.RunStore(weather_cache_dir(cfg), cfg["latitude"], cfg["longitude"],
                            cfg["utc_offset_hours"], DR.variables_for(cfg["domain"], cfg.get("variables")),
                            fetch=fetch and not cfg.get("offline"), site_name=cfg.get("site_name"))
        _DRIVER_SETS[key] = DR.DriverSet(cfg, store, module, d.period)
    return _DRIVER_SETS[key]


# ── several series in one model: the other jobs this one can train with ─────
_PARTNERS: dict = {}


def _pool_compatible(state: dict, other: dict) -> str | None:
    """None when `other` can lend training rows to `state`'s model; else why not."""
    if not other.get("description_ready") or not other.get("quality_executed"):
        return "its description or quality flags are not confirmed yet"
    a, b = state.get("description") or {}, other.get("description") or {}
    for k, what in (("period_seconds", "period"), ("horizon_steps", "periods per run"),
                    ("delivered_from", "delivered periods"), ("delivered_to", "delivered periods")):
        if a.get(k) != b.get(k):
            return f"a different {what}"
    da, db_ = (state.get("site") or {}).get("domain"), (other.get("site") or {}).get("domain")
    if da != db_:
        return f"a different kind of series ({db_ or 'no plug-in'} against {da or 'no plug-in'})"
    return None


def pool_candidates(job: PipelineJob, state: dict, ids: list[str], db: Session):
    """The named series this one can be trained with: [(job, state)], and the
    reasons for the ones it cannot. Only series the person names are looked at."""
    ok, why = [], {}
    for pid in dict.fromkeys(ids):
        if pid == job.id:
            why[pid] = "it is this series"
            continue
        other = db.get(PipelineJob, pid)
        if other is None:
            why[pid] = "no dataset has this id"
            continue
        st = (other.ts_meta or {}).get("forecast") if isinstance(other.ts_meta, dict) else None
        reason = "it has not been through the forecasting stages" if not st else _pool_compatible(state, st)
        if reason:
            why[pid] = reason
        else:
            ok.append((other, st))
    return ok, why


def _partner_name(job: PipelineJob, st: dict) -> str:
    fn = job.original_filename or job.id[:8]
    return f"{fn} ({(st.get('description') or {}).get('target_column', '?')})"


def _load_partners(fr: BT.Frames, ids: list[str], plan: dict, db: Session, all_rows: bool = False) -> None:
    """Partner Frames with this job's plan: their rows obey the same time cut."""
    for pid in ids:
        if pid in fr.partners:
            continue
        pj = db.get(PipelineJob, pid)
        if pj is None:
            raise ValueError(f"The series '{pid}' to train with no longer exists.")
        pst, pd_, preadings = _ready_readings(pj, db)
        key = (pid, pj.active_version, BT.key(pst.get("description")), BT.key(pst.get("rules")),
               BT.key(_driver_cfg(pst) or {}), BT.key({k: v for k, v in plan.items() if k != "summary"}),
               all_rows)
        if key not in _PARTNERS:
            if len(_PARTNERS) > 8:
                _PARTNERS.clear()
            ds = driver_set(_driver_cfg(pst), pd_)
            X = RT.training_table(preadings, pd_)
            if not all_rows:
                X = FD.before_holdout(X, plan)
            if ds is not None:
                ds.ensure(pd.DatetimeIndex(X["issue"].unique()))
                X = RT.attach_drivers(X, ds, preadings, pd_)
            _PARTNERS[key] = (BT.holdout_frames(X, pd_, plan, ds) if all_rows
                              else BT.Frames(X, pd_, plan, ds))
        fr.partners[pid] = _PARTNERS[key]


def _frames(job: PipelineJob, db: Session):
    """Run table before the hold-out and its model inputs, cached per job state."""
    state, d, readings = _ready_readings(job, db)
    if not state.get("plan"):
        raise ValueError("Review and execute the Split plan stage first.")
    plan = state["plan"]
    key = (job.id, job.active_version, BT.key(state["description"]), BT.key(state["rules"]),
           BT.key({k: v for k, v in plan.items() if k != "summary"}),
           BT.key(_driver_cfg(state) or {}))
    if key not in _FRAMES:
        for k in [k for k in _FRAMES if k[0] == job.id]:
            del _FRAMES[k]
        ds = driver_set(_driver_cfg(state), d)
        # the hold-out is never loaded: the table is cut before weather is attached
        X = FD.before_holdout(RT.training_table(readings, d), plan)
        if ds is not None:
            ds.ensure(pd.DatetimeIndex(X["issue"].unique()))
            X = RT.attach_drivers(X, ds, readings, d)
        _FRAMES[key] = (BT.Frames(X, d, plan, ds), {})
    pool = (state.get("spec") or {}).get("pool") or []
    if pool:
        _load_partners(_FRAMES[key][0], pool, plan, db)
    return state, d, _FRAMES[key]


def _table_rows(t: pd.DataFrame) -> list[dict]:
    return [{"name": n, **{k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in r.items()}} for n, r in t.iterrows()]


def _ensure_baseline(job, state, fr, store, db) -> str:
    if not state.get("baseline"):
        name, table = BT.best_baseline(fr, store)
        state["baseline"] = name
        state["baseline_table"] = _table_rows(table)
        _save_state(job, state, db)
    return state["baseline"]


def _candidates(step: str, spec: dict, fr: BT.Frames, include_tune: bool) -> dict:
    """name -> (spec, label, what it changes)."""
    if step == "target":
        wx = {"drivers": list(fr.models)} if fr.models else {}
        note = (f" It reads the weather models {', '.join(fr.models)}." if fr.models else "")
        out = {
            "direct": ({"target": "direct", "lead": "delivered", **wx},
                       "A model that predicts the value itself",
                       "Gradient-boosted trees, default settings, one model for the delivered "
                       "periods." + note),
            "resid_persist": ({"target": "resid_persist", "lead": "delivered", **wx},
                              "A model that predicts the change from the last reading",
                              "The same model, predicting the correction to persistence." + note),
        }
        if fr.models and getattr(fr.module, "WEATHER_FORECAST", True):
            out["resid_weather"] = (
                {"target": "resid_weather", "lead": "delivered", **wx},
                "A model that predicts the correction to the weather forecast",
                f"The same model, correcting {fr.models[0]}'s forecast turned into the "
                f"target's unit." + note)
        if getattr(fr.module, "SCALE_COLUMN", None):
            what = getattr(fr.module, "SCALE_LABEL", fr.module.SCALE_COLUMN)
            out["share"] = (
                {"target": "share", "lead": "delivered", **wx},
                f"A model that predicts the share of {what}",
                f"The same model, predicting output divided by {what}; the forecast is that "
                f"share times {what}. What physics already knows (the sun's path) is taken out "
                f"of what has to be learned. Rows are weighted so the error is still measured "
                f"in the target's unit." + note)
        return out
    if spec.get("baseline"):
        raise ValueError("Choose what the model predicts first (the Model: target stage): "
                         "the current choice is still a simple forecast.")
    if step == "lead":
        d = fr.d
        if spec.get("lead", "delivered") != "delivered" or len(d.delivered) == int(d.horizon_steps):
            return {}
        return {"lead_all": ({**spec, "lead": "all"},
                             f"Train one model on all {d.horizon_steps} periods of a run",
                             f"More training rows: the periods that are not delivered "
                             f"({d.horizon_steps - len(d.delivered)} per run) are learned from "
                             f"too. Scored on the delivered periods only, like every candidate.")}
    if step == "drivers":
        if not fr.models:
            raise ValueError("No weather model is configured. Review and execute the Weather "
                             "stage first (it is optional: a model can run without weather).")
        used = [m for m in (spec.get("drivers") or []) if m in fr.models]
        if not used:
            return {"with_weather": ({**spec, "drivers": list(fr.models)},
                                     f"Give the model the weather models {', '.join(fr.models)}",
                                     "Adds each model's forecast for the period, from the newest "
                                     "run published by the forecast time.")}
        return {f"without_{m}": ({**spec, "drivers": [x for x in used if x != m]},
                                 f"Stop using the weather model {DR.CATALOG.get(m, {}).get('label', m)}",
                                 f"Removes every input that comes from {m}."
                                 + (" The power curve is then fitted on the next model."
                                    if m == used[0] and len(used) > 1 else ""))
                for m in used}
    if step == "features":
        F, _, _ = fr.frame(("fold", 0, False), fr.split(0, False)[0])
        cols = fr.columns(spec, F)
        g = FT.groups(cols, fr.module)
        labels = FT.group_labels(fr.module, F.columns)
        return {f"without_{name}": ({**spec, "drop": sorted(spec.get("drop", []) + [name])},
                                    f"Remove “{labels.get(name, name)}”",
                                    f"Inputs removed: {', '.join(members)}.")
                for name, members in g.items() if name != "lead"}
    if step == "extra":
        F, _, _ = fr.frame(("fold", 0, False), fr.split(0, False)[0])
        have = spec.get("add", [])
        groups = {g: [c for c in F.columns if t(c)] for g, t in FT.OPT_IN.items()}
        groups = {g: cs for g, cs in groups.items() if cs and g not in have}
        used = [m for m in (spec.get("drivers") or []) if m in fr.models]
        if not groups or set(fr.models) - set(used) or len(used) < 2:
            raise ValueError("Extra inputs across weather models need at least two weather models, all "
                             "of them used by the model (Weather, then “Model: weather models”). "
                             "This step is optional.")
        out = {f"with_{g}": ({**spec, "add": sorted(have + [g])}, f"Add “{FT.OPT_IN_LABELS[g]}”",
                             "Computed from the weather models the model already reads; tested "
                             "against the model as it is.") for g in groups}
        if len(groups) > 1:
            out["with_all"] = ({**spec, "add": sorted(have + list(groups))},
                               "Add all of them", "Every extra input together.")
        return out
    if step == "pool":
        names = getattr(fr, "partner_names", {})
        have = sorted(spec.get("pool") or [])
        out = {}
        if have:
            out["alone"] = ({k: v for k, v in spec.items() if k != "pool"},
                            "Train on this series alone",
                            "Drop the other series' rows: the model learns from this series only.")
        new = [p for p in sorted(fr.partners) if p not in have]
        for p in new:
            out[f"with_{p[:8]}"] = ({**spec, "pool": sorted(have + [p])},
                                    f"Also train on {names.get(p, p[:8])}",
                                    f"Its rows are added as training rows only, each series divided "
                                    f"by its own size and marked by a series flag; only this series "
                                    f"is scored, and the other series' rows obey the same time cut.")
        if len(new) > 1:
            out["with_all"] = ({**spec, "pool": sorted(have + new)},
                               f"Also train on all {len(new)} other series",
                               "Every compatible series together, scaled by size with a series flag.")
        return out
    if step == "loss":
        cur = spec.get("loss", "l2")
        names = {"l2": "squared error", "l1": "absolute error", "huber": "Huber"}
        return {f"loss_{l}": ({**spec, "loss": l}, f"Train with {names[l]} loss",
                              ("Aims at the median, which is the forecast that minimises MAE."
                               if l == "l1" else
                               "Squared error for small misses, absolute error for large ones."
                               if l == "huber" else "Aims at the mean."))
                for l in ("l1", "huber", "l2") if l != cur}
    if step == "settings":
        c = {"bigger": ({**spec, "params": {**spec.get("params", {}), **LN.BIGGER}},
                        "A bigger model (31 leaves, rate 0.03, 600 trees)",
                        "More, smaller steps and larger trees.")}
        # Changes that only pay together: the earlier steps test one change at a
        # time, so a target that needs a robust loss and larger trees to win is
        # never seen. Each combination is one candidate under the same keep rule.
        big = {**spec.get("params", {}), **LN.BIGGER}
        if spec.get("loss", "l2") != "huber":
            c["bigger_huber"] = ({**spec, "params": big, "loss": "huber"},
                                 "Together: a bigger model with Huber loss",
                                 "Larger trees and a loss that large misses cannot dominate.")
        if spec.get("loss", "l2") != "l1":
            c["bigger_l1"] = ({**spec, "params": big, "loss": "l1"},
                              "Together: a bigger model with absolute-error loss",
                              "Larger trees, aiming at the median (the forecast that minimises MAE).")
        keep = {k: v for k, v in spec.items() if k not in ("target", "loss", "params")}
        for name, (tspec, tlabel, _) in _candidates("target", spec, fr, False).items():
            if tspec["target"] == spec.get("target"):
                continue
            c[f"together_{name}"] = ({**keep, "target": tspec["target"], "loss": "huber", "params": big},
                                     f"Together: {tlabel[0].lower() + tlabel[1:]}, with Huber loss and a bigger model",
                                     "Three changes tested as one, because each was tested alone before "
                                     "and they can depend on each other. Inputs and weather models stay "
                                     "as they are now.")
        if include_tune:
            c["tuned"] = ({**{k: v for k, v in spec.items() if k != "params"}, "tune": True},
                          "Settings from a grid search",
                          f"Leaves 7/15/31/63, minimum rows 20/100, L2 0/10, 50–400 trees; chosen "
                          f"on the last {fr.plan.get('inner_days', FD.INNER_DAYS)} days of each "
                          f"training window, never on a test window.")
        return c
    raise ValueError(f"Unknown experiment step '{step}'. Use one of {EXPERIMENT_STEPS}.")


def _without(step: str, spec: dict, item: str) -> dict:
    """The spec with one input group (features) or one weather model (drivers) removed."""
    if step == "features":
        return {**spec, "drop": sorted(set(spec.get("drop", [])) | {item})}
    return {**spec, "drivers": [m for m in spec.get("drivers", []) if m != item]}


def _day_sample(fr: BT.Frames, preds: dict, inc: str, cand: str, rows: np.ndarray) -> pd.DataFrame:
    """Real forecast rows from the day where the two candidates differ most."""
    t = pd.DataFrame({"issue": fr.X["issue"].to_numpy()[rows], "k": fr.k[rows] + 1,
                      "actual": fr.y[rows], "incumbent": preds[inc][rows],
                      "candidate": preds[cand][rows]}, index=fr.X.index[rows])
    t.index.name = "period_start"
    t["incumbent_error"] = t["incumbent"] - t["actual"]
    t["candidate_error"] = t["candidate"] - t["actual"]
    gain = (t["incumbent_error"].abs() - t["candidate_error"].abs()).groupby(t.index.normalize()).sum()
    day = gain.abs().idxmax()
    return t[t.index.normalize() == day].round(3)


def run_experiment_stage(job_id: str, step: str, db: Session,
                         auto_approve_threshold: float = 0.90,
                         include_tune: bool = False,
                         partners: list[str] | None = None) -> list[DecisionCard]:
    if step not in EXPERIMENT_STEPS:
        raise ValueError(f"Unknown experiment step '{step}'. Use one of {EXPERIMENT_STEPS}.")
    job = _job(job_id, db)
    state, d, (fr, store) = _frames(job, db)
    stage = f"fc_exp_{step}"
    _clear_cards(job_id, stage, db)
    baseline = _ensure_baseline(job, state, fr, store, db)
    if step == "pool":
        ids = list(partners or state.get("pool_named") or (state.get("spec") or {}).get("pool") or [])
        if not ids:
            raise ValueError("Name the other series to train with, by their dataset ids. This step "
                             "is optional: a model can be trained on this series alone.")
        found, why = pool_candidates(job, state, ids, db)
        loaded = []
        for j, st in found:
            try:
                _load_partners(fr, [j.id], state["plan"], db)
                loaded.append((j, st))
            except ValueError as e:
                why[j.id] = str(e)
        if not loaded and not (state.get("spec") or {}).get("pool"):
            raise ValueError("None of the named series can be trained with this one: "
                             + "; ".join(f"{k[:8]}: {v}" for k, v in why.items())
                             + ". A series qualifies when its own Describe and Quality flags stages "
                               "are done and it has the same period, periods per run, delivered "
                               "periods and plug-in.")
        state["pool_named"] = ids
        state["pool_refused"] = why
        _save_state(job, state, db)
        fr.partner_names = {j.id: _partner_name(j, st) for j, st in loaded}
    spec = state.get("spec") or {"baseline": baseline}
    cands = {n: c for n, c in _candidates(step, spec, fr, include_tune).items()
             if BT.key(c[0]) != BT.key(spec)}
    # In these steps a candidate REMOVES something: the question is whether the
    # removed inputs earn their place.
    removal = step == "features" or (step == "drivers" and bool(spec.get("drivers")))
    if not cands:
        return []
    pairs, tables, verdicts, against = {}, {}, {}, {}
    if removal:
        # Removals are tested ONE AFTER ANOTHER: each against the model as the
        # earlier recommended removals leave it. Tested one by one against the
        # full model, several groups can each look dispensable because another
        # group carries the same information; removed together they are not.
        # The removals together may cost at most MIN_GAIN of the starting error.
        work = spec
        p_start = BT.predict(spec, fr, store)
        for n in list(cands):
            item = n[len("without_"):]
            cspec = _without(step, work, item)
            cands[n] = (cspec, cands[n][1], cands[n][2])
            against[n] = work
            pairs[n] = {"incumbent": BT.predict(work, fr, store), n: BT.predict(cspec, fr, store)}
            tables[n] = BT.fold_table(pairs[n], fr)
            rows = BT.same_rows(pairs[n], fr)
            seasons = BT.season_scores({"incumbent": work, n: cspec}, fr, store)
            # The question is reversed: do the INPUTS earn their place? The
            # model with them (incumbent) must beat the model without them.
            v = CP.verdict(tables[n], n, "incumbent", fr.y[rows],
                           {n: pairs[n][n][rows], "incumbent": pairs[n]["incumbent"][rows]},
                           fr.X.index[rows], fr.fold_id[rows])
            cost = v["mae_incumbent"] - v["mae_candidate"]          # MAE without - MAE with
            # removing them is the change: it must not lose in the season either
            lost = [x["name"] for x in seasons if x["MAE"][n] is not None
                    and x["MAE"][n] > x["MAE"]["incumbent"] * (1 + CP.MIN_GAIN)]
            v["season"] = {"checked": len(seasons), "accepted": not lost,
                           "seasons": [{"name": x["name"], "n": x["n"],
                                        "mae_incumbent": x["MAE"]["incumbent"],
                                        "mae_candidate": x["MAE"][n],
                                        "ok": x["name"] not in lost} for x in seasons]}
            both = BT.same_rows({"start": p_start, n: pairs[n][n]}, fr)
            total = {"start": float(np.mean(np.abs(p_start[both] - fr.y[both]))),
                     "after": float(np.mean(np.abs(pairs[n][n][both] - fr.y[both])))}
            total["ok"] = bool(total["after"] <= total["start"] * (1 + CP.MIN_GAIN))
            v["total"] = total
            v["remove"] = bool(not v["keep"] and cost <= CP.MIN_GAIN * v["mae_candidate"]
                               and not lost and total["ok"])
            v["rows"] = rows
            verdicts[n] = v
            if v["remove"]:
                work = cspec
        chosen = {n for n, v in verdicts.items() if v["remove"]}
    else:
        specs = {"incumbent": spec, **{n: c[0] for n, c in cands.items()}}
        table, preds = BT.evaluate(specs, fr, store)
        for n in cands:
            pairs[n] = {"incumbent": preds["incumbent"], n: preds[n]}
            tables[n], against[n] = table, spec
            rows = BT.same_rows(pairs[n], fr)
            seasons = BT.season_scores({"incumbent": spec, n: cands[n][0]}, fr, store)
            v = CP.verdict(table, "incumbent", n, fr.y[rows],
                           {"incumbent": preds["incumbent"][rows], n: preds[n][rows]},
                           fr.X.index[rows], fr.fold_id[rows], seasons)
            v["rows"] = rows
            verdicts[n] = v
        passing = [n for n, v in verdicts.items() if v["keep"]]
        chosen = {min(passing, key=lambda n: verdicts[n]["mae_candidate"])} if passing else set()

    unit = d.units if d.units not in ("as given", "") else ""
    adder = _Adder(job, stage, db, auto_approve_threshold)
    entries = []
    for n, (cspec, label, what) in cands.items():
        v = verdicts[n]
        r, b = v["rule"], v["resampling"]
        t = tables[n]
        apply_it = n in chosen
        sn = v["season"]
        season_text = "".join(
            f" Season check {x['name']} ({x['n']:,} periods): {x['mae_candidate']:.3f} against "
            f"{x['mae_incumbent']:.3f}, {'does not lose' if x['ok'] else 'LOSES'}."
            for x in sn["seasons"])
        if removal:
            with_mae, without_mae = v["mae_candidate"], v["mae_incumbent"]
            conf_apply = 1.0 - b["win_share"]        # how often the group did NOT help
            finding = (
                f"MAE with these inputs {with_mae:.3f}, without them {without_mae:.3f} "
                f"(same {int(t.loc['incumbent', 'n']):,} periods). The inputs win "
                f"{r['wins']} of {r['folds']} folds; their gain {r['gain']:.3f} against fold "
                f"noise {r['noise']:.3f} ({r['gain_share']:.1%} of the error, 1 % needed); they "
                f"help in {b['win_share']:.1%} of {b['n_boot']:,} day redraws ({b['days']} days)."
                + season_text
                + (" Tested with the removals recommended above already made."
                   if BT.key(against[n]) != BT.key(spec) else "")
                + (" They do not earn their place: the simpler model is kept."
                   if apply_it else
                   " Removing them loses in the held-out season, so they stay."
                   if not sn["accepted"] and not v["keep"] else
                   f" On their own they could go, but with the earlier removals the error "
                   f"would rise from {v['total']['start']:.3f} to {v['total']['after']:.3f}, "
                   f"more than 1 %: they stay."
                   if not v["total"]["ok"] and not v["keep"] else " They earn their place."))
            fails = ""
        else:
            conf_apply = b["win_share"]
            failed = [k for k, ok in r["checks"].items() if not ok] + \
                     ([] if b["accepted"] else ["day redraws"]) + \
                     ([] if sn["accepted"] else ["season"])
            names = {"wins": f"wins {r['wins']} of {r['folds']} folds (needs {r['wins_needed']})",
                     "above_noise": f"gain {r['gain']:.3f} is not above fold noise {r['noise']:.3f}",
                     "min_gain": f"gain is {r['gain_share']:.1%} of the error (needs 1 %)",
                     "day redraws": f"better in {b['win_share']:.1%} of day redraws (needs 90 %)",
                     "season": "it loses in the held-out season"}
            fails = "; ".join(names[k] for k in failed)
            finding = (
                f"MAE {v['mae_candidate']:.3f} against the current {v['mae_incumbent']:.3f} "
                f"on the same {int(t.loc['incumbent', 'n']):,} periods. Wins {r['wins']} of "
                f"{r['folds']} folds; gain {r['gain']:.3f} against fold noise {r['noise']:.3f} "
                f"({r['gain_share']:.1%} of the error); better in {b['win_share']:.1%} of "
                f"{b['n_boot']:,} day redraws ({b['days']} days)."
                + season_text
                + (" Passes the keep rule." if v["keep"] and apply_it else
                   " Passes the keep rule, but another candidate in this step is better."
                   if v["keep"] else f" Does not pass: {fails}."))
        rec_action = "fc_keep_change" if apply_it else "fc_reject_change"
        conf = _conf(conf_apply if apply_it else 1.0 - conf_apply)
        keep_label = label
        reject_label = ("Keep these inputs" if removal else "Keep the current choice")
        change = {"step": step, "name": n, "spec": cspec,
                  **({"item": n[len("without_"):]} if removal else {})}
        keep_alt = {"action": "fc_keep_change", "label": keep_label,
                    "confidence": _conf(conf_apply), "params": {"change": change},
                    "why": what}
        rej_alt = {"action": "fc_reject_change", "label": reject_label,
                   "confidence": _conf(1.0 - conf_apply), "params": {"change": change},
                   "why": "The simpler, current choice stays."}
        alts = [keep_alt, rej_alt] if apply_it else [rej_alt, keep_alt]
        sample = _day_sample(fr, pairs[n], "incumbent", n, v["rows"])
        fold_rows = _table_rows(t.loc[["incumbent", n]] if n in t.index else t)
        numbers = _jsonable({
            "rule": r, "resampling": b, "season": sn, "passes_rule": v["keep"],
            **({"mae_incumbent": v["mae_candidate"], "mae_candidate": v["mae_incumbent"],
                "note": "incumbent = with these inputs, candidate = without them"}
               if removal else
               {"mae_incumbent": v["mae_incumbent"], "mae_candidate": v["mae_candidate"]})})
        adder.add(
            column=None, confidence=conf, finding=finding, action=rec_action,
            label=keep_label if apply_it else reject_label,
            impact=(what + (f" Scores are in {unit}." if unit else "")
                    + " The hold-out is not read for this decision."),
            alternatives=alts,
            params={"change": change, "issue_count": 1 if apply_it else 0, "numbers": numbers},
            auto_allowed=True,
            evidence=dict(
                frame=sample, positions=list(range(min(len(sample), 16))), kind="context",
                criterion=("Out-of-sample forecasts for the delivered periods of the day on "
                           "which the two candidates differ most. The decision uses the fold "
                           "table and the day redraws, not this one day."),
                statistics={"fold_table": fold_rows, "keep_rule": r, "day_resampling": b,
                            **({"season_check": sn["seasons"]} if sn["seasons"] else {})},
                focus_columns=["actual", "incumbent", "candidate"],
                tables={"fold_table": fold_rows,
                        **({"season_check": sn["seasons"]} if sn["seasons"] else {})},
                row_number_note="Rows are delivered periods of one day, in time order.",
                sample_note="Real out-of-sample forecasts from the backtest; every forecast "
                            "was made by a model trained before its test window."))
        entries.append({"at": _now().isoformat(), "step": step, "name": n, "spec": cspec,
                        "incumbent": against[n], "table": fold_rows, "numbers": numbers,
                        "recommended": rec_action, "decision": None})
    cards = adder.finish()
    state = get_state(job)
    state.setdefault("log", []).extend(entries)
    _save_state(job, state, db)
    log.info(f"Experiment '{step}' for {job_id[:8]}: {len(cards)} candidate(s), "
             f"{len(chosen)} recommended.")
    return cards


def _execute_experiment(job, stage, decisions, skipped_pending, df, db) -> dict:
    state, d, (fr, store) = _frames(job, db)
    step = stage.replace("fc_exp_", "")
    spec = state.get("spec") or {"baseline": state["baseline"]}
    kept, out, recommended = [], [], set()
    for card, action, params, decided_by in decisions:
        if action not in ("fc_keep_change", "fc_reject_change"):
            raise ValueError(f"'{action}' is not an experiment action.")
        change = params.get("change") or (card.params or {}).get("change")
        numbers = (card.params or {}).get("numbers") or {}
        recommended_action = card.recommendation
        against = action == "fc_keep_change" and recommended_action != "fc_keep_change"
        if recommended_action == "fc_keep_change" and change.get("item"):
            recommended.add(change["item"])
        if action == "fc_keep_change":
            kept.append(change)
        for e in reversed(state.get("log", [])):
            if e.get("step") == step and e.get("name") == change["name"] and e.get("decision") is None:
                e["decision"] = {"action": action, "by": decided_by, "at": _now().isoformat(),
                                 "against_the_rule": against}
                break
        out.append(_log(job, stage, None, action, {"change": change},
                        {"mae_incumbent": numbers.get("mae_incumbent")},
                        {"mae_candidate": numbers.get("mae_candidate"),
                         "kept_against_the_rule": against}, decided_by, db))
    removal = step == "features" or (step == "drivers" and bool(spec.get("drivers")))
    if kept:
        if removal:
            new = spec
            for c in kept:
                new = _without(step, new, c["item"])
            if new.get("target") == "resid_weather" and not new.get("drivers"):
                raise ValueError("The model predicts the correction to the weather forecast, so "
                                 "it needs at least one weather model. Keep one, or change the "
                                 "target first.")
        else:
            if len(kept) > 1:
                raise ValueError(
                    f"{len(kept)} changes were kept in the '{step}' step, but they exclude "
                    f"each other. Keep one and reject the others.")
            new = kept[0]["spec"]
        table, preds = BT.evaluate({"baseline": {"baseline": state["baseline"]},
                                    "previous": spec, "model": new}, fr, store)
        if removal and set(c["item"] for c in kept) != recommended:
            # A combination the cards did not test: removals interact, so the
            # set is checked as a whole before it is accepted.
            before, after = float(table.loc["previous", "MAE"]), float(table.loc["model", "MAE"])
            if after > before * (1 + CP.MIN_GAIN):
                raise ValueError(
                    f"Removed together, these would raise the error from {before:.3f} to "
                    f"{after:.3f} (more than 1 %). Each card was tested with the removals "
                    f"recommended before it; this combination is a different one. Remove fewer, "
                    f"or approve the cards as recommended.")
        state["spec"] = new
        state["model_table"] = _table_rows(table)
        buf = io.BytesIO()
        BT.forecast_table({"baseline": preds["baseline"], "model": preds["model"]}, fr
                          ).reset_index().to_parquet(buf, index=False)
        storage.save_bytes(f"forecast/{job.id}/backtest.parquet", buf.getvalue())
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending,
                   extra={"spec": state.get("spec"), "model_table": state.get("model_table")})


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3c: After the model - corrections from its own recent verified errors
# ═════════════════════════════════════════════════════════════════════════════
BIAS_DAYS = 14
BIAS_LABELS = {"ratio": "Scale by the recent ratio of actual to forecast (outage days left out)",
               "offset": "Add the recent mean error",
               "slot_offset": "Add the recent mean error, with a damped time-of-day pattern"}


def _finish(p: np.ndarray, fr: BT.Frames) -> np.ndarray:
    p = BT.clip(p, fr.d)
    if fr.active is not None:
        p = np.where(fr.active | ~np.isfinite(p), p, 0.0)
    return p


def _corrected(fr: BT.Frames, p: np.ndarray, method: str, days: int, hist=None) -> np.ndarray:
    hist = hist or AF.History(fr.X.index, fr.y, {"p": p}, fr.d, keep=(fr.fold_id >= 0))
    out, _ = AF.bias_corrected(fr.X["issue"], fr.X.index, p, hist, fr.d, method, days)
    return _finish(out, fr)


def _ranges(fr: BT.Frames, spec: dict, point: np.ndarray, store: dict, days: int = AF.RANGE_DAYS):
    q10 = _finish(BT.predict({**spec, "loss": "q10"}, fr, store), fr)
    q90 = _finish(BT.predict({**spec, "loss": "q90"}, fr, store), fr)
    hist = AF.History(fr.X.index, fr.y, {"lo": q10, "hi": q90}, fr.d, keep=(fr.fold_id >= 0))
    lo, hi = AF.calibrated_ranges(fr.X["issue"], q10, q90, point, hist, days)
    return _finish(lo, fr), _finish(hi, fr), q10, q90


def run_after_stage(job_id: str, db: Session, auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """Bias corrections (each against the model as it is, under the keep rule)
    and P10/P90 ranges, all from errors verified before each forecast."""
    job = _job(job_id, db)
    state, d, (fr, store) = _frames(job, db)
    spec = state.get("spec")
    if not spec or spec.get("baseline"):
        raise ValueError("Choose a model first (the Model steps): corrections are learned from the "
                         "model's own errors.")
    _clear_cards(job_id, "fc_after", db)
    p = BT.predict(spec, fr, store)
    scored = fr.fold_id >= 0
    adder = _Adder(job, "fc_after", db, auto_approve_threshold)
    methods = [m for m in AF.METHODS if not (m == "ratio" and (d.bound_min is None or d.bound_min < 0))]
    for m in methods:
        pc = _corrected(fr, p, m, BIAS_DAYS)
        preds = {"incumbent": p, m: pc}
        table = BT.fold_table(preds, fr)
        rows = BT.same_rows(preds, fr)
        v = CP.verdict(table, "incumbent", m, fr.y[rows], {k: x[rows] for k, x in preds.items()},
                       fr.X.index[rows], fr.fold_id[rows])
        r, b = v["rule"], v["resampling"]
        mi, mc = float(table.loc["incumbent", "MAE"]), float(table.loc[m, "MAE"])
        ei = float(table.loc["incumbent", "bias"]) if "bias" in table.columns else float("nan")
        ec = float(table.loc[m, "bias"]) if "bias" in table.columns else float("nan")
        keep = v["keep"]
        conf = _conf(0.5 + 0.45 * (min(b["win_share"], 1.0) if keep else 1 - min(b["win_share"], 1.0)))
        label = f"{BIAS_LABELS[m]}, over {BIAS_DAYS} days"
        keep_alt = {"action": "fc_set_bias", "label": label, "confidence": conf if keep else _conf(1 - conf),
                    "params": {"bias": {"method": m, "days": BIAS_DAYS}},
                    "why": "Computed for every forecast from errors verified before it was made."}
        skip_alt = {"action": "fc_skip_bias", "label": "No correction of this kind",
                    "confidence": _conf(1 - conf) if keep else conf, "params": {"bias": None, "method": m},
                    "why": "The model's forecast is used as it comes."}
        frame = table[[c for c in table.columns if c.startswith("F")] + ["n", "MAE"]
                      + (["bias"] if "bias" in table.columns else [])].rename(index={"incumbent": "model"})
        adder.add(
            column=None, confidence=conf,
            finding=(f"{label}: MAE {mc:.3f} against {mi:.3f} without it, on the same "
                     f"{int(table.loc[m, 'n']):,} periods; mean error {ec:+.3f} against {ei:+.3f}. "
                     f"Wins {r['wins']} of {r['folds']} test windows; gain {r['gain']:.3f} against "
                     f"window noise {r['noise']:.3f} ({r['gain_share']:.1%} of the error); better in "
                     f"{b['win_share']:.1%} of {b['n_boot']:,} day redraws ({b['days']} days). "
                     + ("Passes the keep rule." if keep else "Does not pass the keep rule.")),
            action=(keep_alt if keep else skip_alt)["action"], label=(keep_alt if keep else skip_alt)["label"],
            impact="A correction learns from the model's recent misses: whether it helps is measured "
                   "on the test windows like any other change. Only one bias correction is used; "
                   "if several are kept, the one with the lowest error wins.",
            alternatives=[keep_alt, skip_alt] if keep else [skip_alt, keep_alt],
            params={**(keep_alt if keep else skip_alt)["params"], "issue_count": 0,
                    "numbers": {"mae": mc, "mae_without": mi, "keep": keep}},
            auto_allowed=False,
            evidence=dict(frame=frame.round(4), positions=list(range(len(frame))), kind="context",
                          criterion="Error per test window with and without the correction.",
                          statistics={"rule": r, "resampling": {k: b[k] for k in ("win_share", "n_boot", "days")}},
                          focus_columns=["MAE"], row_number_note="One row per forecast.",
                          sample_note="Out-of-sample forecasts of the test windows."))
    # ranges
    lo, hi, q10, q90 = _ranges(fr, spec, p, store)
    sc = scored & np.isfinite(lo) & np.isfinite(hi)
    cal, raw = AF.range_scores(fr.y[sc], lo[sc], hi[sc]), AF.range_scores(fr.y[sc], q10[sc], q90[sc])
    off = max(abs(cal["below_p10"] - AF.RANGE_Q), abs(cal["above_p90"] - AF.RANGE_Q)) if cal["n"] else 1.0
    good = off <= 0.05
    conf = _conf(0.55 + 0.4 * max(0.0, 1 - off / 0.05)) if good else _conf(0.6)
    on = {"action": "fc_set_ranges", "label": "Add P10 and P90 ranges to every forecast",
          "confidence": conf if good else _conf(1 - conf), "params": {"ranges": {"days": AF.RANGE_DAYS}},
          "why": "Quantile models of the same kind, shifted by their own misses over the last 30 days."}
    off_alt = {"action": "fc_set_ranges", "label": "No ranges", "confidence": _conf(1 - conf) if good else conf,
               "params": {"ranges": None}, "why": "Point forecasts only."}
    frame = pd.DataFrame([{"ranges": "calibrated", **cal}, {"ranges": "raw quantile models", **raw}]).set_index("ranges")
    adder.add(
        column=None, confidence=conf,
        finding=(f"On the test windows ({cal.get('n', 0):,} periods), calibrated ranges leave "
                 f"{cal.get('below_p10', 0):.1%} of the actuals below P10 and {cal.get('above_p90', 0):.1%} "
                 f"above P90 (target {AF.RANGE_Q:.0%} each), mean width {cal.get('mean_width', 0):.3f}. "
                 f"The quantile models alone: {raw.get('below_p10', 0):.1%} and {raw.get('above_p90', 0):.1%}."),
        action="fc_set_ranges", label=(on if good else off_alt)["label"],
        impact="A range says how sure a forecast is. It is honest when about one actual in ten falls "
               "below P10 and one in ten above P90.",
        alternatives=[on, off_alt] if good else [off_alt, on],
        params={**(on if good else off_alt)["params"], "issue_count": 0, "numbers": {"calibrated": cal, "raw": raw}},
        auto_allowed=False,
        evidence=dict(frame=frame.round(4), positions=[0, 1], kind="context",
                      criterion="Share of actuals outside the ranges on the test windows.",
                      statistics={"calibrated": cal, "raw": raw}, focus_columns=["below_p10", "above_p90"],
                      row_number_note="One row per kind of range.",
                      sample_note="Out-of-sample forecasts of the test windows."))
    cards = adder.finish()
    log.info(f"After the model for {job_id[:8]}: {len(cards)} card(s).")
    return cards


def _execute_after(job, decisions, skipped_pending, df, db) -> dict:
    state, d, (fr, store) = _frames(job, db)
    spec = state.get("spec")
    bias, ranges, out, kept = None, (state.get("after") or {}).get("ranges"), [], []
    for card, action, params, decided_by in decisions:
        p = {**(card.params or {}), **(params or {})}
        if action == "fc_set_bias":
            kept.append(p["bias"])
        elif action == "fc_set_ranges":
            ranges = p.get("ranges")
        elif action != "fc_skip_bias":
            raise ValueError(f"'{action}' is not an After-the-model action.")
        out.append(_log(job, "fc_after", None, action, {k: v for k, v in p.items() if k != "numbers"},
                        {}, {}, decided_by, db))
    p = BT.predict(spec, fr, store)
    if kept:
        best = min(kept, key=lambda b: float(np.nanmean(np.abs(
            _corrected(fr, p, b["method"], b["days"]) - fr.y)[fr.fold_id >= 0])))
        bias = best
    preds = {"baseline": BT.predict({"baseline": state["baseline"]}, fr, store), "model": p}
    if bias:
        preds["model, corrected"] = _corrected(fr, p, bias["method"], bias["days"])
    table = BT.fold_table(preds, fr)
    state["after"] = {"bias": bias, "ranges": ranges, "table": _table_rows(table)}
    point = preds.get("model, corrected", p)
    ft = BT.forecast_table(preds, fr)
    if ranges:
        lo, hi, q10, q90 = _ranges(fr, spec, point, store, ranges.get("days", AF.RANGE_DAYS))
        ft["p10"], ft["p90"] = lo[fr.fold_id >= 0], hi[fr.fold_id >= 0]
        ft["q10_raw"], ft["q90_raw"] = q10[fr.fold_id >= 0], q90[fr.fold_id >= 0]   # live calibration history
        sc = (fr.fold_id >= 0) & np.isfinite(lo)
        state["after"]["coverage"] = AF.range_scores(fr.y[sc], lo[sc], hi[sc])
    buf = io.BytesIO()
    ft.reset_index().to_parquet(buf, index=False)
    storage.save_bytes(f"forecast/{job.id}/backtest.parquet", buf.getvalue())
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending, extra={"after": state["after"]})


def _after_on_holdout(state, d, fr, store, hf, preds_h, spec):
    """The approved corrections on the hold-out: the history is every verified
    out-of-sample forecast before each hold-out run (test windows, then the
    hold-out's own earlier periods)."""
    after = state.get("after") or {}
    out = {}
    if not after.get("bias") and not after.get("ranges"):
        return out
    p_f = BT.predict(spec, fr, store)
    sel = fr.fold_id >= 0
    blocks = np.concatenate([fr.X.index[sel].as_unit("ns").asi8, hf.X.index.as_unit("ns").asi8])
    ys = np.concatenate([fr.y[sel], hf.y])
    keep = np.concatenate([np.ones(int(sel.sum()), bool), hf.fold_id >= 0])
    point = preds_h["model"]
    if after.get("bias"):
        b = after["bias"]
        hist = AF.History(pd.DatetimeIndex(blocks), ys, {"p": np.concatenate([p_f[sel], point])}, d, keep=keep)
        pc, _ = AF.bias_corrected(hf.X["issue"], hf.X.index, point, hist, d, b["method"], b["days"])
        point = _finish(pc, hf)
        out["model, corrected"] = point
    if after.get("ranges"):
        days = after["ranges"].get("days", AF.RANGE_DAYS)
        q10f = _finish(BT.predict({**spec, "loss": "q10"}, fr, store), fr)
        q90f = _finish(BT.predict({**spec, "loss": "q90"}, fr, store), fr)
        q10h = _finish(BT.predict({**spec, "loss": "q10"}, hf, {}), hf)
        q90h = _finish(BT.predict({**spec, "loss": "q90"}, hf, {}), hf)
        hist = AF.History(pd.DatetimeIndex(blocks), ys, {"lo": np.concatenate([q10f[sel], q10h]),
                                                          "hi": np.concatenate([q90f[sel], q90h])}, d, keep=keep)
        lo, hi = AF.calibrated_ranges(hf.X["issue"], q10h, q90h, point, hist, days)
        out["p10"], out["p90"] = _finish(lo, hf), _finish(hi, hf)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3d: the hold-out read
# ═════════════════════════════════════════════════════════════════════════════
def run_holdout_stage(job_id: str, db: Session,
                      auto_approve_threshold: float = 0.90) -> list[DecisionCard]:
    """One card: read the hold-out now, or not yet. Never auto-approved."""
    job = _job(job_id, db)
    state, d, (fr, store) = _frames(job, db)
    plan = state["plan"]
    if not plan.get("holdout_start"):
        raise ValueError("This plan has no hold-out. Choose a plan with a hold-out in the "
                         "Split plan stage to have a final check.")
    baseline = _ensure_baseline(job, state, fr, store, db)
    spec = state.get("spec") or {"baseline": baseline}
    _clear_cards(job_id, "fc_holdout", db)
    prior = state.get("holdout") or {}
    n_reads = int(prior.get("reads", 0))
    hold = next(r for r in plan["summary"] if r["window"] == "hold-out")
    table, _ = BT.evaluate({"baseline": {"baseline": baseline}, "model": spec}, fr, store)
    frame = pd.DataFrame(_table_rows(table)).set_index("name")
    is_model = not spec.get("baseline")
    rec = {"action": "fc_read_holdout",
           "label": "Read the hold-out now" + ("" if not n_reads else " (information only)"),
           "confidence": 0.50, "params": {},
           "why": "The model choices are finished; this is the check on data none of them saw."}
    wait = {"action": "fc_wait", "label": "Not yet: keep the hold-out sealed",
            "confidence": 0.49, "params": {},
            "why": "More changes are planned. Reading it now would make it part of those decisions."}
    adder = _Adder(job, "fc_holdout", db, auto_approve_threshold)
    adder.add(
        column=None, confidence=0.50,
        finding=(f"The hold-out runs from {hold['start'][:10]} to {hold['end'][:10]} "
                 f"({hold['usable']:,} usable periods). No experiment has loaded it. "
                 + (f"The current choice is a model ({BT.key(spec)}); on the test windows it "
                    f"scores {table.loc['model', 'MAE']:.3f} against {table.loc['baseline', 'MAE']:.3f} "
                    f"for the best simple forecast ({BT.BASELINE_LABELS[baseline]}). "
                    if is_model else
                    f"The current choice is still the simple forecast "
                    f"({BT.BASELINE_LABELS[baseline]}): no model passed the keep rule. ")
                 + (f"It has been read {n_reads} time(s) already (first on "
                    f"{prior['first_read_at'][:10]}): a further read is information only, "
                    f"because decisions may have been made since with that result in mind."
                    if n_reads else
                    "This would be its first read: the one result no decision was made on.")),
        action="fc_read_holdout", label=rec["label"],
        impact="The first read is the honest final score. Whether this is the moment is a "
               "decision, not a measurement, so the confidence shown is neutral (50 %). After "
               "the first read, any later change to the model is judged on the test windows "
               "only, and later hold-out reads are marked as information only.",
        alternatives=[rec, wait],
        params={"issue_count": 0, "reads_so_far": n_reads}, auto_allowed=False,
        evidence=dict(frame=frame, positions=list(range(len(frame))), kind="context",
                      criterion="Scores on the test windows (not the hold-out) for the best "
                                "simple forecast and the current choice.",
                      statistics={"holdout_start": plan["holdout_start"],
                                  "holdout_end": plan["holdout_end"], "reads_so_far": n_reads},
                      focus_columns=["MAE"], row_number_note="One row per forecast.",
                      sample_note="Computed on the walk-forward test windows; the hold-out "
                                  "has not been loaded to build this card."))
    return adder.finish()


def _execute_holdout(job, decisions, skipped_pending, df, db) -> dict:
    state, d, readings = _ready_readings(job, db)
    plan = state.get("plan") or {}
    out, result = [], state.get("holdout")
    for card, action, params, decided_by in decisions:
        if action == "fc_wait":
            out.append(_log(job, "fc_holdout", None, action, {}, {},
                            {"note": "hold-out left sealed"}, decided_by, db))
            continue
        if action != "fc_read_holdout":
            raise ValueError(f"'{action}' is not a Hold-out action.")
        baseline = state.get("baseline")
        if not baseline:
            raise ValueError("Run the Model: target stage first: the simple forecast the "
                             "hold-out is compared with has not been determined.")
        spec = state.get("spec") or {"baseline": baseline}
        ds = driver_set(_driver_cfg(state), d)
        X_all = RT.training_table(readings, d)                 # the only place it is loaded
        if ds is not None:
            ds.ensure(pd.DatetimeIndex(X_all["issue"].unique()))
            X_all = RT.attach_drivers(X_all, ds, readings, d)
        hf = BT.holdout_frames(X_all, d, plan, ds)
        if spec.get("pool"):
            _load_partners(hf, spec["pool"], plan, db, all_rows=True)
        table, preds = BT.evaluate({"baseline": {"baseline": baseline}, "model": spec}, hf)
        extra, ranges_h = {}, None
        if spec.get("target") is not None and state.get("after"):
            _, _, (fr_b, store_b) = _frames(job, db)
            extra = _after_on_holdout(state, d, fr_b, store_b, hf, preds, spec)
            if "model, corrected" in extra:
                preds["model, corrected"] = extra["model, corrected"]
                table = BT.fold_table(preds, hf)
            if "p10" in extra:
                sc = (hf.fold_id >= 0) & np.isfinite(extra["p10"])
                ranges_h = AF.range_scores(hf.y[sc], extra["p10"][sc], extra["p90"][sc])
        prior = state.get("holdout") or {}
        reads = int(prior.get("reads", 0)) + 1
        now = _now().isoformat()
        entry = {"at": now, "spec": spec, "baseline": baseline, "table": _table_rows(table),
                 "information_only": reads > 1, "after": (state.get("after") or {}).get("bias"),
                 "ranges": ranges_h}
        result = {"first_read_at": prior.get("first_read_at", now), "reads": reads,
                  "first": prior.get("first", entry), "latest": entry,
                  "information_only": reads > 1}
        state["holdout"] = result
        state.setdefault("log", []).append({"at": now, "event": "hold-out read", "read": reads,
                                            "information_only": reads > 1, "spec": spec,
                                            "table": entry["table"]})
        buf = io.BytesIO()
        fth = BT.forecast_table(preds, hf)
        if "p10" in extra:
            fth["p10"], fth["p90"] = extra["p10"][hf.fold_id >= 0], extra["p90"][hf.fold_id >= 0]
        fth.reset_index().to_parquet(buf, index=False)
        storage.save_bytes(f"forecast/{job.id}/holdout.parquet", buf.getvalue())
        rows = {r["name"]: r for r in entry["table"]}
        out.append(_log(job, "fc_holdout", None, action, {"spec": spec, "read": reads},
                        {"baseline_mae": rows["baseline"]["MAE"]},
                        {"model_mae": rows["model"]["MAE"], "periods": rows["model"]["n"],
                         "information_only": reads > 1}, decided_by, db))
    _save_state(job, state, db)
    return _result(job, df, out, skipped_pending, extra={"holdout": result})


# ═════════════════════════════════════════════════════════════════════════════
# execution entry point and shared helpers
# ═════════════════════════════════════════════════════════════════════════════
def _log(job, stage, column, action, params, before, after, decided_by, db,
         new_version: bool = False) -> dict:
    """One audit row. A decision that creates no new dataset version is stamped
    with the version it was made on. With new_version=True the row is left
    unstamped: the commit that follows stamps it with the version it creates."""
    db.add(TransformationLog(job_id=job.id, stage_name=stage, column_name=column,
                             action=action, params=params, before_stats=before,
                             after_stats=after, decided_by=decided_by,
                             snapshot_version=None if new_version else (job.active_version or 0)))
    return {"column": column, "action": action, "decided_by": decided_by,
            "before": before, "after": after}


def _result(job, df, transformations, skipped_pending, snapshot=None, extra=None) -> dict:
    out = {"applied": len(transformations), "skipped_pending": skipped_pending,
           "snapshot_version": snapshot.version if snapshot else (job.active_version or 0),
           "row_count": int(df.shape[0]), "column_count": int(df.shape[1]),
           "transformations": transformations}
    if extra:
        out["forecast"] = extra
    return out


def execute_forecast_stage(job: PipelineJob, stage: str, cards: list[DecisionCard],
                           df: pd.DataFrame, db: Session) -> dict:
    """Apply the resolved cards of a forecasting stage. Pending cards are left
    alone and counted; skipped cards change nothing."""
    if stage not in STAGES:
        raise ValueError(f"Unknown forecasting stage '{stage}'.")
    decisions, pending = [], 0
    for card in cards:
        if card.status == DecisionStatus.PENDING:
            pending += 1
            continue
        if card.status == DecisionStatus.SKIPPED:
            continue
        hd = card.human_decision or {}
        if card.status == DecisionStatus.OVERRIDDEN and hd:
            action, params, by = hd.get("action", card.recommendation), hd.get("params") or {}, "overridden"
            if not params:                       # same action as an alternative with no payload
                params = card.params or {}
        elif card.status == DecisionStatus.APPROVED and hd:
            action, params, by = hd.get("action", card.recommendation), hd.get("params") or card.params or {}, "approved"
        else:
            action, params, by = card.recommendation, card.params or {}, "auto_approved"
        decisions.append((card, action, params, by))
    if stage == "fc_describe":
        res = _execute_describe(job, decisions, pending, df, db)
    elif stage == "fc_quality":
        if pending:
            raise ValueError(f"{pending} quality card(s) are still pending. Every rule needs a "
                             f"decision before the cleaned copies are built.")
        res = _execute_quality(job, decisions, pending, df, db)
    elif stage == "fc_split":
        res = _execute_split(job, decisions, pending, df, db)
    elif stage == "fc_drivers":
        res = _execute_drivers(job, decisions, pending, df, db)
    elif stage == "fc_site":
        res = _execute_site(job, decisions, pending, df, db)
    elif stage == "fc_known":
        res = _execute_known(job, decisions, pending, df, db)
    elif stage == "fc_holdout":
        res = _execute_holdout(job, decisions, pending, df, db)
    elif stage == "fc_after":
        res = _execute_after(job, decisions, pending, df, db)
    else:
        res = _execute_experiment(job, stage, decisions, pending, df, db)
    db.commit()
    log.info(f"Executed {stage} for {job.id[:8]}: {res['applied']} applied, {pending} pending.")
    return res


# ═════════════════════════════════════════════════════════════════════════════
# The forecast report: what the chart and metrics pages show
# ═════════════════════════════════════════════════════════════════════════════
REPORT_MAX_ROWS = 20000


def _series_block(key: str) -> dict | None:
    """One stored forecast table (test windows or hold-out) as chart series,
    a metrics table and the breakdowns."""
    if not storage.exists(key):
        return None
    t = pd.read_parquet(io.BytesIO(storage.load_bytes(key)))
    t = t.rename(columns={t.columns[0]: "period_start"}).set_index("period_start")
    t = t[t["scored"] == 1] if "scored" in t.columns else t
    t = t[~t.index.duplicated(keep="last")].sort_index()
    names = [c for c in t.columns if c not in ("issue", "k", "fold", "target", "scored", "p10", "p90")]
    rows = []
    for n in names:
        e = t[n] - t["target"]
        rows.append({"name": n, "n": int(e.notna().sum()), "MAE": round(float(e.abs().mean()), 4),
                     "RMSE": round(float(np.sqrt((e ** 2).mean())), 4), "bias": round(float(e.mean()), 4)})
    out = {"metrics": rows, "breakdown": AF.breakdown(t.dropna(subset=names), names), "forecasts": names}
    if {"p10", "p90"} <= set(t.columns):
        out["ranges"] = AF.range_scores(t["target"], t["p10"], t["p90"])
    s = t.tail(REPORT_MAX_ROWS)
    out["series"] = {"time": [x.isoformat() for x in s.index],
                     **{c: [None if not np.isfinite(v) else round(float(v), 4) for v in s[c].to_numpy(dtype=float)]
                        for c in ["target"] + names + [c for c in ("p10", "p90") if c in s.columns]}}
    out["truncated"] = len(t) > REPORT_MAX_ROWS
    return out


def report(job_id: str, db: Session) -> dict:
    """Everything the forecast report page draws: the model as kept, its
    test-window forecasts against the actuals (and the simple forecast), the
    error broken down, the ranges, and the hold-out read."""
    job = _job(job_id, db)
    s = get_state(job)
    if not s.get("spec"):
        raise ValueError("No model has been kept yet: run the Model steps first.")
    d = Description.from_dict(s.get("description") or {})
    return {"job_id": job_id, "file": job.original_filename, "target": d.target_column,
            "unit": d.units, "period_seconds": d.period_seconds, "spec": s.get("spec"),
            "baseline": s.get("baseline"), "plan": s.get("plan"), "after": s.get("after"),
            "model_table": s.get("model_table"), "drivers": list(((s.get("drivers") or {}).get("models") or {})),
            "known_ahead": d.known_ahead, "pool": (s.get("spec") or {}).get("pool") or [],
            "backtest": _series_block(f"forecast/{job.id}/backtest.parquet"),
            "live": live_status(job_id, db) if storage.exists(_live_key(job.id, "log.parquet")) else None,
            "holdout": {**(s.get("holdout") or {}),
                        "series": _series_block(f"forecast/{job.id}/holdout.parquet")} if s.get("holdout") else None}


# ═════════════════════════════════════════════════════════════════════════════
# Live forecasts, shadow mode: forecast files and a log, never written elsewhere
# ═════════════════════════════════════════════════════════════════════════════
def _live_key(job_id: str, name: str) -> str:
    return f"forecast/{job_id}/live/{name}"


def _load_parquet(key: str) -> pd.DataFrame | None:
    return pd.read_parquet(io.BytesIO(storage.load_bytes(key))) if storage.exists(key) else None


def _save_parquet(key: str, df: pd.DataFrame) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    storage.save_bytes(key, buf.getvalue())


def add_live_readings(job_id: str, db: Session, rows: list[dict]) -> dict:
    """New readings for a live job: [{"time": ..., "value": ...}, ...] on the
    dataset's own clock and in its own unit, as the uploaded file had them. They
    are kept next to the dataset (newest value wins for a repeated time) and are
    flagged with the approved rules when a forecast is made."""
    job = _job(job_id, db)
    state = get_state(job)
    if not state.get("description_ready"):
        raise ValueError("Describe the series first.")
    new = pd.DataFrame(rows)
    if new.empty or not {"time", "value"} <= set(new.columns):
        raise ValueError("Send rows with a 'time' and a 'value'.")
    new = pd.DataFrame({"time": pd.to_datetime(new["time"]).dt.tz_localize(None)
                        if getattr(pd.to_datetime(new["time"]).dt, "tz", None) is not None
                        else pd.to_datetime(new["time"]),
                        "value": pd.to_numeric(new["value"], errors="coerce")})
    old = _load_parquet(_live_key(job_id, "readings.parquet"))
    allr = pd.concat([old, new]) if old is not None else new
    allr = allr.drop_duplicates("time", keep="last").sort_values("time")
    _save_parquet(_live_key(job_id, "readings.parquet"), allr)
    return {"received": int(len(new)), "held": int(len(allr)), "last": str(allr["time"].max())}


def _live_readings(job: PipelineJob, db: Session, state: dict, d: Description) -> pd.DataFrame:
    df = load_active_dataframe(job, db)
    _assert_target_unedited(df, d.target_column, job)      # the dataset itself, before live rows
    live = _load_parquet(_live_key(job.id, "readings.parquet"))
    if live is not None and len(live):
        extra = pd.DataFrame({d.time_column: live["time"], d.target_column: live["value"]})
        df = pd.concat([df, extra], ignore_index=True)
    grid = QL.to_grid(df[d.time_column], df[d.target_column], d)
    q = _flag(state, d, grid, state["rules"])
    known = [c for c in (d.known_ahead or {}) if c in df.columns]
    if known:
        q = pd.concat([q, _known_grid(df, d, known).reindex(q.index)], axis=1)
    return q


def _now_on_dataset_clock(state: dict) -> pd.Timestamp:
    off = (state.get("site") or {}).get("utc_offset_hours")
    now = pd.Timestamp.now("UTC").tz_localize(None)
    return now + pd.Timedelta(hours=float(off)) if off is not None else pd.Timestamp.now().floor("s")


def _schedule_floor(t: pd.Timestamp, d: Description) -> pd.Timestamp:
    first = t.floor("D") + pd.Timedelta(seconds=d.schedule_offset_seconds)
    every = pd.Timedelta(seconds=d.schedule_every_seconds)
    if t < first:
        first -= pd.Timedelta(days=1)
    return first + every * int((t - first) // every)


def run_live(job_id: str, db: Session, issue=None) -> dict:
    """One shadow forecast at run time `issue` (default: the newest schedule
    time). Same code as the backtest: inputs known at that time, the kept model
    trained on everything verified by then, the approved corrections and
    ranges from errors verified by then. Written to the job's own storage."""
    job = _job(job_id, db)
    state = get_state(job)
    d = _description(state)
    if not state.get("quality_executed"):
        raise ValueError("Review and execute the Quality flags stage first.")
    spec = state.get("spec") or ({"baseline": state["baseline"]} if state.get("baseline") else None)
    if spec is None:
        raise ValueError("No model has been kept yet: run the Model steps first.")
    T = pd.Timestamp(issue) if issue is not None else _schedule_floor(_now_on_dataset_clock(state), d)
    if T != _schedule_floor(T, d):
        raise ValueError(f"{T} is not a run time of the delivery schedule.")
    readings = _live_readings(job, db, state, d)
    readings = readings[readings.index < T]                 # nothing after the run time exists live
    hist = RT.training_table(readings, d)
    live = RT.build_run_table(readings, d, [T])
    X = pd.concat([hist, live]).sort_index(kind="stable")
    ds = driver_set(_driver_cfg(state), d)
    if ds is not None:
        ds.ensure(pd.DatetimeIndex(X["issue"].unique()))
        X = RT.attach_drivers(X, ds, readings, d)
    H = d.horizon
    plan = {"edges": [T.isoformat(), (T + H + d.period).isoformat()], "holdout_start": None,
            "holdout_end": None, "embargo_seconds": (H + d.arrival_delay).total_seconds(),
            "inner_days": FD.INNER_DAYS}
    fr = BT.Frames(X, d, plan, ds)
    if spec.get("pool"):
        _load_partners(fr, spec["pool"], plan, db)
    rows = (fr.X["issue"] == T).to_numpy()
    p_raw = BT.predict_fold(spec, fr, 0)
    base = BT.predict_fold({"baseline": state.get("baseline") or "persistence"}, fr, 0)
    out = pd.DataFrame({"issue": T, "k": fr.k[rows], "delivered": np.isin(fr.k[rows], d.delivered),
                        "raw": p_raw[rows], "baseline": base[rows],
                        "degraded": fr.X["degraded"].to_numpy()[rows]}, index=fr.X.index[rows])
    if fr.active is not None:
        out["fc_active"] = fr.active[rows]              # night is 0 by physics and never scored
    out.index.name = "period_start"
    point = p_raw.copy()
    after = state.get("after") or {}
    past = _load_parquet(_live_key(job_id, "log.parquet"))
    bt = _load_parquet(f"forecast/{job_id}/backtest.parquet")
    y_now = readings["clean_target"]

    def history(col_bt, col_live):
        parts = []
        if bt is not None and col_bt in bt.columns:
            b = bt.rename(columns={bt.columns[0]: "period_start"})
            parts.append(pd.DataFrame({"block": b["period_start"], "p": b[col_bt]}))
        if past is not None and col_live in past.columns:
            parts.append(pd.DataFrame({"block": past["period_start"], "p": past[col_live]}))
        if not parts:
            return None
        h = pd.concat(parts).dropna().drop_duplicates("block", keep="last")
        h = h[pd.DatetimeIndex(h["block"]) < T]
        return AF.History(h["block"], y_now.reindex(pd.DatetimeIndex(h["block"])).to_numpy(), {"p": h["p"].to_numpy()}, d)

    if after.get("bias") and spec.get("target") is not None:
        hh = history("model", "raw")
        if hh is not None:
            pc, used = AF.bias_corrected(fr.X["issue"], fr.X.index, p_raw, hh, d,
                                         after["bias"]["method"], after["bias"]["days"])
            point = _finish(pc, fr)
            out["correction"] = used[rows]
    out["forecast"] = point[rows]
    if after.get("ranges") and spec.get("target") is not None:
        q10 = _finish(BT.predict_fold({**spec, "loss": "q10"}, fr, 0), fr)
        q90 = _finish(BT.predict_fold({**spec, "loss": "q90"}, fr, 0), fr)
        parts = []
        if bt is not None and {"q10_raw", "q90_raw"} <= set(bt.columns):
            b = bt.rename(columns={bt.columns[0]: "period_start"})
            parts.append(pd.DataFrame({"block": b["period_start"], "lo": b["q10_raw"], "hi": b["q90_raw"]}))
        if past is not None and {"q10_raw", "q90_raw"} <= set(past.columns):
            parts.append(pd.DataFrame({"block": past["period_start"], "lo": past["q10_raw"], "hi": past["q90_raw"]}))
        if parts:
            h = pd.concat(parts).dropna().drop_duplicates("block", keep="last")
            h = h[pd.DatetimeIndex(h["block"]) < T]
            hh = AF.History(h["block"], y_now.reindex(pd.DatetimeIndex(h["block"])).to_numpy(),
                            {"lo": h["lo"].to_numpy(), "hi": h["hi"].to_numpy()}, d)
            lo, hi = AF.calibrated_ranges(fr.X["issue"], q10, q90, point, hh, after["ranges"].get("days", AF.RANGE_DAYS))
            out["p10"], out["p90"] = _finish(lo, fr)[rows], _finish(hi, fr)[rows]
        out["q10_raw"], out["q90_raw"] = q10[rows], q90[rows]
    name = f"forecasts/{T:%Y%m%dT%H%M}.csv"
    storage.save_bytes(_live_key(job_id, name), out.reset_index().to_csv(index=False).encode("utf-8"))
    log_rows = out.reset_index()
    log_rows["made_at"] = pd.Timestamp.now("UTC").tz_localize(None)
    allp = pd.concat([past, log_rows]) if past is not None else log_rows
    allp = allp.drop_duplicates(["issue", "period_start"], keep="last")
    _save_parquet(_live_key(job_id, "log.parquet"), allp)
    deg = sorted({x for v in out["degraded"] for x in str(v).split(",") if x})
    return {"issue": T.isoformat(), "file": name, "periods": int(len(out)),
            "delivered": int(out["delivered"].sum()), "degraded": deg,
            "readings_until": str(readings.index.max()), "spec": spec,
            "forecast": [{"period_start": i.isoformat(), "k": int(r.k), "delivered": bool(r.delivered),
                          "forecast": None if not np.isfinite(r.forecast) else round(float(r.forecast), 4),
                          **({"p10": round(float(r.p10), 4), "p90": round(float(r.p90), 4)}
                             if "p10" in out.columns and np.isfinite(r.p10) else {})}
                         for i, r in out.iterrows()]}


def live_status(job_id: str, db: Session) -> dict:
    """Every shadow run so far, scored against the readings that have arrived:
    delivered periods with a clean reading, forecast and simple forecast alike."""
    job = _job(job_id, db)
    state = get_state(job)
    d = _description(state)
    log_ = _load_parquet(_live_key(job_id, "log.parquet"))
    if log_ is None or log_.empty:
        return {"runs": [], "scored": 0}
    y = _live_readings(job, db, state, d)["clean_target"]
    log_ = log_[log_["delivered"]].copy()
    log_["actual"] = y.reindex(pd.DatetimeIndex(log_["period_start"])).to_numpy()
    if "fc_active" in log_.columns:
        log_ = log_[log_["fc_active"]]
    ok = log_["actual"].notna() & log_["forecast"].notna()

    def mae(a, b):
        e = (a - b).abs()
        return round(float(e.mean()), 4) if e.notna().any() else None
    runs = []
    for t, g in log_.groupby("issue"):
        s = g[ok.loc[g.index]]
        runs.append({"issue": str(t), "delivered": int(len(g)), "verified": int(len(s)),
                     "MAE": mae(s["forecast"], s["actual"]), "MAE_baseline": mae(s["baseline"], s["actual"])})
    s = log_[ok]
    return {"runs": runs[-200:], "scored": int(len(s)),
            "MAE": mae(s["forecast"], s["actual"]), "MAE_baseline": mae(s["baseline"], s["actual"]),
            "note": "Shadow mode: forecasts are kept in this application's storage only."}


def summary(job_id: str, db: Session) -> dict:
    """Where the job stands: what is confirmed, what each later stage produced."""
    job = _job(job_id, db)
    s = get_state(job)
    desc = s.get("description")
    problems, open_fields = [], []
    if desc and desc.get("target_column") and desc.get("period_seconds"):
        d = Description.from_dict(desc)
        problems, open_fields = d.problems(), d.unconfirmed()
    return {"job_id": job_id, "stages": [{"stage": st, "label": STAGE_LABELS[st]} for st in STAGES],
            "inputs": s.get("inputs") or {}, "description": desc,
            "description_ready": bool(s.get("description_ready")),
            "description_problems": problems, "description_open_fields": open_fields,
            "rules": s.get("rules"), "quality_summary": s.get("quality_summary"),
            "quality_executed": bool(s.get("quality_executed")),
            "site": s.get("site") or {}, "drivers": s.get("drivers"),
            "pool_named": s.get("pool_named") or [], "pool_refused": s.get("pool_refused") or {},
            "after": s.get("after"),
            "weather_models": [{"name": n, "label": m["label"], "delay_h": m["delay_h"],
                                "day_old_only": bool(m.get("day_old_only"))}
                               for n, m in DR.CATALOG.items()],
            "weather_variables": [{"name": v, **m} for v, m in DR.VARIABLE_CATALOG.items()],
            "weather_required": DR.DOMAIN_REQUIRED, "weather_usual": DR.DOMAIN_SUGGESTED,
            "plan": s.get("plan"), "baseline": s.get("baseline"),
            "baseline_table": s.get("baseline_table"), "spec": s.get("spec"),
            "model_table": s.get("model_table"), "holdout": s.get("holdout"),
            "learner": LN.backend(),
            "log": s.get("log") or [],
            "fixed_rules": ["No random split.",
                            "A weather run is read only after its publication delay; "
                            "stitched archives are not used.",
                            "The gap between training and a test window is never shorter "
                            "than the horizon.",
                            "Every compared forecast is scored on the same periods.",
                            "The hold-out is not loaded by any experiment; its first read "
                            "is the result, later reads are information only.",
                            "Every candidate tried is logged, kept or not."]}
