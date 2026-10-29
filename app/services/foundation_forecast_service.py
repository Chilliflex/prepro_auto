"""
Zero-shot forecasts with a foundation model, on the cleaned time series.

What this service promises, in order:

  readiness   every check runs BEFORE the model is loaded, and a failure
              names the number that failed. Two checks guard against things
              TimesFM does silently: it straight-line-fills missing values
              inside a context without saying so, and it interpolates
              leading gaps away. The service counts both first and says so
              on the result.
  units       a cleaning stage may have z-scored the target. A forecast in
              z-units scored in z-units is consistent and useless for a
              schedule, so the run forecasts the snapshot from just BEFORE
              the first unit-changing step on the target, and says which.
  windows     the most recent N stretches of H steps are held back and each
              is forecast from a context that ends at its own origin
              (app.foundation.windows). Nothing is fit and no setting is
              picked by looking at a score, so every window is a genuine
              out-of-sample test — which only stays true because the tab
              offers no model settings to tune.
  scoring     MAE/RMSE pooled and per lead, persistence and seasonal-naive
              on the same windows, skill with the Step-7 formula, and the
              q10–q90 band's coverage MEASURED next to its nominal 80 %.
  outputs     a PREDICTED-marked CSV, a standalone HTML chart, and the
              forecast store (issue). The cleaned dataset is never written:
              forecast rows are future timestamps with no measurement
              behind them, and a later Step-7 run would train on them.

One run at a time per process; the model loads once and stays resident.
"""

from __future__ import annotations

import csv
import io
import json
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import SessionLocal
from app.foundation import scoring as S
from app.foundation import windows as W
from app.foundation.port import MIN_CONTEXT, QUANTILES, ForecastModel, ModelUnavailable
from app.foundation.timesfm_adapter import default_max_context
from app.models.forecast import ForecastRecord
from app.models.foundation_run import FoundationRun
from app.models.job import PipelineJob
from app.models.snapshot import TransformationLog
from app.preprocessing.time_index import (_parse_datetime, analyze_time_series,
                                          detect_time_columns)
from app.services.file_reader import read_dataframe
from app.services.storage import storage
from app.services.versioning_service import _snapshot_at, load_active_dataframe

log = get_logger(__name__)

MODEL_LABEL = "timesfm-2.5"
UNIT_CHANGING = ("scale_standard", "scale_minmax", "scale_robust",
                 "scale_log1p", "scale_boxcox", "scale_yeojohnson")
# Judgement calls, printed on every result.
MAX_MISSING_SHARE = 0.05
MAX_GAP_SECONDS = 3600.0
HISTORY_TAIL = 2000            # points of history returned for the chart
_JUDGEMENT = [
    f"held-back windows: {W.N_WINDOWS} (at least {W.MIN_WINDOWS})",
    f"context gaps warned about above {MAX_MISSING_SHARE:.0%} missing or a single "
    f"gap longer than {int(MAX_GAP_SECONDS / 60)} min (straight-line filled, counted)",
    "filled/replaced/masked cells stay in the context but are not scored",
    "max context: 16,384 points on a GPU, 4,096 on a CPU unless "
    "TIMESFM_MAX_CONTEXT is set",
]

_RUN_LOCK = threading.Lock()       # one forecast run at a time per process
_MODEL_OVERRIDE: ForecastModel | None = None


def use_model(model: ForecastModel | None) -> None:
    """Route every run through `model` instead of TimesFM (tests, dry runs).
    None restores TimesFM."""
    global _MODEL_OVERRIDE
    _MODEL_OVERRIDE = model


def _resolve_model() -> ForecastModel:
    if _MODEL_OVERRIDE is not None:
        return _MODEL_OVERRIDE
    from app.foundation.timesfm_adapter import get_model
    return get_model()


def model_status() -> dict:
    if _MODEL_OVERRIDE is not None:
        i = _MODEL_OVERRIDE.info
        return {"installed": True, "reason": None, "model_id": i.model_id,
                "revision": i.revision, "device": i.device, "licence": i.licence,
                "override": True}
    from app.foundation.timesfm_adapter import status
    return status()


def _max_context() -> int:
    if _MODEL_OVERRIDE is not None:
        return int(_MODEL_OVERRIDE.info.max_context)
    return default_max_context()


# ── the series to forecast ──────────────────────────────────────────────────
def _job(job_id: str, db: Session) -> PipelineJob:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    return job


def _frame_at(job: PipelineJob, version: int, db: Session) -> pd.DataFrame:
    snap = _snapshot_at(job.id, version, db)
    if snap is not None:
        return pd.read_parquet(io.BytesIO(storage.load_bytes(snap.storage_key)))
    return read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)


def _units_guard(job: PipelineJob, target: str, db: Session) -> tuple[int, str | None]:
    """The snapshot version to forecast from, and why. Active unless a
    unit-changing step on the target is in the applied history."""
    active = int(job.active_version or 0)
    logs = db.scalars(select(TransformationLog).where(
        TransformationLog.job_id == job.id,
        TransformationLog.column_name == target,
        TransformationLog.action.in_(UNIT_CHANGING))).all()
    applied = [l for l in logs if l.snapshot_version is not None
               and 0 < l.snapshot_version <= active]
    if not applied:
        return active, None
    first = min(applied, key=lambda l: l.snapshot_version)
    use = int(first.snapshot_version) - 1
    return use, (f"'{target}' was rescaled by {first.action} at v{first.snapshot_version}; "
                 f"forecasting v{use} so the forecast is in the units the "
                 f"plant reports, not in {first.action.replace('scale_', '')} units")


def time_axis(job: PipelineJob, df: pd.DataFrame) -> dict:
    """Which column is the clock and how long a step is.

    From the Time Index stage when it has been executed (that is the
    designated, parsed, sorted, deduplicated axis). Otherwise DETECTED for
    this run only, with the same detector the stage uses — nothing is
    committed, and the result says so. A forecast needs a clock and a step;
    it does not need the stage to have been approved first."""
    meta = job.ts_meta or {}
    if meta.get("time_column") and meta.get("time_column") in df.columns:
        return {"time_column": meta["time_column"], "freq_seconds": meta.get("freq_seconds"),
                "freq_label": meta.get("freq_label"), "epoch_unit": meta.get("epoch_unit"),
                "source": "time_index", "note": None,
                "conformance": meta.get("conformance")}
    cands = [c for c in detect_time_columns(df) if c.get("parse_rate", 0) >= 0.9]
    if not cands:
        return {"time_column": None, "freq_seconds": None, "freq_label": None,
                "source": "none", "epoch_unit": None,
                "note": "no column parses as timestamps (≥ 90 % of values) — "
                        "there is no clock to forecast along"}
    best = cands[0]
    try:
        a = analyze_time_series(df, best["column"], best.get("epoch_unit"))
    except ValueError as e:
        return {"time_column": best["column"], "freq_seconds": None, "freq_label": None,
                "source": "detected", "epoch_unit": best.get("epoch_unit"), "note": str(e)}
    conf = a.get("conformance")
    note = (f"Time Index stage not executed — using detected column '{best['column']}'"
            + (f" at {a['freq_label']} ({conf:.0%} of steps match)" if a.get("freq_seconds") else
               " (no regular step detected)")
            + " for this run only; the dataset is not changed"
            + (f"; {a['n_duplicate_rows']} duplicate timestamp(s) are dropped for the forecast"
               if a.get("n_duplicate_rows") else "")
            + (f"; {a['n_backward']} out-of-order row(s) are sorted" if a.get("n_backward") else "")
            + ". Executing the stage records this on the job.")
    return {"time_column": best["column"], "freq_seconds": a.get("freq_seconds"),
            "freq_label": a.get("freq_label"), "epoch_unit": best.get("epoch_unit"),
            "source": "detected", "note": note, "conformance": conf}


def _series(job: PipelineJob, db: Session, target: str) -> dict:
    """The target as a clean float array in time order, with everything the
    checks and the result need to say about it."""
    version, units_note = _units_guard(job, target, db)
    df = _frame_at(job, version, db) if version != int(job.active_version or 0) \
        else load_active_dataframe(job, db)
    ax = time_axis(job, df)
    tcol, freq = ax["time_column"], ax["freq_seconds"]
    if not tcol:
        raise ValueError(ax["note"])
    if ax["source"] == "time_index":
        t = pd.to_datetime(df[tcol], errors="coerce")
    else:
        t, _tz = _parse_datetime(df[tcol], epoch_unit=ax.get("epoch_unit"))
    if getattr(t.dtype, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    keep = t.notna().to_numpy()
    df, t = df.loc[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    order = np.argsort(t.to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    t = t.iloc[order].reset_index(drop=True)
    dup = t.duplicated(keep="first").to_numpy()
    if dup.any():
        df, t = df.loc[~dup].reset_index(drop=True), t[~dup].reset_index(drop=True)
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
    flags = W.flag_columns(df, target)
    return {"t": t, "y": y, "df": df, "flag_cols": flags,
            "flags": df[flags] if flags else None,
            "version": version, "units_note": units_note,
            "time_column": tcol, "freq_seconds": float(freq) if freq else None,
            "time_axis": ax}


def _fill_context(ctx: np.ndarray) -> tuple[np.ndarray, int]:
    """Strip leading NaN and straight-line-fill the rest — what TimesFM would
    do on its own — but counted, so the result can say how many points."""
    a = np.asarray(ctx, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        return a[:0], 0
    first = int(np.argmax(finite))
    a = a[first:]
    finite = finite[first:]
    n_fill = int((~finite).sum())
    if n_fill:
        idx = np.arange(len(a))
        a = a.copy()
        a[~finite] = np.interp(idx[~finite], idx[finite], a[finite])
    return a, n_fill


def _label_steps(steps: int, freq: float | None) -> str:
    if not freq:
        return f"{steps} step(s)"
    secs = steps * freq
    if secs % 86_400 == 0:
        return f"{int(secs // 86_400)} day(s)"
    if secs % 3_600 == 0:
        return f"{int(secs // 3_600)} h"
    return f"{secs / 60:g} min"


# ── readiness ───────────────────────────────────────────────────────────────
def readiness(job_id: str, db: Session, target: str, horizon: int) -> dict:
    """Every check, pass or fail with its number. Never loads the model."""
    job = _job(job_id, db)
    checks: list[dict] = []
    out: dict = {"job_id": job_id, "target": target, "horizon_steps": int(horizon),
                 "checks": checks, "ok": False, "can_run": False, "warnings": [],
                 "judgement_calls": _JUDGEMENT,
                 "levels_note": ("block = a forecast is impossible without it; "
                                 "warn = the run proceeds and the result discloses it")}

    def add(name, level, detail):
        """level: 'ok' | 'warn' | 'block'. Only a block stops the run."""
        checks.append({"name": name, "ok": level != "block", "level": level, "detail": detail})
        if level == "warn":
            out["warnings"].append(f"{name}: {detail}")
        return level != "block"

    def finish():
        out["can_run"] = out["ok"] = not any(c["level"] == "block" for c in checks)
        return out

    if not add("dataset type", "ok" if (job.dataset_type or "tabular") == "time_series" else "block",
               "a time-series upload" if (job.dataset_type or "") == "time_series"
               else f"this job is '{job.dataset_type or 'tabular'}' — zero-shot "
                    f"forecasting needs a time-series upload"):
        return finish()
    df = load_active_dataframe(job, db)
    ax = time_axis(job, df)
    tcol, freq = ax["time_column"], ax["freq_seconds"]
    out["time_axis"] = {k: v for k, v in ax.items() if k != "note"}
    if not tcol:
        add("time column", "block", ax["note"])
        return finish()
    add("time column", "ok" if ax["source"] == "time_index" else "warn",
        f"'{tcol}' (Time Index stage)" if ax["source"] == "time_index" else ax["note"])
    if not add("step size", "ok" if freq else "block",
               f"{ax.get('freq_label') or freq} ({freq} s)" if freq
               else "no regular step detected — an irregular series has no step to "
                    "place a forecast on (target_time = origin + h × step)"):
        return finish()
    out["freq_seconds"] = float(freq)
    out["horizon_label"] = _label_steps(int(horizon), float(freq))
    if horizon < 1:
        add("horizon", "block", "at least 1 step")
        return finish()

    numeric = [c for c in df.columns if c != tcol
               and pd.api.types.is_numeric_dtype(df[c])
               and not any(str(c).endswith(s) for s in W.FLAG_SUFFIXES)]
    if not add("target", "ok" if target in numeric else "block",
               f"'{target}' — numeric" if target in numeric
               else f"'{target}' is not a numeric column here; numeric columns: "
                    f"{numeric[:12]}{'…' if len(numeric) > 12 else ''}"):
        out["numeric_columns"] = numeric
        return finish()
    out["numeric_columns"] = numeric

    ser = _series(job, db, target)
    out["data_version"] = ser["version"]
    out["units_note"] = ser["units_note"]
    add("units", "warn" if ser["units_note"] else "ok",
        ser["units_note"] or "no rescaling step on the target — forecasting the current version")
    n = int(len(ser["y"]))
    out["n_points"] = n
    max_ctx = _max_context()
    out["max_context"] = max_ctx
    try:
        wins, thin = W.plan_windows(n, int(horizon), max_ctx)
    except ValueError as e:
        add("history", "block", str(e))
        return finish()
    out["n_windows"] = len(wins)
    add("history", "warn" if thin else "ok",
        f"{n} points → {len(wins)} held-back window(s) of {horizon}"
        + (f" — {thin}" if thin else ""))
    if thin:
        out["thin_note"] = thin

    # gaps inside every context the model will read
    worst_share, worst_gap = 0.0, 0.0
    read = np.zeros(n, dtype=bool)                 # every series point some context reads
    for w in wins:
        rep = W.gap_report(W.context_for(ser["y"], w), float(freq))
        worst_share = max(worst_share, rep["missing_share"])
        worst_gap = max(worst_gap, rep["longest_gap_seconds"])
        read[w.ctx_start:w.origin] = True
    rep = W.gap_report(W.final_context(ser["y"], max_ctx), float(freq))
    worst_share = max(worst_share, rep["missing_share"])
    worst_gap = max(worst_gap, rep["longest_gap_seconds"])
    read[max(0, n - max_ctx):] = True
    n_fill_distinct = int((read & ~np.isfinite(ser["y"])).sum())
    # A context with too few real points cannot be forecast at all; anything
    # else is filled by straight lines — counted, warned about, never hidden.
    usable = min(int(np.isfinite(W.context_for(ser["y"], w)).sum()) for w in wins)
    usable = min(usable, int(np.isfinite(W.final_context(ser["y"], max_ctx)).sum()))
    if usable < MIN_CONTEXT:
        add("gaps in the context", "block",
            f"a context has only {usable} real point(s); the model needs {MIN_CONTEXT}")
        return finish()
    gaps_fine = worst_share <= MAX_MISSING_SHARE and worst_gap <= MAX_GAP_SECONDS
    add("gaps in the context", "ok" if gaps_fine else "warn",
        (f"worst context: {worst_share:.1%} missing, longest gap {worst_gap / 60:g} min"
         + ("" if gaps_fine else
            f" — above the {MAX_MISSING_SHARE:.0%} / {MAX_GAP_SECONDS / 60:g} min guide; "
            f"those points are straight-line filled for the model's input and the "
            f"result says so. Expect the forecast to lean on the fill.")))
    if n_fill_distinct:
        out["fill_note"] = (f"{n_fill_distinct} missing point(s) in the history the model "
                            f"reads will be straight-line filled for its input (TimesFM does "
                            f"this silently; here it is counted)")

    # filled values: not a refusal, a disclosure
    if ser["flag_cols"]:
        n_flag = int((ser["flags"].to_numpy().astype(float) > 0).any(axis=1).sum())
        add("filled values", "ok",
            f"{n_flag} cell(s) flagged by the cleaner ({', '.join(ser['flag_cols'])}) "
            f"stay in the context and are left out of the scoring")
    else:
        add("filled values", "ok",
            "no cleaner flags on this target — the scoring includes any filled values")

    st = model_status()
    add("model", "ok" if st.get("installed") else "block",
        (f"{st.get('model_id')} on {st.get('device')}"
         + (" (weights cached)" if st.get("weights_cached") else
            " (first run downloads ~800 MB)" if st.get("weights_cached") is False else ""))
        if st.get("installed") else f"{st.get('reason')} — {st.get('install_hint')}")
    out["model"] = st
    return finish()


# ── runs ────────────────────────────────────────────────────────────────────
def _row(r: FoundationRun) -> dict:
    return {"run_id": r.run_id, "job_id": r.job_id, "data_version": r.data_version,
            "target": r.target, "horizon_steps": r.horizon_steps,
            "model_id": r.model_id, "revision": r.revision,
            "config": json.loads(r.config_json) if r.config_json else None,
            "status": r.status, "progress": r.progress, "error": r.error,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "finished_at": r.finished_at.isoformat() if r.finished_at else None}


def start_run(job_id: str, db: Session, target: str, horizon: int,
              background: bool = True) -> dict:
    """Check readiness, record the run, and execute it — on a worker thread
    by default so the request returns at once and the tab polls; inline for
    the notebook, which then gets the finished result back."""
    rd = readiness(job_id, db, target, horizon)
    if not rd["can_run"]:
        failed = [c for c in rd["checks"] if c["level"] == "block"]
        raise ValueError("Cannot run: " + "; ".join(
            f"{c['name']}: {c['detail']}" for c in failed))
    row = FoundationRun(job_id=job_id, data_version=int(rd["data_version"]),
                        target=target, horizon_steps=int(horizon),
                        model_id=rd["model"].get("model_id") or MODEL_LABEL,
                        revision=rd["model"].get("revision"),
                        status="queued", progress="queued")
    db.add(row)
    db.commit()
    run_id = row.run_id
    if background:
        t = threading.Thread(target=execute_run, args=(run_id,), daemon=True,
                             name=f"timesfm-{run_id[:12]}")
        t.start()
        return _row(row)
    execute_run(run_id)
    db.expire_all()          # the worker committed on its own session
    return get_run(run_id, db)


def _progress(run_id: str, text: str) -> None:
    db = SessionLocal()
    try:
        r = db.get(FoundationRun, run_id)
        if r is not None:
            r.progress = text
            r.status = "running"
            db.commit()
    finally:
        db.close()


def execute_run(run_id: str) -> None:
    """The whole run, on its own DB session. Every failure lands on the row."""
    db = SessionLocal()
    try:
        row = db.get(FoundationRun, run_id)
        if row is None:
            return
        job = _job(row.job_id, db)
        if _RUN_LOCK.locked():
            _progress(run_id, "queued behind another run")
        with _RUN_LOCK:
            try:
                _progress(run_id, "loading model")
                t0 = time.perf_counter()
                model = _resolve_model()
                load_s = round(time.perf_counter() - t0, 2)
                _progress(run_id, "reading the series")
                result = _forecast_job(job, db, row.target, row.horizon_steps, model,
                                       progress=lambda txt: _progress(run_id, txt))
                result["timing"]["model_ready_seconds"] = load_s
                key = f"foundation/{run_id}/result.json"
                storage.save_bytes(key, json.dumps(result).encode("utf-8"))
                row = db.get(FoundationRun, run_id)
                row.result_key = key
                row.model_id = result["model"]["model_id"]
                row.revision = result["model"]["revision"]
                row.config_json = json.dumps(result["model"]["config"])
                row.status = "done"
                row.progress = "done"
                row.finished_at = datetime.now(timezone.utc)
                db.commit()
                log.info(f"TimesFM run {run_id[:12]} done: {row.target} h={row.horizon_steps} "
                         f"skill vs persistence {result['backtest']['skill']['persistence']}")
            except (ModelUnavailable, ValueError, RuntimeError) as e:
                row = db.get(FoundationRun, run_id)
                row.status = "failed"
                row.error = str(e)
                row.progress = "failed"
                row.finished_at = datetime.now(timezone.utc)
                db.commit()
                log.warning(f"TimesFM run {run_id[:12]} failed: {e}")
            except Exception as e:  # noqa: BLE001 - the row must never stay "running"
                row = db.get(FoundationRun, run_id)
                row.status = "failed"
                row.error = f"{type(e).__name__}: {e}"
                row.progress = "failed"
                row.finished_at = datetime.now(timezone.utc)
                db.commit()
                log.exception(f"TimesFM run {run_id[:12]} crashed")
    finally:
        db.close()


def _forecast_job(job: PipelineJob, db: Session, target: str, horizon: int,
                  model: ForecastModel, progress=None) -> dict:
    progress = progress or (lambda txt: None)
    ser = _series(job, db, target)
    y, t, freq = ser["y"], ser["t"], ser["freq_seconds"]
    n = len(y)
    max_ctx = int(model.info.max_context)
    wins, thin = W.plan_windows(n, horizon, max_ctx)

    # one batched call: every held-back window, then the final forecast
    contexts, n_ctx_touched = [], 0
    read = np.zeros(n, dtype=bool)
    for w in wins:
        c, k = _fill_context(W.context_for(y, w))
        contexts.append(c)
        n_ctx_touched += int(k > 0)
        read[w.ctx_start:w.origin] = True
    c, k = _fill_context(W.final_context(y, max_ctx))
    contexts.append(c)
    n_ctx_touched += int(k > 0)
    read[max(0, n - max_ctx):] = True
    n_filled = int((read & ~np.isfinite(y)).sum())    # distinct series points
    for i, c in enumerate(contexts):
        if len(c) < MIN_CONTEXT:
            raise ValueError(f"context {i + 1} has only {len(c)} usable points "
                             f"(need {MIN_CONTEXT}) — the history before it is "
                             f"missing")
    progress(f"forecasting {len(wins)} window(s) + final in one pass")
    t0 = time.perf_counter()
    point, quant = model.forecast(contexts, horizon)
    fc_s = round(time.perf_counter() - t0, 2)
    point = np.asarray(point, dtype=float)
    quant = np.asarray(quant, dtype=float)
    q_index = {q: i for i, q in enumerate(QUANTILES)}
    q10, q90 = quant[:, :, q_index[0.1]], quant[:, :, q_index[0.9]]

    # scoring on the held-back windows
    Wn = len(wins)
    A = np.zeros((Wn, horizon)); M = np.zeros((Wn, horizon), dtype=bool)
    P = point[:Wn]; PERS = np.zeros((Wn, horizon)); SEAS = np.full((Wn, horizon), np.nan)
    m = S.season_length(freq) if freq else None
    for i, w in enumerate(wins):
        A[i] = y[w.start:w.end]
        M[i] = W.scoring_mask(ser["flags"], y, w.start, w.end)
        PERS[i] = S.persistence_forecast(y, w.origin, horizon)
        if m:
            SEAS[i] = S.seasonal_naive_forecast(y, w.origin, horizon, m)
    model_err = S.errors(A.ravel(), P.ravel(), M.ravel())
    pers_err = S.errors(A.ravel(), PERS.ravel(), M.ravel())
    backtest: dict = {
        "timesfm": model_err, "persistence": pers_err,
        "skill": {"persistence": S.skill(model_err, pers_err)},
        "skill_note": S.SKILL_NOTE,
        "coverage": S.coverage(A.ravel(), q10[:Wn].ravel(), q90[:Wn].ravel(), M.ravel()),
        "by_lead": [],
        "n_windows": Wn,
        "n_scored": model_err["n"],
        "n_left_out_flagged": int((~M).sum() - (~np.isfinite(A)).sum()),
        "n_left_out_missing": int((~np.isfinite(A)).sum()),
    }
    if m:
        seas_err = S.errors(A.ravel(), SEAS.ravel(), M.ravel())
        backtest["seasonal_naive"] = dict(seas_err, season_steps=m)
        backtest["skill"]["seasonal_naive"] = S.skill(model_err, seas_err)
    else:
        backtest["seasonal_naive"] = {
            "note": f"skipped — a day is not a whole number of {freq}-second steps"}
    lead_m = S.errors_by_lead(A, P, M)
    lead_p = S.errors_by_lead(A, PERS, M)
    lead_s = S.errors_by_lead(A, SEAS, M) if m else None
    for h in range(horizon):
        backtest["by_lead"].append({
            "lead": h + 1, "timesfm": lead_m[h]["mae"], "persistence": lead_p[h]["mae"],
            "seasonal_naive": lead_s[h]["mae"] if lead_s else None, "n": lead_m[h]["n"]})
    if thin:
        backtest["thin_note"] = thin

    # the chart payload: history tail, each window over its actuals, the final
    step = timedelta(seconds=freq)
    last_t = pd.Timestamp(t.iloc[-1])
    tail0 = max(0, n - HISTORY_TAIL)
    iso = lambda ts: pd.Timestamp(ts).isoformat()   # noqa: E731
    series = {
        "history": {"t": [iso(v) for v in t.iloc[tail0:]],
                    "y": _list(y[tail0:]), "from_index": tail0},
        "windows": [{"k": w.k, "origin_t": iso(t.iloc[w.origin]),
                     "t": [iso(v) for v in t.iloc[w.start:w.end]],
                     "actual": _list(A[i]), "p50": _list(P[i]),
                     "q10": _list(q10[i]), "q90": _list(q90[i]),
                     "persistence": _list(PERS[i]),
                     "scored": [bool(v) for v in M[i]]}
                    for i, w in enumerate(wins)],
        "final": {"origin_t": iso(last_t),
                  "t": [iso(last_t + step * (h + 1)) for h in range(horizon)],
                  "p50": _list(point[Wn]), "q10": _list(q10[Wn]), "q90": _list(q90[Wn]),
                  "persistence": _list(np.full(horizon, float(y[np.isfinite(y)][-1])))},
    }
    info = model.info
    return {
        "job_id": job.id, "target": target, "horizon_steps": horizon,
        "horizon_label": _label_steps(horizon, freq),
        "freq_seconds": freq, "time_column": ser["time_column"],
        "data_version": ser["version"], "units_note": ser["units_note"],
        "n_points": n, "max_context_used": int(min(max_ctx, n)),
        "time_axis": {k: v for k, v in ser["time_axis"].items()},
        "time_axis_note": ser["time_axis"].get("note"),
        "n_context_filled": n_filled,
        "fill_note": (f"{n_filled} missing point(s) in the history the model reads were "
                      f"straight-line filled for its input (they fall inside {n_ctx_touched} "
                      f"of the {len(contexts)} contexts; TimesFM would do this silently); "
                      f"none of them is scored") if n_filled else None,
        "model": {"model_id": info.model_id, "revision": info.revision,
                  "device": info.device, "licence": info.licence,
                  "max_context": info.max_context, "max_horizon": info.max_horizon,
                  "config": dict(info.config), "label": MODEL_LABEL,
                  "zero_shot": True},
        "backtest": backtest,
        "series": series,
        "timing": {"forecast_seconds": fc_s, "n_contexts": len(contexts)},
        "judgement_calls": _JUDGEMENT,
        "note": ("zero-shot: nothing was fit and no setting was chosen by looking at "
                 "a score, so every held-back window is a genuine out-of-sample test. "
                 "The windows are the most recent data — the same stretch Step 7 "
                 "seals as its test set — so this result is never set beside a "
                 "champion's test read to pick a winner."),
    }


def _list(a) -> list:
    return [None if not np.isfinite(v) else round(float(v), 6) for v in np.asarray(a, dtype=float)]


def _load_result(row: FoundationRun) -> dict | None:
    if not row.result_key or not storage.exists(row.result_key):
        return None
    return json.loads(storage.load_bytes(row.result_key).decode("utf-8"))


def get_run(run_id: str, db: Session) -> dict:
    row = db.get(FoundationRun, run_id)
    if row is None:
        raise KeyError(f"Run {run_id} not found.")
    out = _row(row)
    if row.status == "done":
        out["result"] = _load_result(row)
    return out


def list_runs(job_id: str, db: Session) -> dict:
    rows = db.scalars(select(FoundationRun).where(FoundationRun.job_id == job_id)
                      .order_by(FoundationRun.created_at.desc())).all()
    out = []
    for r in rows:
        d = _row(r)
        if r.status == "done":
            res = _load_result(r)
            if res:
                d["summary"] = {"timesfm": res["backtest"]["timesfm"],
                                "persistence": res["backtest"]["persistence"],
                                "skill": res["backtest"]["skill"],
                                "coverage": res["backtest"]["coverage"]}
        out.append(d)
    return {"job_id": job_id, "runs": out}


def discard_run(run_id: str, db: Session) -> dict:
    row = db.get(FoundationRun, run_id)
    if row is None:
        raise KeyError(f"Run {run_id} not found.")
    if row.status == "running":
        raise ValueError("The run is still executing — wait for it to finish.")
    if row.result_key:
        try:
            storage.delete(row.result_key)
        except Exception:  # noqa: BLE001 - best effort
            pass
    n_recs = db.query(ForecastRecord).filter(ForecastRecord.run_id == run_id).count()
    db.delete(row)
    db.commit()
    return {"run_id": run_id, "discarded": True,
            "note": (f"{n_recs} issued forecast record(s) stay in the store — they were "
                     f"issued and may already be reconciled" if n_recs else
                     "nothing was kept")}


# ── outputs ─────────────────────────────────────────────────────────────────
def _done(run_id: str, db: Session) -> tuple[FoundationRun, dict]:
    row = db.get(FoundationRun, run_id)
    if row is None:
        raise KeyError(f"Run {run_id} not found.")
    if row.status != "done":
        raise ValueError(f"Run {run_id[:12]} is {row.status}"
                         + (f": {row.error}" if row.error else ""))
    res = _load_result(row)
    if res is None:
        raise ValueError("The run's result is no longer in storage.")
    return row, res


def export_csv(run_id: str, db: Session) -> tuple[bytes, str]:
    """The final forecast, every value column marked PREDICTED, with a
    manifest as # header lines — the same convention as deliverable templates."""
    row, res = _done(run_id, db)
    f = res["series"]["final"]
    bt = res["backtest"]
    buf = io.StringIO()
    hdr = [
        f"# PrePro Auto TimesFM forecast · run {run_id}",
        f"# target: {res['target']} · horizon: {res['horizon_steps']} step(s) = {res['horizon_label']}",
        f"# model: {res['model']['model_id']} @ {res['model']['revision']} · zero-shot (nothing fit) · {res['model']['licence']}",
        f"# data: job {res['job_id']} v{res['data_version']} · issued from {f['origin_t']}",
        f"# backtest ({bt['n_windows']} held-back windows, {bt['n_scored']} scored points): "
        f"TimesFM MAE {bt['timesfm']['mae']} RMSE {bt['timesfm']['rmse']} · persistence MAE {bt['persistence']['mae']} "
        f"· skill vs persistence (RMSE) {bt['skill']['persistence']['rmse']}",
        f"# coverage of q10-q90: {bt['coverage']['measured']} (nominal {bt['coverage']['nominal']})",
        "# every value column below is PREDICTED — none of these rows is a measurement",
    ]
    if res.get("units_note"):
        hdr.append(f"# units: {res['units_note']}")
    buf.write("\n".join(hdr) + "\n")
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(["target_time", "lead", f"{res['target']}__PREDICTED_p50",
                 f"{res['target']}__PREDICTED_q10", f"{res['target']}__PREDICTED_q90",
                 "persistence"])
    for i, ts in enumerate(f["t"]):
        wr.writerow([ts, i + 1, f["p50"][i], f["q10"][i], f["q90"][i], f["persistence"][i]])
    return buf.getvalue().encode("utf-8"), f"timesfm_{res['target']}_{run_id[:12]}.csv"


def export_html(run_id: str, db: Session) -> tuple[bytes, str]:
    """A self-contained chart file of the backtest windows and the final
    forecast — opens offline in any browser."""
    from app.services.plot_html_service import actual_vs_predicted_figure, standalone_html
    row, res = _done(run_id, db)
    t, actual, p50, q10, q90, pers = [], [], [], [], [], []
    hist = res["series"]["history"]
    first_win_t = res["series"]["windows"][0]["t"][0]
    for ts, v in zip(hist["t"], hist["y"]):
        if ts < first_win_t:
            t.append(ts); actual.append(v); p50.append(None); q10.append(None); q90.append(None); pers.append(None)
    for w in res["series"]["windows"]:
        t += w["t"]; actual += w["actual"]; p50 += w["p50"]; q10 += w["q10"]; q90 += w["q90"]; pers += w["persistence"]
    f = res["series"]["final"]
    t += f["t"]; actual += [None] * len(f["t"]); p50 += f["p50"]; q10 += f["q10"]; q90 += f["q90"]; pers += f["persistence"]
    bt = res["backtest"]
    sk = bt["skill"]["persistence"]["rmse"]
    headline = (f"{res['horizon_steps']} step(s) ahead ({res['horizon_label']}) · "
                f"TimesFM MAE <b>{bt['timesfm']['mae']}</b> · persistence {bt['persistence']['mae']} · "
                f"skill {'+' if sk and sk > 0 else ''}{round(100 * sk, 1) if sk is not None else 'n/a'}% · "
                f"q10–q90 coverage {bt['coverage']['measured']} of nominal 0.8")
    traces, layout = actual_vs_predicted_figure(
        t, actual, [{"name": "TimesFM (zero-shot)", "y": p50, "hue_index": 0}], pers,
        res["target"], headline, band={"name": "q10–q90", "lo": q10, "hi": q90},
        open_last_share=min(0.6, (len(t) - len(hist["t"]) + sum(len(w["t"]) for w in res["series"]["windows"])) / max(len(t), 1) + 0.05))
    manifest = {
        "run": run_id, "target": res["target"], "horizon": f"{res['horizon_steps']} steps = {res['horizon_label']}",
        "model": f"{res['model']['model_id']} @ {res['model']['revision']} on {res['model']['device']}",
        "licence": res["model"]["licence"], "zero-shot": "nothing fit, no setting tuned",
        "data": f"job {res['job_id']} v{res['data_version']}",
        "units": res.get("units_note") or "as reported",
        "held-back windows": f"{bt['n_windows']} × {res['horizon_steps']} steps, {bt['n_scored']} scored points",
        "TimesFM": bt["timesfm"], "persistence": bt["persistence"],
        "seasonal-naive": bt.get("seasonal_naive"), "skill": bt["skill"],
        "coverage": bt["coverage"], "fill": res.get("fill_note") or "none",
        "judgement calls": res["judgement_calls"],
    }
    html_bytes = standalone_html(
        f"TimesFM forecast · {res['target']}",
        f"Held-back windows over their actuals, then the forecast beyond the data · "
        f"job {res['job_id'][:8]} v{res['data_version']} · zero-shot, nothing fit",
        traces, layout, manifest)
    return html_bytes, f"timesfm_{res['target']}_{run_id[:12]}.html"


def issue_run(run_id: str, db: Session) -> dict:
    """The final forecast into the forecast store: one ForecastRecord per lead
    1..H from the run's origin, persistence captured alongside. Reconcile and
    accuracy then treat it exactly like any other run. Idempotent."""
    row, res = _done(run_id, db)
    job = _job(row.job_id, db)
    if not (job.ts_meta or {}).get("time_column"):
        raise ValueError("Issuing to the forecast store needs the Time Index stage "
                         "executed on this job — the store reconciles actuals against "
                         "the designated time column. The CSV and HTML exports work "
                         "without it.")
    f = res["series"]["final"]
    origin = pd.Timestamp(f["origin_t"]).to_pydatetime()
    if getattr(origin, "tzinfo", None) is not None:
        origin = origin.replace(tzinfo=None)
    existing = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == row.job_id, ForecastRecord.run_id == run_id,
        ForecastRecord.issue_time == origin)).first()
    if existing is not None:
        return {"run_id": run_id, "issued": [], "skipped": True,
                "reason": f"already issued for issue_time {origin.isoformat()} (idempotent skip)"}
    step = timedelta(seconds=float(res["freq_seconds"]))
    issued = []
    for i, ts in enumerate(f["t"]):
        if f["p50"][i] is None:
            continue
        rec = ForecastRecord(
            job_id=row.job_id, run_id=run_id, model_id=MODEL_LABEL,
            source_target=res["target"], horizon_steps=i + 1,
            issue_time=origin, target_time=origin + step * (i + 1),
            predicted=round(float(f["p50"][i]), 6),
            persistence=(round(float(f["persistence"][i]), 6)
                         if f["persistence"][i] is not None else None))
        db.add(rec)
        issued.append({"lead": i + 1, "target_time": rec.target_time.isoformat(),
                       "predicted": rec.predicted})
    db.commit()
    return {"run_id": run_id, "issue_time": origin.isoformat(),
            "n_issued": len(issued), "issued": issued[:5], "skipped": False,
            "note": ("issue_time is the data's last timestamp at run time; each lead "
                     "is its own record, so live accuracy by lead time comes for free")}
