"""
Forecast store: issue → reconcile → accuracy, plus an in-process scheduler.

Issue      predict from the LATEST feature row of the job's current data,
           one record per trained forecast run. issue_time is the data's own
           timestamp (not the wall clock), so the store is deterministic and
           the target_time arithmetic (issue + H·freq) is checkable. The
           persistence prediction is captured from the same row at the same
           instant. Re-issuing on unchanged data is an idempotent skip.

Reconcile  fill `actual` for records whose target_time now exists in the
           data. Nothing is interpolated: a target_time with no realized row
           stays open, and a NaN actual stays open too.

Accuracy   grouped by (run, horizon): MAE/RMSE of the model AND of
           persistence over the SAME reconciled records, with live skill
           = 1 − rmse_model / rmse_persistence. Overlapping scheduled runs
           populate multiple horizons per target_time, which is exactly the
           skill-vs-lead-time curve.

Scheduler  a daemon-thread interval loop calling issue + reconcile. It LIVES
           WITH THIS SERVER PROCESS — an honest local-first scheduler, not an
           orchestrator; production cadence belongs to OS cron / Task
           Scheduler hitting POST .../forecasts/issue, and the status payload
           says so. Records always land in the DB either way.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.forecast import ForecastRecord
from app.models.ml_run import MLRun
from app.services.versioning_service import load_active_dataframe

log = get_logger(__name__)


def _ts_job(job_id: str, db: Session) -> tuple[PipelineJob, str, float]:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError("Forecast issuing applies to time-series jobs only.")
    meta = job.ts_meta or {}
    tcol, freq = meta.get("time_column"), meta.get("freq_seconds")
    if not tcol:
        raise ValueError("Run and execute the Time Index stage first — "
                         "issuing needs the designated time column.")
    if not freq:
        raise ValueError(
            "No detected frequency (irregular series) — target_time = "
            "issue_time + horizon × step needs a step size."
        )
    return job, tcol, float(freq)


def _forecast_art(run_id: str, job_id: str, db: Session):
    """The trained artifact, verified to be THIS job's forecast run."""
    from app.services.ml_service import get_run
    art = get_run(run_id)                       # KeyError -> route 404
    if not (art.report.forecast or {}).get("horizon_steps"):
        raise ValueError(f"Run {run_id[:8]} is not a forecast run "
                         f"(no forecast_horizon was set).")
    row = db.get(MLRun, run_id)
    if row is not None and row.job_id and row.job_id != job_id:
        raise ValueError(f"Run {run_id[:8]} belongs to job "
                         f"{row.job_id[:8]}, not this one.")
    return art


def issue_forecasts(job_id: str, run_ids: list[str], db: Session) -> dict:
    """One prediction per run from the latest feature row. Returns the issued
    records plus per-run skips (idempotent re-issue, missing features)."""
    job, tcol, freq = _ts_job(job_id, db)
    df = load_active_dataframe(job, db)
    if tcol not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError(f"Time column '{tcol}' is not datetime in the "
                         f"current data — execute the Time Index stage.")
    df = df.sort_values(tcol, kind="stable").reset_index(drop=True)
    latest = df.iloc[[-1]]
    issue_time = pd.Timestamp(latest[tcol].iloc[0]).to_pydatetime()
    if getattr(issue_time, "tzinfo", None) is not None:
        issue_time = issue_time.replace(tzinfo=None)   # store on the dataset clock

    issued, skipped = [], []
    for rid in run_ids:
        art = _forecast_art(rid, job_id, db)
        fc = art.report.forecast
        horizon = int(fc["horizon_steps"])
        source = fc["source_target"]

        dup = db.scalars(select(ForecastRecord).where(
            ForecastRecord.job_id == job_id,
            ForecastRecord.run_id == rid,
            ForecastRecord.issue_time == issue_time)).first()
        if dup is not None:
            skipped.append({"run_id": rid, "reason": "already issued for "
                            f"issue_time {issue_time} (idempotent skip)"})
            continue

        feats = list(art.feature_schema.keys())
        missing = [c for c in feats if c not in df.columns]
        if missing:
            skipped.append({"run_id": rid, "reason":
                            f"feature column(s) missing from the current "
                            f"data: {missing[:5]}"})
            continue

        pred = float(art.pipeline.predict(latest[feats])[0])
        pers = latest[source].iloc[0] if source in latest.columns else None
        pers = (float(pers) if pers is not None and pd.notna(pers) else None)
        target_time = issue_time + timedelta(seconds=horizon * freq)

        rec = ForecastRecord(
            job_id=job_id, run_id=rid,
            model_id=art.report.best_model_id, source_target=source,
            horizon_steps=horizon, issue_time=issue_time,
            target_time=target_time, predicted=round(pred, 6),
            persistence=round(pers, 6) if pers is not None else None,
        )
        db.add(rec)
        issued.append({
            "run_id": rid, "model_id": rec.model_id,
            "horizon_steps": horizon,
            "issue_time": issue_time.isoformat(),
            "target_time": target_time.isoformat(),
            "predicted": rec.predicted,
            "persistence": rec.persistence,
        })
    db.commit()
    return {
        "job_id": job_id, "issue_time": issue_time.isoformat(),
        "issued": issued, "skipped": skipped,
        "note": ("issue_time is the LATEST data timestamp, not the wall "
                 "clock — the store stays deterministic and re-issuing on "
                 "unchanged data is a no-op"),
    }


def reconcile_forecasts(job_id: str, db: Session) -> dict:
    """Fill actuals for records whose target_time now exists in the data."""
    job, tcol, _freq = _ts_job(job_id, db)
    df = load_active_dataframe(job, db)
    if tcol not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError(f"Time column '{tcol}' is not datetime in the "
                         f"current data.")
    t = pd.to_datetime(df[tcol])
    if getattr(t.dtype, "tz", None) is not None:
        t = t.dt.tz_localize(None)

    open_recs = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id,
        ForecastRecord.actual.is_(None))).all()
    matched, still_open = 0, 0
    for rec in open_recs:
        hit = df.loc[t == pd.Timestamp(rec.target_time)]
        if len(hit) and rec.source_target in hit.columns:
            val = hit[rec.source_target].iloc[0]
            if pd.notna(val):
                rec.actual = round(float(val), 6)
                rec.reconciled_at = datetime.now(timezone.utc)
                matched += 1
                continue
        still_open += 1
    db.commit()
    return {"job_id": job_id, "reconciled_now": matched,
            "still_open": still_open,
            "note": "an actual is only ever a realized value from the data — "
                    "a target_time with no row (or a NaN) stays open"}


def forecast_accuracy(job_id: str, db: Session) -> dict:
    """Live operational accuracy per (run, horizon), from realized actuals."""
    recs = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id,
        ForecastRecord.actual.is_not(None))).all()
    n_open = len(db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id,
        ForecastRecord.actual.is_(None))).all())

    groups: dict = {}
    for r in recs:
        groups.setdefault((r.run_id, r.horizon_steps), []).append(r)

    rows = []
    for (rid, h), items in sorted(groups.items(), key=lambda kv: kv[0][1]):
        items = sorted(items, key=lambda it: it.issue_time)
        err = np.array([it.predicted - it.actual for it in items])
        row = {
            "run_id": rid, "model_id": items[0].model_id,
            "horizon_steps": h, "n": len(items),
            "mae": round(float(np.mean(np.abs(err))), 6),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 6),
            "first_issue": items[0].issue_time.isoformat(),
            "last_issue": items[-1].issue_time.isoformat(),
        }
        # Degradation check, rule stated: with ≥ 20 reconciled records, the
        # most recent quarter's RMSE is compared against the earlier
        # three-quarters'; recent > 1.5 × earlier flags "degrading".
        if len(items) >= 20:
            cut = int(len(items) * 0.75)
            early = np.sqrt(np.mean(err[:cut] ** 2))
            recent = np.sqrt(np.mean(err[cut:] ** 2))
            row["trend"] = {
                "earlier_rmse": round(float(early), 6),
                "recent_rmse": round(float(recent), 6),
                "degrading": bool(early > 0 and recent > 1.5 * early),
                "rule": "recent quarter vs earlier three-quarters; "
                        "recent > 1.5× earlier = degrading",
            }
        else:
            row["trend"] = {"note": f"{len(items)} record(s) — needs ≥ 20 "
                                    f"to assess a trend"}
        pers = [(it.persistence, it.actual) for it in items
                if it.persistence is not None]
        if pers:
            perr = np.array([p - a for p, a in pers])
            row["persistence_mae"] = round(float(np.mean(np.abs(perr))), 6)
            row["persistence_rmse"] = round(float(np.sqrt(np.mean(perr ** 2))), 6)
            if row["persistence_rmse"] > 0:
                row["skill_vs_persistence_rmse"] = round(
                    1.0 - row["rmse"] / row["persistence_rmse"], 4)
        rows.append(row)

    return {
        "job_id": job_id,
        "n_reconciled": len(recs), "n_open": n_open,
        "by_horizon": rows,
        "note": ("live operational accuracy — every number computed from "
                 "REALIZED actuals against what was predicted at issue time; "
                 "overlapping scheduled runs populate several horizons per "
                 "target_time, which is the skill-vs-lead-time curve"),
    }


# ── the store, drawn: actual vs every issued prediction ──────────────────────
def _run_labels(job_id: str, run_ids: list[str], db: Session) -> dict:
    """Human labels for runs of either kind (trained or zero-shot)."""
    from app.models.foundation_run import FoundationRun
    out = {}
    for r in db.scalars(select(MLRun).where(MLRun.run_id.in_(run_ids))).all():
        out[r.run_id] = {"label": f"{r.best_model_id} (trained)", "kind": "ml",
                         "model_id": r.best_model_id}
    for r in db.scalars(select(FoundationRun).where(FoundationRun.run_id.in_(run_ids))).all():
        out[r.run_id] = {"label": "TimesFM 2.5 (zero-shot)", "kind": "timesfm",
                         "model_id": r.model_id}
    for rid in run_ids:
        out.setdefault(rid, {"label": rid[:12], "kind": "unknown", "model_id": None})
    return out


def forecast_series(job_id: str, db: Session, run_ids: list[str] | None = None,
                    join: str = "latest") -> dict:
    """Every selected run's predictions and the realized actuals on ONE time
    axis, plus per-run error on the SAME rows — the chart's numbers, computed
    here and never re-derived from drawn points.

    join = "latest": one prediction per target_time per run, the freshest
           issue wins (the rule deliverable templates use).
    join = "lead:H": only records issued H steps ahead — one lead time.
    """
    recs = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id)).all()
    if not recs:
        raise ValueError("The forecast store holds no records for this job — "
                         "issue forecasts first.")
    available = sorted({r.run_id for r in recs})
    labels = _run_labels(job_id, available, db)
    chosen = [r for r in (run_ids or available) if r in available]
    if not chosen:
        raise ValueError(f"None of the requested runs has records here. Runs with "
                         f"records: {[r[:12] for r in available]}.")
    horizons = sorted({r.horizon_steps for r in recs})
    lead = None
    if join.startswith("lead:"):
        lead = int(join.split(":", 1)[1])
        if lead not in horizons:
            raise ValueError(f"No records at lead {lead}; leads present: {horizons}.")
    elif join != "latest":
        raise ValueError("join must be 'latest' or 'lead:<steps>'.")

    # per run: target_time -> record, under the join rule
    per_run: dict[str, dict] = {}
    for r in recs:
        if r.run_id not in chosen:
            continue
        if lead is not None and r.horizon_steps != lead:
            continue
        cur = per_run.setdefault(r.run_id, {}).get(r.target_time)
        if cur is None or r.issue_time > cur.issue_time:
            per_run[r.run_id][r.target_time] = r
    times = sorted({t for d in per_run.values() for t in d})
    if not times:
        raise ValueError("No records match that selection.")
    idx = {t: i for i, t in enumerate(times)}
    n = len(times)
    actual = [None] * n
    persistence = [None] * n
    pers_issue = [None] * n
    for d in per_run.values():
        for t, r in d.items():
            i = idx[t]
            if r.actual is not None:
                actual[i] = r.actual
            # persistence: the last observed value at the FRESHEST issue
            if r.persistence is not None and (pers_issue[i] is None or r.issue_time > pers_issue[i]):
                persistence[i] = r.persistence
                pers_issue[i] = r.issue_time

    # the rows every chosen run predicted AND that have an actual: the only
    # fair basis for "A vs B"
    common = [t for t in times if actual[idx[t]] is not None
              and all(t in per_run.get(rid, {}) for rid in chosen)]
    common_set = set(common)
    runs_out = []
    for k, rid in enumerate(chosen):
        d = per_run.get(rid, {})
        pred = [None] * n
        for t, r in d.items():
            pred[idx[t]] = r.predicted
        own = [(r.predicted, r.actual) for r in d.values() if r.actual is not None]
        errs_own = np.array([p - a for p, a in own]) if own else np.array([])
        errs_common = (np.array([d[t].predicted - actual[idx[t]] for t in common])
                       if common else np.array([]))
        runs_out.append({
            "run_id": rid, "label": labels[rid]["label"], "kind": labels[rid]["kind"],
            "model_id": labels[rid]["model_id"], "hue_index": k,
            "predicted": pred, "n_predicted": len(d), "n_reconciled": len(own),
            "mae_own": round(float(np.mean(np.abs(errs_own))), 6) if len(errs_own) else None,
            "mae_common": round(float(np.mean(np.abs(errs_common))), 6) if len(errs_common) else None,
            "rmse_common": (round(float(np.sqrt(np.mean(errs_common ** 2))), 6)
                            if len(errs_common) else None),
            "leads": sorted({r.horizon_steps for r in d.values()}),
        })
    pers_pairs = [(persistence[i], actual[i]) for i in range(n)
                  if persistence[i] is not None and actual[i] is not None
                  and times[i] in common_set]
    pers_mae = (round(float(np.mean([abs(p - a) for p, a in pers_pairs])), 6)
                if pers_pairs else None)
    target = next(iter(recs)).source_target
    return {
        "job_id": job_id, "target": target, "join": join,
        "t": [t.isoformat() for t in times],
        "actual": actual, "persistence": persistence,
        "runs": runs_out,
        "n_common": len(common), "persistence_mae_common": pers_mae,
        "available_runs": [{"run_id": r, "label": labels[r]["label"], "kind": labels[r]["kind"]}
                           for r in available],
        "available_leads": horizons,
        "note": ("mae_common is each run's error on the SAME rows — the target times "
                 "every selected run predicted and that have a realized actual — so "
                 "the comparison is like for like; mae_own is each run over all of "
                 "its own reconciled rows. join 'latest' = freshest issue per target "
                 "time; persistence = the last observed value at that freshest issue."),
    }


def forecast_series_html(job_id: str, db: Session, run_ids: list[str] | None = None,
                         join: str = "latest") -> tuple[bytes, str]:
    """The comparison chart as one self-contained .html file."""
    from app.services.plot_html_service import actual_vs_predicted_figure, standalone_html
    s = forecast_series(job_id, db, run_ids, join)
    series = [{"name": r["label"], "y": r["predicted"], "hue_index": r["hue_index"]}
              for r in s["runs"]]
    parts = []
    for r in s["runs"]:
        parts.append(f"{r['label']} MAE <b>{r['mae_common']}</b>" if r["mae_common"] is not None
                     else f"{r['label']} (no reconciled rows yet)")
    if s["persistence_mae_common"] is not None:
        parts.append(f"persistence {s['persistence_mae_common']}")
    headline = " · ".join(parts) + f" · on {s['n_common']} common rows"
    traces, layout = actual_vs_predicted_figure(
        s["t"], s["actual"], series, s["persistence"], s["target"], headline)
    manifest = {"job": job_id, "target": s["target"], "join rule": s["join"],
                "common rows": s["n_common"]}
    for r in s["runs"]:
        manifest[r["label"]] = {"run": r["run_id"], "MAE (common rows)": r["mae_common"],
                                "RMSE (common rows)": r["rmse_common"],
                                "MAE (own rows)": r["mae_own"],
                                "reconciled": r["n_reconciled"], "leads": r["leads"]}
    manifest["persistence MAE (common rows)"] = s["persistence_mae_common"]
    manifest["note"] = s["note"]
    html_bytes = standalone_html(
        f"Actual vs predicted · {s['target']}",
        f"Every issued forecast in the store against realized actuals · join: {s['join']}",
        traces, layout, manifest)
    return html_bytes, f"forecasts_{s['target']}_{job_id[:8]}.html"


# ── in-process scheduler ─────────────────────────────────────────────────────
_SCHEDULES: dict[str, dict] = {}
_LOCK = threading.Lock()

_SCHEDULER_NOTE = (
    "This scheduler lives with the server process — when the process stops, "
    "the loop stops (records already in the DB survive). For production "
    "cadence, point OS cron / Task Scheduler at POST "
    "/datasets/{job_id}/forecasts/issue instead."
)


def _tick(job_id: str) -> dict:
    """One scheduler beat: issue + reconcile in a fresh DB session."""
    from app.db.session import SessionLocal
    db = SessionLocal()
    try:
        entry = _SCHEDULES.get(job_id)
        if entry is None:
            return {}
        out = {"at": datetime.now(timezone.utc).isoformat()}
        try:
            rep = issue_forecasts(job_id, entry["run_ids"], db)
            out["issued"] = len(rep["issued"])
            out["skipped"] = len(rep["skipped"])
        except Exception as e:  # noqa: BLE001 - a bad tick must not kill the loop
            out["error"] = f"issue: {e}"
        try:
            rec = reconcile_forecasts(job_id, db)
            out["reconciled"] = rec["reconciled_now"]
        except Exception as e:  # noqa: BLE001
            out.setdefault("error", "")
            out["error"] = (out.get("error") or "") + f" reconcile: {e}"
        entry["last_tick"] = out
        entry["ticks"] = entry.get("ticks", 0) + 1
        return out
    finally:
        db.close()


def _loop(job_id: str) -> None:
    entry = _SCHEDULES.get(job_id)
    if entry is None or entry.get("stop"):
        return
    _tick(job_id)
    entry = _SCHEDULES.get(job_id)
    if entry is None or entry.get("stop"):
        return
    t = threading.Timer(entry["interval_minutes"] * 60.0, _loop, args=(job_id,))
    t.daemon = True
    entry["timer"] = t
    t.start()


def start_schedule(job_id: str, run_ids: list[str], interval_minutes: float,
                   db: Session) -> dict:
    """Start (or replace) the job's schedule; the first tick runs immediately."""
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be ≥ 1.")
    for rid in run_ids:
        _forecast_art(rid, job_id, db)     # validate up front, loudly
    with _LOCK:
        stop_schedule(job_id)
        _SCHEDULES[job_id] = {"run_ids": list(run_ids),
                              "interval_minutes": float(interval_minutes),
                              "started_at": datetime.now(timezone.utc).isoformat(),
                              "ticks": 0, "stop": False}
    _loop(job_id)
    return schedule_status(job_id)


def stop_schedule(job_id: str) -> dict:
    entry = _SCHEDULES.pop(job_id, None)
    if entry is None:
        return {"job_id": job_id, "running": False}
    entry["stop"] = True
    timer = entry.get("timer")
    if timer is not None:
        timer.cancel()
    return {"job_id": job_id, "running": False, "stopped": True}


def schedule_status(job_id: str) -> dict:
    entry = _SCHEDULES.get(job_id)
    if entry is None:
        return {"job_id": job_id, "running": False, "note": _SCHEDULER_NOTE}
    return {"job_id": job_id, "running": True,
            "run_ids": entry["run_ids"],
            "interval_minutes": entry["interval_minutes"],
            "started_at": entry["started_at"],
            "ticks": entry.get("ticks", 0),
            "last_tick": entry.get("last_tick"),
            "note": _SCHEDULER_NOTE}
