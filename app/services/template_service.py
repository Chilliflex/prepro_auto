"""
Deliverable templates: the dataset (and the forecast store) in the exact
shape an offtaker/SLDC/report expects — columns picked, renamed, aggregated,
scaled — with every column's recipe disclosed in a manifest that travels
WITH the file (CSV comment header; JSON meta object).

Honesty rules:
  * The template records EXPLICIT per-column arithmetic (aggregation method,
    scale factor + the user's stated reason). The tool never guesses whether
    a column is power or energy — the user says what to do, the manifest
    repeats it, the reader can check it.
  * A column sourced from the forecast store is ALWAYS marked PREDICTED in
    the manifest, with the run id and the join rule (latest issue per
    target time). No template can make a forecast masquerade as measurement.
  * The 96-block column (India scheduling: block 1 = 00:00–00:15) is only
    offered when the output step really is 15 minutes.

Presets are STARTING POINTS generated from the job's actual columns — they
are ordinary templates the moment they're saved, fully editable.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.forecast import ForecastRecord
from app.models.ml_run import MLRun
from app.services.versioning_service import load_active_dataframe

log = get_logger(__name__)

_AGGS = {"mean", "sum", "first", "last", "min", "max"}
_FREQS = {"raw": None, "15min": "15min", "hourly": "h", "daily": "D"}


def _ts_job(job_id: str, db: Session) -> PipelineJob:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError("Deliverable templates apply to time-series jobs "
                         "only (they are built on the time axis).")
    return job


def _resolve_forecast_run(job_id: str, ref: str, db: Session) -> str:
    """'forecast:<run_id>' or 'forecast:latest' → a run id with records."""
    want = ref.split(":", 1)[1]
    with_records = [r[0] for r in db.execute(
        select(ForecastRecord.run_id).where(ForecastRecord.job_id == job_id)
        .distinct()).all()]
    if not with_records:
        raise ValueError(
            "The forecast store holds no records for this job — issue "
            "forecasts first (POST .../forecasts/issue).")
    if want == "latest":
        # Trained runs and zero-shot (TimesFM) runs both issue into the same
        # store; "latest" is the most recently CREATED run of either kind.
        from app.models.foundation_run import FoundationRun
        rows = db.scalars(select(MLRun).where(
            MLRun.run_id.in_(with_records))).all()
        rows += db.scalars(select(FoundationRun).where(
            FoundationRun.run_id.in_(with_records))).all()
        rows.sort(key=lambda r: r.created_at or datetime.min.replace(tzinfo=timezone.utc),
                  reverse=True)
        return rows[0].run_id if rows else with_records[-1]
    if want not in with_records:
        raise ValueError(
            f"Run '{want}' has no forecast records for this job. Runs with "
            f"records: {[r[:8] for r in with_records]}.")
    return want


def validate_template(job: PipelineJob, spec: dict, db: Session) -> dict:
    """Normalise + validate a template spec against the CURRENT dataset."""
    df = load_active_dataframe(job, db)
    meta = job.ts_meta or {}
    tcol_default = meta.get("time_column")

    time_spec = dict(spec.get("time") or {})
    tcol = time_spec.get("source") or tcol_default
    if not tcol or tcol not in df.columns:
        raise ValueError(
            f"time.source '{tcol}' is not a column of the current dataset "
            f"(the Time Index stage's column is '{tcol_default}').")
    if not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError(f"time.source '{tcol}' is not datetime — execute "
                         f"the Time Index stage first.")
    time_spec["source"] = tcol
    time_spec.setdefault("as", "date")
    off = float(time_spec.get("tz_offset_hours") or 0.0)
    if not -14 <= off <= 14:
        raise ValueError("time.tz_offset_hours must be within ±14.")
    time_spec["tz_offset_hours"] = off

    agg = (spec.get("aggregation") or "raw").lower()
    if agg not in _FREQS:
        raise ValueError(f"aggregation must be one of {sorted(_FREQS)}.")

    cols = spec.get("columns") or []
    if not cols:
        raise ValueError("columns must list at least one output column.")
    out_names = {time_spec["as"]}
    norm_cols = []
    for i, c in enumerate(cols):
        src = str(c.get("source") or "").strip()
        if not src:
            raise ValueError(f"columns[{i}] needs a source.")
        as_name = str(c.get("as") or src.split(":")[-1]).strip()
        if not as_name or as_name in out_names:
            raise ValueError(f"columns[{i}]: output name '{as_name}' is "
                             f"empty or duplicated.")
        out_names.add(as_name)
        method = (c.get("agg") or "mean").lower()
        if method not in _AGGS:
            raise ValueError(f"columns[{i}]: agg must be one of {sorted(_AGGS)}.")
        scale = c.get("scale")
        if scale is not None:
            scale = float(scale)
            if not np.isfinite(scale) or scale == 0:
                raise ValueError(f"columns[{i}]: scale must be finite and "
                                 f"non-zero.")
        entry = {"source": src, "as": as_name, "agg": method}
        if scale is not None:
            entry["scale"] = scale
            entry["scale_note"] = str(c.get("scale_note") or "")
        if src.startswith("forecast:"):
            entry["run_id"] = _resolve_forecast_run(job.id, src, db)
        elif src not in df.columns:
            raise ValueError(f"columns[{i}]: '{src}' is not a column of the "
                             f"current dataset.")
        norm_cols.append(entry)

    block = spec.get("block_column")
    if block:
        freq = meta.get("freq_seconds")
        out_is_15min = agg == "15min" or (agg == "raw" and freq == 900.0)
        if not out_is_15min:
            raise ValueError(
                "block_column (96 blocks/day, block 1 = 00:00–00:15) only "
                "makes sense when the OUTPUT step is 15 minutes — use "
                "aggregation='15min', or raw on a 15-minute series.")
        block = {"as": str(block.get("as") or "block")}
        if block["as"] in out_names:
            raise ValueError(f"block_column name '{block['as']}' collides.")

    return {"name": str(spec.get("name") or "template"),
            "time": time_spec, "aggregation": agg,
            "columns": norm_cols,
            **({"block_column": block} if block else {})}


def save_template(job_id: str, spec: dict, db: Session) -> dict:
    job = _ts_job(job_id, db)
    tpl = validate_template(job, spec, db)
    meta = dict(job.ts_meta or {})
    templates = dict(meta.get("templates") or {})
    templates[tpl["name"]] = tpl
    meta["templates"] = templates
    job.ts_meta = meta
    flag_modified(job, "ts_meta")
    db.commit()
    log.info(f"Template '{tpl['name']}' saved for {job_id[:8]} "
             f"({len(tpl['columns'])} column(s), {tpl['aggregation']}).")
    return tpl


def list_templates(job_id: str, db: Session) -> dict:
    job = _ts_job(job_id, db)
    return {"job_id": job_id,
            "templates": (job.ts_meta or {}).get("templates") or {}}


def _forecast_column(job_id: str, run_id: str, db: Session) -> tuple[pd.Series, dict]:
    """Predictions per target_time — the LATEST issue wins (the freshest
    forecast for each moment), and the rule is disclosed in the manifest."""
    recs = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id,
        ForecastRecord.run_id == run_id)).all()
    best: dict = {}
    for r in recs:
        cur = best.get(r.target_time)
        if cur is None or r.issue_time > cur.issue_time:
            best[r.target_time] = r
    ser = pd.Series({pd.Timestamp(t): r.predicted for t, r in best.items()})
    info = {"run_id": run_id, "n_predictions": len(ser),
            "model_id": recs[0].model_id if recs else None,
            "horizons": sorted({r.horizon_steps for r in recs}),
            "join_rule": "latest issue_time per target_time"}
    return ser, info


def render_template(job_id: str, name_or_spec, db: Session,
                    preview_rows: int | None = None) -> dict:
    """Build the deliverable. Returns {frame, manifest, csv_bytes?}."""
    job = _ts_job(job_id, db)
    if isinstance(name_or_spec, str):
        templates = (job.ts_meta or {}).get("templates") or {}
        if name_or_spec not in templates:
            raise KeyError(f"No template named '{name_or_spec}' "
                           f"(saved: {sorted(templates)}).")
        tpl = templates[name_or_spec]
        # Re-validate against the CURRENT data — columns may have changed.
        tpl = validate_template(job, tpl, db)
    else:
        tpl = validate_template(job, name_or_spec, db)

    df = load_active_dataframe(job, db)
    tcol = tpl["time"]["source"]
    t = pd.to_datetime(df[tcol])
    if getattr(t.dtype, "tz", None) is not None:
        t = t.dt.tz_localize(None)

    # 1 · actual columns join FIRST, index-aligned to the dataset.
    work = pd.DataFrame({"__t": t})
    manifest_cols = []
    for c in tpl["columns"]:
        if not c["source"].startswith("forecast:"):
            work[f"__c_{c['as']}"] = df[c["source"]]
            manifest_cols.append({
                "column": c["as"], "kind": "actual",
                "recipe": f"from '{c['source']}'" + _agg_scale_text(tpl, c),
            })

    # 2 · a schedule file's whole point is rows for the FUTURE: forecast-store
    # target_times beyond the dataset are appended (actual columns NaN there
    # by construction of the concat), and the manifest counts them.
    forecast_series: dict = {}
    future_times: set = set()
    for c in tpl["columns"]:
        if c["source"].startswith("forecast:"):
            ser, info = _forecast_column(job.id, c["run_id"], db)
            forecast_series[c["as"]] = (ser, info)
            future_times |= set(ser.index) - set(t)
    n_future = len(future_times)
    if n_future:
        work = pd.concat(
            [work, pd.DataFrame({"__t": sorted(future_times)})],
            ignore_index=True)
    work = work.sort_values("__t", kind="stable").reset_index(drop=True)

    # 3 · forecast columns map onto the full (possibly extended) time vector.
    for c in tpl["columns"]:
        if c["source"].startswith("forecast:"):
            ser, info = forecast_series[c["as"]]
            work[f"__c_{c['as']}"] = work["__t"].map(ser)
            n_match = int(work[f"__c_{c['as']}"].notna().sum())
            manifest_cols.append({
                "column": c["as"], "kind": "PREDICTED",
                "recipe": (f"forecast store run {c['run_id'][:8]} "
                           f"(model {info['model_id']}, horizon(s) "
                           f"{info['horizons']}; {info['join_rule']}); "
                           f"{n_match} of {len(work)} rows carry a prediction"
                           + _agg_scale_text(tpl, c)),
            })
    # Manifest order follows the template's column order.
    order = {c["as"]: i for i, c in enumerate(tpl["columns"])}
    manifest_cols.sort(key=lambda mc: order[mc["column"]])

    # ── aggregate ───────────────────────────────────────────────────────────
    agg = tpl["aggregation"]
    if _FREQS[agg] is not None:
        grouped = work.groupby(pd.Grouper(key="__t", freq=_FREQS[agg]))
        parts = {}
        for c in tpl["columns"]:
            internal = f"__c_{c['as']}"
            parts[internal] = getattr(grouped[internal], c["agg"])()
        out = pd.DataFrame(parts).reset_index()
        # Empty buckets (grid gaps) stay as NaN rows only if they existed in
        # the grouper span; drop all-NaN rows — absent time is not a value.
        data_cols = [f"__c_{c['as']}" for c in tpl["columns"]]
        out = out[~out[data_cols].isna().all(axis=1)].reset_index(drop=True)
    else:
        out = work.rename(columns={"__t": "__t"})

    # ── scale, rename, time shift, block ────────────────────────────────────
    for c in tpl["columns"]:
        internal = f"__c_{c['as']}"
        if c.get("scale") is not None:
            out[internal] = pd.to_numeric(out[internal], errors="coerce") * c["scale"]
        out = out.rename(columns={internal: c["as"]})

    off = tpl["time"]["tz_offset_hours"]
    tvals = out["__t"] + pd.Timedelta(hours=off) if off else out["__t"]
    out = out.rename(columns={"__t": tpl["time"]["as"]})
    out[tpl["time"]["as"]] = tvals

    if tpl.get("block_column"):
        bt = tvals.dt
        out[tpl["block_column"]["as"]] = bt.hour * 4 + bt.minute // 15 + 1
        cols_order = [tpl["time"]["as"], tpl["block_column"]["as"]] + \
                     [c["as"] for c in tpl["columns"]]
    else:
        cols_order = [tpl["time"]["as"]] + [c["as"] for c in tpl["columns"]]
    out = out[cols_order]

    manifest = {
        "template": tpl["name"],
        "job_id": job.id,
        "rendered_at": datetime.now(timezone.utc).isoformat(),
        "aggregation": agg,
        "rows": int(len(out)),
        "time": {"column": tpl["time"]["as"],
                 "source": tcol,
                 "tz_offset_hours": off,
                 "note": (f"timestamps shifted by {off:+g} h from the "
                          f"dataset clock" if off else
                          "timestamps on the dataset clock")},
        "columns": manifest_cols,
        **({"future_rows": {
                "n": n_future,
                "note": (f"{n_future} row(s) appended for forecast target "
                         f"times beyond the dataset — actual columns are "
                         f"empty there; only predictions exist for the "
                         f"future")}}
           if n_future else {}),
        **({"block_column": {"column": tpl["block_column"]["as"],
                             "note": "96 blocks/day; block 1 = 00:00–00:15"}}
           if tpl.get("block_column") else {}),
        "provenance_note": ("columns marked PREDICTED come from the forecast "
                            "store and are model output, not measurement — "
                            "this marking cannot be turned off"),
    }

    result: dict = {"frame": out if preview_rows is None else out.head(preview_rows),
                    "manifest": manifest}
    if preview_rows is None:
        header = ["# PrePro Auto deliverable — template "
                  f"'{tpl['name']}' · job {job.id[:8]} · "
                  f"{manifest['rendered_at']}",
                  f"# aggregation: {agg} · {manifest['time']['note']}"]
        for mc in manifest_cols:
            header.append(f"# column {mc['column']}: {mc['kind']} — {mc['recipe']}")
        if manifest.get("future_rows"):
            header.append("# " + manifest["future_rows"]["note"])
        header.append("# " + manifest["provenance_note"])
        buf = io.StringIO()
        buf.write("\n".join(header) + "\n")
        out.to_csv(buf, index=False)
        result["csv_bytes"] = buf.getvalue().encode("utf-8")
    return result


def _agg_scale_text(tpl: dict, c: dict) -> str:
    bits = []
    if _FREQS[tpl["aggregation"]] is not None:
        bits.append(f"{c['agg']} per {tpl['aggregation']} bucket")
    if c.get("scale") is not None:
        bits.append(f"× {c['scale']:g}"
                    + (f" ({c['scale_note']})" if c.get("scale_note") else ""))
    return ("; " + ", ".join(bits)) if bits else ""


def preset_templates(job_id: str, db: Session) -> dict:
    """Starting-point specs generated from THIS job's columns — edit and save."""
    job = _ts_job(job_id, db)
    df = load_active_dataframe(job, db)
    meta = job.ts_meta or {}
    tcol = meta.get("time_column")
    if not tcol or tcol not in df.columns:
        raise ValueError("Run and execute the Time Index stage first.")
    num_cols = [str(c) for c in df.columns
                if c != tcol and "__was_" not in str(c) and "__fc_" not in str(c)
                and pd.api.types.is_numeric_dtype(df[c])][:6]
    base_cols = [{"source": c, "as": c, "agg": "mean"} for c in num_cols]

    has_forecasts = db.scalars(select(ForecastRecord).where(
        ForecastRecord.job_id == job_id)).first() is not None
    fc_col = ([{"source": "forecast:latest", "as": "predicted", "agg": "mean"}]
              if has_forecasts else [])

    presets = {
        "raw": {"name": "raw", "aggregation": "raw",
                "time": {"source": tcol, "as": "date"},
                "columns": base_cols + fc_col},
        "hourly": {"name": "hourly", "aggregation": "hourly",
                   "time": {"source": tcol, "as": "date"},
                   "columns": base_cols + fc_col},
        "daily": {"name": "daily", "aggregation": "daily",
                  "time": {"source": tcol, "as": "date"},
                  "columns": base_cols + fc_col},
    }
    if meta.get("freq_seconds") == 900.0:
        presets["india_96_block"] = {
            "name": "india_96_block", "aggregation": "raw",
            "time": {"source": tcol, "as": "date"},
            "block_column": {"as": "block"},
            "columns": base_cols + fc_col,
        }
    return {"job_id": job_id, "presets": presets,
            "note": ("starting points generated from this job's columns — "
                     "rename/scale/trim, then save; the forecast column "
                     "appears only when the store holds records")}
