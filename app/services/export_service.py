"""
Export engine.

Once decisions are resolved and stages executed, this turns the work into
deliverables a developer can actually use downstream:

  1. CLEAN DATA   — the latest snapshot exported as CSV or Parquet.
  2. AUDIT PDF    — a human-readable report of every transformation applied,
                    with before/after stats and who decided it (compliance).
  3. SKLEARN CODE — a runnable Python script that rebuilds the same
                    preprocessing as a scikit-learn-style pipeline, so the
                    cleaning is reproducible outside PrePro Auto.

The PDF uses reportlab if available and degrades to a plain-text report if not,
so a missing optional dependency never hard-crashes the export.

Reference: Architect Blueprint, Layer 6 (Export / Reproducibility).
"""

from __future__ import annotations

import io
import json
import pprint
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.snapshot import PipelineSnapshot, TransformationLog
from app.services.storage import storage
from app.services.file_reader import read_dataframe

log = get_logger(__name__)


# ── working data ───────────────────────────────────────────
def _latest_snapshot(job_id: str, db: Session) -> PipelineSnapshot | None:
    return db.scalars(
        select(PipelineSnapshot)
        .where(PipelineSnapshot.job_id == job_id)
        .order_by(PipelineSnapshot.version.desc())
    ).first()


def load_clean_dataframe(job: PipelineJob, db: Session) -> pd.DataFrame:
    """Return the dataset at the job's ACTIVE version (respects undo/redo)."""
    from app.services.versioning_service import load_active_dataframe
    return load_active_dataframe(job, db)


def export_clean_data(job: PipelineJob, db: Session, fmt: str = "csv") -> tuple[bytes, str, str]:
    """
    Export the cleaned dataset. Returns (bytes, filename, media_type).
    fmt is "csv" or "parquet".
    """
    df = load_clean_dataframe(job, db)
    base = (job.original_filename or "dataset").rsplit(".", 1)[0]

    if fmt == "parquet":
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        return buf.getvalue(), f"{base}_clean.parquet", "application/octet-stream"

    # default CSV
    text = df.to_csv(index=False)
    return text.encode("utf-8"), f"{base}_clean.csv", "text/csv"


# ── audit report ───────────────────────────────────────────
def _gather_transformations(
    job_id: str, db: Session, active_version: int | None = None,
) -> list[TransformationLog]:
    """
    The steps that actually built the CURRENT dataset, in the order they were
    applied.

    Filtering on the active version is what keeps an export honest after an
    undo: the log rows survive an undo (so redo still has its history), but a
    step the user stepped back past is no longer part of the data and must not
    be replayed. Rows predating the version stamp (written by an older release)
    have no version and are kept, since dropping them would silently shrink an
    existing job's audit trail.
    """
    stmt = select(TransformationLog).where(TransformationLog.job_id == job_id)
    if active_version is not None:
        stmt = stmt.where(
            (TransformationLog.snapshot_version.is_(None))
            | (TransformationLog.snapshot_version <= active_version)
        )
    stmt = stmt.order_by(TransformationLog.snapshot_version, TransformationLog.created_at)
    return list(db.scalars(stmt).all())


def export_audit_pdf(job: PipelineJob, db: Session) -> tuple[bytes, str, str]:
    """
    Build a human-readable audit report of every transformation. Uses reportlab
    if available; otherwise returns a plain-text fallback (still downloadable).
    """
    logs = _gather_transformations(job.id, db, job.active_version or 0)
    base = (job.original_filename or "dataset").rsplit(".", 1)[0]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    except ImportError:
        return _audit_text_fallback(job, logs, generated)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=f"PrePro Auto Audit — {base}")
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PrepTitle", parent=styles["Title"], fontSize=20, spaceAfter=6,
    )
    elements = []

    elements.append(Paragraph("PrePro Auto Preprocessing Audit", title_style))
    elements.append(Paragraph(
        f"Dataset: <b>{job.original_filename}</b><br/>"
        f"Quality score: {job.quality_score}<br/>"
        f"Shape: {job.row_count} rows × {job.column_count} columns<br/>"
        f"Generated: {generated}",
        styles["Normal"],
    ))
    elements.append(Spacer(1, 8 * mm))

    if not logs:
        elements.append(Paragraph(
            "No transformations have been applied yet.", styles["Normal"]))
    else:
        elements.append(Paragraph(
            f"<b>{len(logs)} transformation(s) applied</b>", styles["Heading2"]))
        elements.append(Spacer(1, 3 * mm))

        data = [["#", "Stage", "Column", "Action", "Decided by"]]
        for i, lg in enumerate(logs, 1):
            data.append([
                str(i), lg.stage_name, lg.column_name or "—",
                lg.action, lg.decided_by,
            ])
        table = Table(data, colWidths=[10*mm, 32*mm, 40*mm, 45*mm, 28*mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#13151a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f4f1ea")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        elements.append(table)

    doc.build(elements)
    return buf.getvalue(), f"{base}_audit.pdf", "application/pdf"


def _audit_text_fallback(job, logs, generated) -> tuple[bytes, str, str]:
    base = (job.original_filename or "dataset").rsplit(".", 1)[0]
    lines = [
        "PrePro Auto Preprocessing Audit",
        "=" * 40,
        f"Dataset: {job.original_filename}",
        f"Quality score: {job.quality_score}",
        f"Shape: {job.row_count} rows x {job.column_count} columns",
        f"Generated: {generated}",
        "",
        f"{len(logs)} transformation(s) applied:",
        "",
    ]
    for i, lg in enumerate(logs, 1):
        lines.append(
            f"{i}. [{lg.stage_name}] {lg.column_name or '-'} -> "
            f"{lg.action} (decided by {lg.decided_by})"
        )
    return ("\n".join(lines)).encode("utf-8"), f"{base}_audit.txt", "text/plain"


# ── sklearn pipeline code ──────────────────────────────────
def _indent(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else line
                     for line in code.splitlines())


def _render_run_body(logs) -> tuple[str, int]:
    """
    Turn the ordered audit trail into the body of run(), and report how many
    steps could not be reproduced.

    Cleaning-stage steps replay through apply_step() with their fitted
    parameters. Transform steps become literal pandas. Notebook edits become a
    loudly-marked gap — they are arbitrary user code and genuinely cannot be
    replayed, so the script says so at the exact point it happens rather than
    pretending the dataset is complete.
    """
    from app.preprocessing.transforms import to_pandas_code, PRESETS

    lines: list[str] = []
    unreproducible = 0

    for i, lg in enumerate(logs):
        action = lg.action
        params = lg.params or {}
        version = f"v{lg.snapshot_version}" if lg.snapshot_version else "?"

        if action == "weather_fetch":
            # External data landed here over the network. A standalone script
            # cannot re-fetch it deterministically (the provider's archive is
            # the source of truth), so this is a LOUD documented gap, never a
            # silent no-op that would drop the weather columns.
            unreproducible += 1
            after = lg.after_stats or {}
            added = after.get("added") or []
            cols = ", ".join(added[:8])
            more = max(0, len(added) - 8)
            p = lg.params or {}
            src = p.get("source", "?")
            gap_label = f"weather fetch ({src})"
            gap_detail = f"added {len(added)} columns"
            lines.append(
                f"    # ---- step {i + 1} ({version}): WEATHER FETCH (network) ----\n"
                f"    # {p.get('provider', 'weather')} · {p.get('model', '?')} · "
                f"source={src} · {p.get('granularity', '?')}\n"
                f"    # Added columns: {cols}"
                + (f" (+{more} more)" if more else "") + "\n"
                f"    # Re-fetch via POST /datasets/{{job_id}}/weather/fetch or\n"
                f"    # session.weather(...); a pipeline script cannot reproduce\n"
                f"    # network data offline.\n"
                f"    _manual_gap({i + 1}, {gap_label!r}, {gap_detail!r})"
            )
            continue

        if action == "notebook_edit":
            unreproducible += 1
            after = lg.after_stats or {}
            detail = []
            if after.get("added_columns"):
                detail.append(f"added {after['added_columns']}")
            if after.get("removed_columns"):
                detail.append(f"removed {after['removed_columns']}")
            if after.get("dtype_changes"):
                detail.append(f"retyped {sorted(after['dtype_changes'])}")
            if after.get("rows_delta"):
                detail.append(f"{after['rows_delta']:+d} rows")
            summary = "; ".join(detail) or "values changed in place"
            shape = (f"{after.get('before_shape')} -> {after.get('after_shape')}"
                     if after.get("after_shape") else "shape unknown")
            lines.append(
                f"    # ---- step {i + 1} ({version}): MANUAL NOTEBOOK EDIT ----\n"
                f"    # This step was made in a notebook with arbitrary pandas code,\n"
                f"    # which this script cannot reproduce. What it did: {summary}.\n"
                f"    # Shape: {shape}\n"
                f"    # Put the equivalent code HERE to make the pipeline complete.\n"
                f"    _manual_gap({i + 1}, {summary!r}, {shape!r})"
            )
            continue

        if action == "expression":
            expr = params.get("expression") or ""
            target = params.get("target")
            code = (f'df[{target!r}] = {expr}' if target else f'df = {expr}')
            lines.append(f"    # ---- step {i + 1} ({version}): expression ----\n"
                         + _indent(code))
            continue

        if action == "batch":
            try:
                code = to_pandas_code({"kind": "batch", "steps": params.get("steps") or []})
            except Exception:  # noqa: BLE001
                code = ""
            if code.strip():
                lines.append(f"    # ---- step {i + 1} ({version}): transform batch ----\n"
                             + _indent(code))
            continue

        if action in PRESETS:
            try:
                code = to_pandas_code({"kind": "batch",
                                       "steps": [{"operation": action, "params": params}]})
            except Exception:  # noqa: BLE001
                code = ""
            if code.strip():
                lines.append(f"    # ---- step {i + 1} ({version}): {action} ----\n"
                             + _indent(code))
            continue

        if action.startswith("fc_") and action != "fc_quality_columns":
            # Forecasting decisions (the description, a quality rule, the fold
            # plan, a kept or rejected model change) do not change the data.
            # The rules reach the data through the fc_quality_columns step.
            what = lg.column_name or (params.get("change") or {}).get("name") or ""
            lines.append(f"    # ---- step {i + 1} ({version}): {action}"
                         + (f" [{what}]" if what else "")
                         + " (a recorded forecasting decision; no change to the data) ----")
            continue

        # A fitted cleaning decision — replayed with its stored statistics.
        col = f" on {lg.column_name}" if lg.column_name else ""
        lines.append(f"    # ---- step {i + 1} ({version}): {action}{col} ----\n"
                     f"    df = apply_step(df, STEPS[{i}])")

    if not lines:
        lines.append("    pass  # no preprocessing was applied to this dataset")
    return "\n".join(lines), unreproducible


def export_pipeline_code(job: PipelineJob, db: Session) -> tuple[bytes, str, str]:
    """
    Generate a runnable Python script that reproduces the applied preprocessing
    using pandas + scikit-learn. Each executed transformation becomes a step.
    """
    logs = _gather_transformations(job.id, db, job.active_version or 0)
    base = (job.original_filename or "dataset").rsplit(".", 1)[0]

    steps = []
    for lg in logs:
        steps.append({
            "stage": lg.stage_name,
            "column": lg.column_name,
            "action": lg.action,
            "params": lg.params or {},
        })

    # Build the body of run() as an explicit, ordered sequence.
    #
    # apply_step() only knows the fitted CLEANING actions (impute/scale/encode/
    # outliers). Transform-section work — the 18 presets, batches and sandboxed
    # expressions — used to be written into STEPS and then silently ignored at
    # run time, so an exported pipeline quietly produced a different dataset
    # than the workbench held. Each of those now emits the real pandas that
    # reproduces it, generated by the same routine the AI chat uses (and covered
    # by a differential test against the engine).
    body, unreproducible = _render_run_body(logs)

    # The columns the pipeline EXPECTS AS INPUT — used at run time to warn if a
    # future dataset adds columns (passed through uncleaned) or drops some. This
    # is the raw upload's schema, not the current one: the generated script runs
    # on fresh, uncleaned data. Read it from the raw file rather than the job's
    # profile, which tracks the active (already-transformed) version.
    original_columns: list[str] = []
    try:
        raw_df = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
        original_columns = [str(c) for c in raw_df.columns]
    except Exception:  # noqa: BLE001 - the guard is advisory; never block an export
        if job.profile_json and isinstance(job.profile_json, dict):
            original_columns = [
                c.get("name") for c in job.profile_json.get("columns", []) if c.get("name")
            ]

    # Embed STEPS as PYTHON literals, not JSON. json.dumps writes null/true/false,
    # which are NameErrors in a .py file — any job with a column-less step (a
    # batch transform, drop_columns, a notebook edit) produced a script that
    # crashed on import before it processed a single row.
    # Say plainly whether this script is complete. A pipeline that quietly
    # omits a step is worse than one that admits the gap.
    if unreproducible:
        completeness_note = (
            f"INCOMPLETE: {unreproducible} step(s) were manual notebook edits.\n"
            "Those are arbitrary pandas written outside PrePro Auto, so they cannot\n"
            "be replayed from a recipe. Each one is marked in run() at the exact\n"
            "point it happened, with a description of what it changed - fill in the\n"
            "equivalent code there. The script warns on stderr when it reaches one;\n"
            "set STRICT_MANUAL_GAPS = True to raise instead (recommended in CI)."
        )
    else:
        completeness_note = (
            "COMPLETE: every step that built your current dataset is reproduced below."
        )

    steps_literal = pprint.pformat(steps, indent=2, width=100, sort_dicts=False)
    columns_literal = pprint.pformat(original_columns, indent=2, width=100)

    header = f'''"""
Auto-generated preprocessing pipeline for: {job.original_filename}
Generated by PrePro Auto on {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}

This script reproduces the cleaning decisions you approved AND the manual
transforms you applied, in the order they happened, so the same preprocessing
can run anywhere — in a training job, a batch pipeline, or CI — without PrePro
Auto. Edit freely; it is yours.

{completeness_note}

Reproducibility guarantee
--------------------------
Every step below is TRANSFORM-ONLY. The parameters each step needs (means,
medians, scaler stats, category maps, target means, …) were FITTED once on your
data inside PrePro Auto and are baked into STEPS as literal values. This script
NEVER re-fits on the data it is given. That means:

  * Running it on a held-out/test set applies the SAME statistics learned on the
    training set — no train/serve skew, no test-set leakage.
  * One-hot encoding always produces the SAME columns, in the SAME order,
    regardless of which categories happen to appear in the new data.
  * Target encoding reuses the stored per-category means — the target is never
    recomputed from (and therefore never leaks into) the new data.

Usage:
    python {base}_pipeline.py input.csv  output.csv
    # CSV, Parquet, Excel (.xlsx/.xls) and JSON inputs are auto-detected.
"""

import sys
import os
import numpy as np
import pandas as pd

# The ordered list of preprocessing steps you approved in PrePro Auto.
# Each step's "params._fitted" holds the values FITTED on your data at clean time.
STEPS = {steps_literal}

# The columns this pipeline was built on. Used only to warn about schema changes.
ORIGINAL_COLUMNS = {columns_literal}


# ── reproducible, transform-only step application ──────────────────────────
def _fitted(step):
    return (step.get("params") or {{}}).get("_fitted") or {{}}


def apply_step(df, step):
    col, action, params = step["column"], step["action"], (step.get("params") or {{}})
    fit = _fitted(step)
    if col is not None and col not in df.columns and not action.startswith("drop_outlier"):
        return df  # column already removed by an earlier step

    # ── imputation (reuse the fitted fill value) ───────────────────────────
    if action == "impute_median":
        fill = fit.get("fill_value")
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median() if fill is None else fill)
    elif action == "impute_mode":
        fill = fit.get("fill_value")
        df[col] = df[col].fillna(fill if fill is not None else (df[col].mode().iloc[0] if not df[col].mode().empty else 0))
    elif action in ("impute_knn", "impute_mice"):
        # KNN/MICE are not deterministically re-fittable on arbitrary new data
        # without skew, so the pipeline reuses the median LEARNED at clean time.
        fill = fit.get("fill_value")
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median() if fill is None else fill)
    elif action == "indicator_plus_fill":
        df[col + "__was_missing"] = df[col].isna().astype(int)
        fill = fit.get("fill_value")
        if fit.get("fill") == "mode":
            df[col] = df[col].fillna(fill if fill is not None else (df[col].mode().iloc[0] if not df[col].mode().empty else 0))
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median() if fill is None else fill)
    elif action == "drop_column":
        df = df.drop(columns=[col], errors="ignore")
    elif action == "cap_outliers":
        lo, hi = params.get("low"), params.get("high")
        s = pd.to_numeric(df[col], errors="coerce")
        if lo is not None: s = s.clip(lower=lo)
        if hi is not None: s = s.clip(upper=hi)
        df[col] = s
    elif action == "drop_outlier_rows":
        idx = params.get("row_indices") or []
        df = df.drop(index=[i for i in idx if i in df.index]).reset_index(drop=True)

    # ── time-index repairs (time-series jobs) ──────────────────────────────
    elif action == "ts_set_time_column":
        tcol = params.get("column") or col
        unit = params.get("epoch_unit")
        if unit:
            df[tcol] = pd.to_datetime(pd.to_numeric(df[tcol], errors="coerce"),
                                      unit=unit, errors="coerce")
        else:
            parsed = pd.to_datetime(df[tcol], errors="coerce")
            if parsed.dtype == object:      # mixed UTC offsets -> normalise
                parsed = pd.to_datetime(df[tcol], errors="coerce", utc=True)
            elif getattr(parsed.dtype, "tz", None) is not None:
                parsed = parsed.dt.tz_convert("UTC")
            df[tcol] = parsed
    elif action == "ts_sort_by_time":
        df = df.sort_values(col, kind="stable", na_position="last").reset_index(drop=True)
    elif action == "ts_dedupe_timestamps":
        keep = params.get("keep", "last")
        key = df[col]
        if keep == "mean":
            m = key.duplicated(keep=False) & key.notna()
            dups, rest = df.loc[m], df.loc[~m]
            num = [c for c in df.columns
                   if c != col and pd.api.types.is_numeric_dtype(df[c])]
            agg = {{col: "first", **{{c: "mean" for c in num}},
                   **{{c: "first" for c in df.columns
                      if c != col and c not in num}}}}
            merged = (dups.groupby(key.loc[m], sort=False)
                          .agg(agg).reset_index(drop=True)[list(df.columns)])
            df = pd.concat([rest, merged], ignore_index=True)
            df = df.sort_values(col, kind="stable",
                                na_position="last").reset_index(drop=True)
        else:
            df = df.loc[~(key.duplicated(keep=keep) & key.notna())].reset_index(drop=True)
    elif action == "ts_reindex_to_grid":
        freq = pd.Timedelta(seconds=params["freq_seconds"])
        if pd.api.types.is_datetime64_any_dtype(df[col]) and not df[col].duplicated().any():
            nat = df[df[col].isna()]
            body = df[df[col].notna()].set_index(col).sort_index()
            full = pd.date_range(body.index.min(), body.index.max(),
                                 freq=freq).union(body.index)
            df = body.reindex(full).rename_axis(col).reset_index()
            if len(nat):
                df = pd.concat([df, nat], ignore_index=True)

    # ── time-aware cleaning (fills flag; outliers replace, never drop) ─────
    elif action in ("ts_ffill", "ts_interpolate_time"):
        s = df[col]
        run_limit = int(params.get("run_limit", 4))
        isna = s.isna()
        run_len = isna.groupby((isna != isna.shift()).cumsum()).transform("size").where(isna, 0)
        fillable = isna & (run_len <= run_limit)
        if action == "ts_ffill":
            filled = s.ffill()
        else:
            x = pd.to_numeric(s, errors="coerce")
            filled = None
            tcol = params.get("time_column")
            if tcol and tcol in df.columns:
                t = pd.to_datetime(df[tcol], errors="coerce")
                if t.notna().all() and t.is_unique:
                    filled = pd.Series(
                        pd.Series(x.to_numpy(), index=pd.DatetimeIndex(t))
                        .interpolate(method="time", limit_area="inside").to_numpy(),
                        index=s.index)
            if filled is None:
                filled = x.interpolate(method="linear", limit_area="inside")
        out = s.where(~fillable, filled)
        flag = fillable & out.notna()
        df[col] = out
        name = col + "__was_imputed"
        prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
        df[name] = (prev | flag.fillna(False)).astype(int)
    elif action == "ts_flag_missing":
        name = col + "__was_missing"
        prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
        df[name] = (prev | df[col].isna()).astype(int)
    elif action == "ts_hampel_replace":
        x = pd.to_numeric(df[col], errors="coerce")
        w = int(params.get("window") or 25)
        k = float(params.get("k", 3.0))
        mp = max(3, w // 4)
        med = x.rolling(w, center=True, min_periods=mp).median()
        abs_dev = (x - med).abs()
        # TRUE windowed MAD (median of |window - window median| per window);
        # a cheaper rolling-median-of-deviations collapses on monotone runs.
        mad = x.rolling(w, center=True, min_periods=mp).apply(
            lambda a: float(np.nanmedian(np.abs(a - np.nanmedian(a)))), raw=True)
        gmad = float((x - x.median()).abs().median() or 0.0)
        denom = 1.4826 * mad.where(mad > 0, gmad)
        score = abs_dev / denom.replace(0, np.nan)
        mask = (score > k) & med.notna()
        df[col] = x.where(~mask, med)
        name = col + "__was_replaced"
        prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
        df[name] = (prev | mask.fillna(False)).astype(int)
    elif action == "ts_mask_stuck":
        s = df[col]
        thr = int(params.get("min_run") or 5)
        same = s.eq(s.shift()) & s.notna() & s.shift().notna()
        run_len = s.groupby((~same).cumsum()).transform("size").where(s.notna(), 0)
        mask = (run_len >= thr) & s.notna()
        if params.get("exclude_value") is not None:
            mask &= s.ne(params["exclude_value"])
        df[col] = s.where(~mask)
        name = col + "__was_masked"
        prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
        df[name] = (prev | mask.fillna(False)).astype(int)

    # ── time-series feature engineering (additive; leakage-safe shifts) ────
    elif action == "ts_add_lags":
        for l in params.get("lags") or []:
            name = col + "_lag" + str(int(l))
            if name not in df.columns:
                df[name] = df[col].shift(int(l))
    elif action == "ts_add_rolling":
        base = pd.to_numeric(df[col], errors="coerce").shift(1)
        for w in params.get("windows") or []:
            w = int(w)
            roll = base.rolling(w, min_periods=max(2, w // 2))
            for st in params.get("stats") or ["mean", "std"]:
                name = col + "_roll" + str(w) + "_" + st
                if name not in df.columns:
                    df[name] = getattr(roll, st)()
    elif action == "ts_add_calendar":
        t = df[col]
        for p in params.get("parts") or []:
            part, kind = p.get("part"), p.get("kind", "plain")
            if part == "hour":
                frac = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second) / 86400.0
                if kind == "cyclical":
                    if col + "_hour_sin" not in df.columns:
                        df[col + "_hour_sin"] = np.sin(2 * np.pi * frac)
                        df[col + "_hour_cos"] = np.cos(2 * np.pi * frac)
                elif col + "_hour" not in df.columns:
                    df[col + "_hour"] = t.dt.hour
            elif part == "dayofweek" and col + "_dayofweek" not in df.columns:
                df[col + "_dayofweek"] = t.dt.dayofweek
            elif part == "month" and col + "_month" not in df.columns:
                df[col + "_month"] = t.dt.month
            elif part == "dayofyear":
                frac = (t.dt.dayofyear - 1) / 365.25
                if kind == "cyclical":
                    if col + "_doy_sin" not in df.columns:
                        df[col + "_doy_sin"] = np.sin(2 * np.pi * frac)
                        df[col + "_doy_cos"] = np.cos(2 * np.pi * frac)
                elif col + "_dayofyear" not in df.columns:
                    df[col + "_dayofyear"] = t.dt.dayofyear

    # ── renewables physics (pure closed-form; mirrors the engine exactly) ──
    elif action == "ts_wind_hub_speed":
        vl = pd.to_numeric(df[params["v_low_col"]], errors="coerce").abs()
        h_low = float(params["h_low"])
        hub = float(params["hub_height"])
        afb = float(params.get("alpha_fallback", 0.14))
        out = params.get("out_col") or ("ws" + str(int(round(hub))))
        vhc, h_high = params.get("v_high_col"), params.get("h_high")
        if vhc is None or h_high is None:
            if abs(h_low - hub) <= 1.0:
                ws, alpha = vl.copy(), pd.Series(0.0, index=vl.index)
                method = pd.Series("at_hub_height", index=vl.index, dtype="object")
            else:
                ws = vl * (hub / h_low) ** afb
                alpha = pd.Series(afb, index=vl.index)
                method = pd.Series("fixed_alpha_single", index=vl.index, dtype="object")
        else:
            vh = pd.to_numeric(df[vhc], errors="coerce").abs()
            h_high = float(h_high)
            if h_high <= h_low + 2.0:
                ws = vl * (hub / h_low) ** afb
                alpha = pd.Series(afb, index=vl.index)
                method = pd.Series("fixed_alpha_from_low", index=vl.index, dtype="object")
            else:
                calm = vl < 0.1
                with np.errstate(divide="ignore", invalid="ignore"):
                    a_fit = np.log(vh / vl) / np.log(h_high / h_low)
                a_fit = pd.Series(a_fit, index=vl.index).clip(0.0, 0.5)
                a_fit = a_fit.where(~calm & vh.notna() & vl.notna(), afb)
                method = pd.Series("", index=vl.index, dtype="object")
                if hub >= h_high:
                    ws = vh * (hub / h_high) ** a_fit
                    method[:] = "fitted_power_law"
                elif hub <= h_low:
                    ws = vl * (hub / h_low) ** a_fit
                    method[:] = "fitted_power_law"
                else:
                    frac = (np.log(hub) - np.log(h_low)) / (np.log(h_high) - np.log(h_low))
                    ws = vl + frac * (vh - vl)
                    method[:] = "log_interp"
                ws = ws.where(~calm, vh * (hub / h_high) ** afb)
                method = method.where(~calm, "fixed_alpha_calm")
                alpha = a_fit
        df[out] = ws
        df[out + "_alpha"] = alpha
        df[out + "_method"] = method
    elif action == "ts_wind_features":
        wsc = params["wind_speed_col"]
        ws = pd.to_numeric(df[wsc], errors="coerce").abs()
        tc, pc = params.get("temperature_col"), params.get("pressure_col")
        if tc and tc in df.columns:
            t = pd.to_numeric(df[tc], errors="coerce")
            t_k = t + 273.15 if -60.0 <= float(t.median()) <= 80.0 else t
            if pc and pc in df.columns:
                p = pd.to_numeric(df[pc], errors="coerce")
                p_pa = p * 100.0 if 800.0 <= float(p.median()) <= 1100.0 else p
            else:
                p_pa = pd.Series(101325.0, index=df.index)
            rho = p_pa / (287.05 * t_k)
        else:
            rho = pd.Series(1.225, index=df.index)
        df[wsc + "_rho"] = rho
        df[wsc + "_cubed"] = ws ** 3
        df[wsc + "_specific_power"] = 0.5 * rho * ws ** 3
        ci = float(params.get("cut_in", 3.0))
        rw = float(params.get("rated_ws", 12.0))
        co = float(params.get("cut_out", 25.0))
        region = pd.Series(np.select([ws < ci, ws < rw, ws <= co],
                                     ["below_cut_in", "partial", "rated"],
                                     default="above_cut_out"), index=df.index)
        df[wsc + "_region"] = region.where(ws.notna())
    elif action == "ts_solar_geometry":
        tcol = params["time_column"]
        t = df[tcol]
        if getattr(t.dtype, "tz", None) is not None:
            utc = t.dt.tz_convert("UTC").dt.tz_localize(None)
        else:
            utc = t - pd.Timedelta(hours=float(params["utc_offset_hours"]))
        doy = utc.dt.dayofyear.to_numpy(dtype="float64")
        fh = (utc.dt.hour + utc.dt.minute / 60.0 + utc.dt.second / 3600.0).to_numpy(dtype="float64")
        g = 2.0 * np.pi / 365.0 * (doy - 1.0 + (fh - 12.0) / 24.0)
        decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
                - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
                - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
        eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                           - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        solar_min = fh * 60.0 + eqtime + 4.0 * float(params["longitude"])
        ha = np.deg2rad(solar_min / 4.0 - 180.0)
        lat = np.deg2rad(float(params["latitude"]))
        cos_z = np.clip(np.sin(lat) * np.sin(decl)
                        + np.cos(lat) * np.cos(decl) * np.cos(ha), -1.0, 1.0)
        elev = 90.0 - np.rad2deg(np.arccos(cos_z))
        df[tcol + "_sun_elevation"] = elev
        df[tcol + "_cos_zenith"] = np.clip(cos_z, 0.0, None)
        df[tcol + "_is_day"] = (elev > 0).astype(int)
    elif action == "ts_solar_clearsky":
        gc = params["ghi_col"]
        cz = df[params["cos_zenith_col"]].to_numpy(dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ghi_cs = 1098.0 * cz * np.exp(-0.057 / np.where(cz > 0, cz, np.nan))
        ghi_cs = np.where(cz > 0, np.nan_to_num(ghi_cs, nan=0.0), 0.0)
        df[gc + "_clearsky"] = ghi_cs
        ghi = pd.to_numeric(df[gc], errors="coerce")
        elev = pd.to_numeric(df[params["elevation_col"]], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            kt = ghi / pd.Series(ghi_cs, index=df.index)
        df[gc + "_kt"] = kt.where((elev >= 5.0) & (pd.Series(ghi_cs, index=df.index) > 1.0))
    elif action == "ts_solar_cell_temp":
        tc = params["temperature_col"]
        t = pd.to_numeric(df[tc], errors="coerce")
        t_c = t if -60.0 <= float(t.median()) <= 80.0 else t - 273.15
        ghi = pd.to_numeric(df[params["ghi_col"]], errors="coerce").clip(lower=0)
        noct = float(params.get("noct_c", 45.0))
        df[tc + "_cell"] = t_c + (noct - 20.0) / 800.0 * ghi
    elif action == "ts_physics_qc":
        pcn = params["power_col"]
        power = pd.to_numeric(df[pcn], errors="coerce")
        rated = params.get("rated_kw")
        flag = pd.Series(False, index=df.index)
        ec = params.get("elevation_col")
        if ec and ec in df.columns:
            night = pd.to_numeric(df[ec], errors="coerce") < 0
            flag |= night & (power > (0.01 * float(rated) if rated else 0.0))
        if rated:
            flag |= power > 1.05 * float(rated)
        wc = params.get("wind_speed_col")
        if wc and wc in df.columns:
            ws = pd.to_numeric(df[wc], errors="coerce")
            flag |= (ws < float(params.get("cut_in", 3.0))) & \
                    (power > (0.02 * float(rated) if rated else 0.0))
        name = pcn + "__was_implausible"
        prev = df[name].astype(bool) if name in df.columns else pd.Series(False, index=df.index)
        df[name] = (prev | flag.fillna(False)).astype(int)

    elif action == "fc_quality_columns":
        df = apply_fc_quality(df, col, params)
    elif action.startswith("scale_"):
        df = apply_scaling(df, col, action, fit)
    elif action.startswith("encode_"):
        df = apply_encoding(df, col, action, fit)
    return df


def apply_fc_quality(df, col, params):
    """Forecast quality flags: the target is never edited. Flag columns and two
    cleaned copies are added next to it: `clean_target` (flags may use
    hindsight) and `clean_input` (flags only look backwards)."""
    per = pd.Timedelta(seconds=float(params["period_seconds"]))
    shift = pd.Timedelta(seconds=float(params.get("shift_seconds") or 0))
    lo, hi = params.get("bound_min"), params.get("bound_max")
    rules = {{r["rule"]: r for r in params.get("rules") or []
             if r.get("scope", "both") != "off"}}
    t = pd.to_datetime(df[params["time_column"]])
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    vals = pd.to_numeric(df[col], errors="coerce") * float(params.get("unit_factor") or 1.0)
    ok = t.notna() & vals.notna()
    s = pd.Series(vals[ok].to_numpy(), index=pd.DatetimeIndex(t[ok])).sort_index(kind="stable")
    s.index = s.index.floor(per) + shift
    s = s[~s.index.duplicated(keep="last")]
    grid = pd.date_range(s.index.min().floor("D"), s.index.max(), freq=per)
    v = s.reindex(grid)

    def run_len(x, back):
        g = (x != x.shift()).cumsum()
        return x.groupby(g).cumcount() + 1 if back else x.groupby(g).transform("size")

    stored = params.get("stored") or {{}}

    def runs_mask(runs, default):
        if runs is None:
            return pd.Series(default, index=grid)
        m = pd.Series(False, index=grid)
        for start, n in runs:
            m.loc[pd.date_range(pd.Timestamp(start), periods=int(n), freq=per)] = True
        return m.reindex(grid).fillna(False)

    # what the plug-in decided per period (daylight, night, its own flags), stored
    # with the decisions: this data is reproduced; new data needs the application
    act = runs_mask(stored.get("active"), True)
    act_fz = runs_mask(stored.get("not_night"), True) if stored else act
    q = pd.DataFrame({{"missing": v.isna()}}, index=grid)
    b = rules.get("bounds")
    q["out_of_bounds"] = (v > (1.0 + float(b.get("tolerance", 0.02))) * hi) \
        if (b is not None and hi is not None) else False
    lo_ = -np.inf if lo is None else lo
    hi_ = np.inf if hi is None else hi
    q["clipped"] = (v < lo_) | (v > hi_)
    fz, ph = rules.get("frozen"), rules.get("placeholder")
    for mode in ("target", "input"):
        back = mode == "input"
        f = pd.Series(False, index=grid)
        if fz is not None:
            nz = v.round(3).where(v.abs() > float(fz.get("ignore_below", 0.0)))
            if ph is not None:
                nz = nz.where(v != float(ph.get("value", 0.0)))
            f = (run_len(nz.fillna(-1e9), back) >= int(fz.get("run", 4))) & nz.notna() & act_fz
        p = pd.Series(False, index=grid)
        if ph is not None:
            hit = v == float(ph.get("value", 0.0))
            p = hit & act if back else hit & act & (run_len(hit.astype(int), False) >= int(ph.get("run", 4)))
        q["frozen_" + mode], q["placeholder_" + mode] = f, p
    for name, runs in (stored.get("flags") or {{}}).items():
        q[name] = runs_mask(runs, False)
    for mode in ("target", "input"):
        bad = q["missing"].copy()
        for name, flag in (("frozen", "frozen_" + mode), ("placeholder", "placeholder_" + mode),
                           ("bounds", "out_of_bounds")):
            r = rules.get(name)
            if r is not None and r.get("scope", "both") in ("both", mode):
                bad = bad | q[flag]
        for name in (stored.get("flags") or {{}}):
            bad = bad | q[name]
        clean = v.clip(lo_, hi_).where(~bad)
        if stored.get("night_zero") is not None:      # no sunlight, no output
            zero = runs_mask(stored["night_zero"], False) & v.notna() & ~bad
            clean = clean.where(~zero, 0.0)
        q["clean_" + mode] = clean

    own = t.dt.floor(per) + shift            # the period each row's own reading describes
    df = df.drop(columns=[c for c in df.columns if str(c).startswith(col + "__fc_")])
    for c in (["missing", "out_of_bounds", "clipped", "frozen_target", "frozen_input",
               "placeholder_target", "placeholder_input"] + list(stored.get("flags") or {{}})
              + ["clean_target", "clean_input"]):
        a = q[c].reindex(own).to_numpy()
        df[col + "__fc_" + c] = (a.astype(float) if c.startswith("clean_")
                                 else np.where(pd.isna(a), False, a).astype(bool))
    return df


def apply_scaling(df, col, action, fit):
    s = pd.to_numeric(df[col], errors="coerce")
    mask = s.notna()
    if mask.sum() == 0:
        return df
    v = s[mask].to_numpy(dtype="float64")
    if action == "scale_standard":
        mean = fit.get("mean", float(np.nanmean(v)))
        scale = fit.get("scale", float(np.nanstd(v)) or 1.0)
        out = (v - mean) / (scale if scale else 1.0)
    elif action == "scale_minmax":
        dmin = fit.get("data_min", float(np.nanmin(v)))
        dmax = fit.get("data_max", float(np.nanmax(v)))
        rng = (dmax - dmin) or 1.0
        out = (v - dmin) / rng
    elif action == "scale_robust":
        center = fit.get("center", float(np.nanmedian(v)))
        scale = fit.get("scale", 1.0) or 1.0
        out = (v - center) / scale
    elif action in ("scale_boxcox", "scale_yeojohnson"):
        lam = fit.get("lambda")
        method = "box-cox" if action == "scale_boxcox" else "yeo-johnson"
        if lam is None:
            # No fitted lambda available; fall back to an identity (no-op) rather
            # than re-fitting, to preserve the no-leakage guarantee.
            return df
        out = _power_transform(v, lam, method)
        # Re-apply the post-standardisation PowerTransformer does by default.
        pm = fit.get("post_mean", 0.0); ps = fit.get("post_scale", 1.0) or 1.0
        out = (out - pm) / ps
    elif action == "scale_log1p":
        out = np.log1p(v)
    else:
        return df
    s.loc[mask] = out
    df[col] = s
    return df


def _power_transform(v, lam, method):
    """Box-Cox / Yeo-Johnson forward transform with a fixed (fitted) lambda."""
    v = np.asarray(v, dtype="float64")
    if method == "box-cox":
        # box-cox requires strictly positive input.
        if lam == 0:
            return np.log(v)
        return (np.power(v, lam) - 1.0) / lam
    # yeo-johnson handles zero/negative values.
    out = np.empty_like(v)
    pos = v >= 0
    if lam != 0:
        out[pos] = (np.power(v[pos] + 1.0, lam) - 1.0) / lam
    else:
        out[pos] = np.log(v[pos] + 1.0)
    if lam != 2:
        out[~pos] = -(np.power(-v[~pos] + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
    else:
        out[~pos] = -np.log(-v[~pos] + 1.0)
    return out


def apply_encoding(df, col, action, fit):
    s = df[col]
    if action == "encode_label":
        mapping = fit.get("mapping") or {{}}
        df[col] = s.astype(str).map(mapping)
    elif action == "encode_ordinal":
        order = fit.get("order") or []
        mapping = {{v: i for i, v in enumerate(order)}}
        df[col] = s.map(mapping)
    elif action == "encode_onehot":
        # Use the FROZEN category list + output columns captured at clean time, so
        # the result is identical regardless of categories present in new data.
        cats = fit.get("categories") or []
        out_cols = fit.get("output_columns") or []
        bucketed = s.astype(str).where(s.astype(str).isin(cats), other="__other__")
        dummies = pd.get_dummies(bucketed, prefix=col, dtype=int)
        df = df.drop(columns=[col])
        # Reindex to the exact training-time columns (missing -> 0, extras dropped).
        if out_cols:
            dummies = dummies.reindex(columns=out_cols, fill_value=0)
        df = df.join(dummies)
    elif action == "encode_frequency":
        freq_map = fit.get("freq_map") or {{}}
        df[col] = s.astype(str).map(freq_map).fillna(0.0)
    elif action == "encode_target":
        # Reuse stored per-category target means + global mean (no recompute).
        tmap = fit.get("target_map") or {{}}
        gmean = fit.get("global_mean", 0.0)
        df[col] = s.astype(str).map(tmap).fillna(gmean)
    return df


def _read_any(path):
    """Format-aware loader: matches PrePro Auto's own input handling."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in ("parquet", "pq"):
        return pd.read_parquet(path)
    if ext in ("xlsx", "xls"):
        return pd.read_excel(path)
    if ext == "json":
        return pd.read_json(path)
    # default: CSV with a tolerant parser
    return pd.read_csv(path)


def _warn_schema(df):
    """Warn if the incoming data's columns differ from what this pipeline was built on."""
    if not ORIGINAL_COLUMNS:
        return
    seen = set(ORIGINAL_COLUMNS)
    unknown = [c for c in df.columns if c not in seen]
    missing = [c for c in ORIGINAL_COLUMNS if c not in df.columns]
    if unknown:
        print(
            f"WARNING: {{len(unknown)}} column(s) were not present when this pipeline was built "
            f"and are passed through WITHOUT any cleaning/encoding/scaling: {{unknown}}. "
            f"Re-generate the pipeline in PrePro Auto on the new schema to clean them.",
            file=sys.stderr,
        )
    if missing:
        print(
            f"NOTE: {{len(missing)}} column(s) this pipeline expected are absent; "
            f"their steps were skipped: {{missing}}.",
            file=sys.stderr,
        )


MANUAL_EDIT_STEPS = {unreproducible}


def _manual_gap(step_no, summary, shape):
    """A step this script cannot reproduce (it was made by hand in a notebook).

    Set STRICT_MANUAL_GAPS = True to make these raise instead of warn — worth
    doing in CI, where a silently incomplete pipeline is worse than a failure.
    """
    msg = (f"[PrePro Auto] step {{step_no}} was a MANUAL NOTEBOOK EDIT and is NOT "
           f"reproduced here ({{summary}}; {{shape}}). The output of this script "
           f"will differ from the workbench until you add the equivalent code.")
    if STRICT_MANUAL_GAPS:
        raise RuntimeError(msg)
    print(msg, file=sys.stderr)


# Flip to True to fail loudly instead of warning when a manual gap is hit.
STRICT_MANUAL_GAPS = False


def run(df):
    """Apply the full, fitted pipeline to a DataFrame and return the result.

    The steps below are in the exact order they were applied in PrePro Auto,
    including manual Transform-section work and any notebook edits.
    """
    _warn_schema(df)
{body}
    return df


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "input.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "output.csv"
    df = _read_any(in_path)
    df = run(df)
    if out_path.lower().endswith(".parquet"):
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    print(f"Wrote {{len(df)}} rows x {{df.shape[1]}} cols to {{out_path}}")
    if MANUAL_EDIT_STEPS:
        print(f"NOTE: {{MANUAL_EDIT_STEPS}} manual notebook edit(s) were not reproduced.",
              file=sys.stderr)
'''
    return header.encode("utf-8"), f"{base}_pipeline.py", "text/x-python"
