"""
Transform service.

Applies a preset operation or a sandboxed expression to the dataset at the
job's ACTIVE version, then commits the result as a new snapshot through the
versioning service — so every transform is undoable and shows up everywhere.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.snapshot import TransformationLog
from app.preprocessing.transforms import apply_preset, apply_expression, apply_batch, TransformError
from app.services.versioning_service import load_active_dataframe, commit_dataframe

log = get_logger(__name__)


def run_batch(job_id: str, db: Session, steps: list[dict]) -> dict:
    """
    Apply a sequence of operations (possibly multi-column) as ONE undoable
    version. Used by the multi-select Transform UI and by approved LLM plans.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    df = load_active_dataframe(job, db)
    before_shape = (int(df.shape[0]), int(df.shape[1]))
    new_df, summaries = apply_batch(df, steps)
    after_shape = (int(new_df.shape[0]), int(new_df.shape[1]))

    label = f"transform:batch({len(steps)})"
    snap = commit_dataframe(job, new_df, label, db)

    tlog = TransformationLog(
        job_id=job_id, stage_name="transform", column_name=None,
        action="batch", params={"steps": steps},
        before_stats={"shape": list(before_shape)},
        after_stats={"shape": list(after_shape), "steps": summaries},
        decided_by="manual",
        snapshot_version=snap.version,   # logged after the commit; stamp it here
    )
    db.add(tlog)
    db.commit()
    log.info(f"Batch transform on {job_id[:8]}: {len(steps)} step(s), "
             f"{before_shape} -> {after_shape}, v{snap.version}")
    return {
        "job_id": job_id, "operation": "batch", "steps_applied": len(summaries),
        "snapshot_version": snap.version,
        "before_shape": list(before_shape), "after_shape": list(after_shape),
        "summary": summaries,
    }


def _sample_records(df, cols, n=3):
    """First n rows of the chosen columns, JSON-safe."""
    import pandas as pd
    out = []
    for _, row in df[cols].head(n).iterrows():
        rec = {}
        for k, v in row.items():
            try:
                rec[str(k)] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
            except Exception:  # noqa: BLE001 - preview only, never fail on a cell
                rec[str(k)] = str(v)
        out.append(rec)
    return out


def evaluate_expression_readonly(job_id: str, db: Session,
                                 expression: str) -> dict:
    """Answer a data question WITHOUT touching the dataset: run the
    expression in the SAME sandbox apply uses and describe the result
    (scalar value, Series summary with true-counts for masks, frame shape +
    sample). Nothing is committed, nothing is logged as a transformation."""
    from app.preprocessing.transforms import evaluate_expression

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    df = load_active_dataframe(job, db)
    out = evaluate_expression(df, expression)
    out.update({"job_id": job_id, "expression": expression,
                "dataset_shape": [int(df.shape[0]), int(df.shape[1])]})
    return out


def preview_expression(
    job_id: str, db: Session, expression: str, target_column: str | None,
) -> dict:
    """
    Evaluate an expression against the ACTIVE data and describe the outcome
    WITHOUT committing: shape delta, added/removed columns, dtype changes, and
    a 3-row before/after sample focused on the affected columns.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    df = load_active_dataframe(job, db)
    new_df, summary = apply_expression(df, expression, target_column)

    before_cols = {str(c): str(df[c].dtype) for c in df.columns}
    after_cols = {str(c): str(new_df[c].dtype) for c in new_df.columns}
    added = [c for c in after_cols if c not in before_cols]
    removed = [c for c in before_cols if c not in after_cols]
    dtype_changes = {
        c: {"before": before_cols[c], "after": after_cols[c]}
        for c in after_cols
        if c in before_cols and before_cols[c] != after_cols[c]
    }

    # Focus the sample on what changed: the target/added columns plus a few
    # context columns, rather than dumping a wide frame.
    focus = list(dict.fromkeys(
        ([target_column] if target_column and target_column in new_df.columns else [])
        + added
        + list(dtype_changes.keys())
    ))
    context = [c for c in map(str, new_df.columns) if c not in focus][:4]
    show_after = (focus + context)[:8] or list(map(str, new_df.columns))[:8]
    show_before = [c for c in show_after if c in df.columns] or list(map(str, df.columns))[:8]

    return {
        "job_id": job_id,
        "expression": expression,
        "target_column": target_column,
        "would_apply": True,
        # If the expression was rewritten to run (a leading `df = ` stripped,
        # say), the preview is the ONE screen where that must be visible: it
        # is where approval happens, and approving a silently altered
        # expression is not approval.
        "rewritten": summary.get("rewritten"),
        "before_shape": [int(df.shape[0]), int(df.shape[1])],
        "after_shape": [int(new_df.shape[0]), int(new_df.shape[1])],
        "rows_delta": int(new_df.shape[0]) - int(df.shape[0]),
        "added_columns": added,
        "removed_columns": removed,
        "dtype_changes": dtype_changes,
        "overwrote_existing": bool(summary.get("overwrote_existing")),
        "replaces_table": summary.get("result") == "dataframe",
        "sample_before": {"columns": show_before, "rows": _sample_records(df, show_before)},
        "sample_after": {"columns": show_after, "rows": _sample_records(new_df, show_after)},
    }


def run_transform(
    job_id: str, db: Session, *, operation: str | None = None,
    params: dict | None = None, expression: str | None = None,
    target_column: str | None = None,
) -> dict:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    df = load_active_dataframe(job, db)
    before_shape = (int(df.shape[0]), int(df.shape[1]))

    if expression is not None:
        new_df, summary = apply_expression(df, expression, target_column)
        label = "expression"
        action = "expression"
        params_log = {"expression": expression, "target": target_column}
    elif operation is not None:
        new_df, summary = apply_preset(df, operation, params or {})
        label = f"transform:{operation}"
        action = operation
        params_log = params or {}
    else:
        raise TransformError("Provide either an operation or an expression.")

    after_shape = (int(new_df.shape[0]), int(new_df.shape[1]))

    # Commit through versioning (creates a new snapshot, advances active pointer).
    snap = commit_dataframe(job, new_df, label, db)

    # Audit trail entry.
    tlog = TransformationLog(
        job_id=job_id, stage_name="transform",
        column_name=(target_column or (params or {}).get("column")),
        action=action, params=params_log,
        before_stats={"shape": list(before_shape)},
        after_stats={"shape": list(after_shape), **summary},
        decided_by="manual",
        snapshot_version=snap.version,   # logged after the commit; stamp it here
    )
    db.add(tlog)
    db.commit()

    log.info(
        f"Transform '{action}' on {job_id[:8]}: "
        f"{before_shape} -> {after_shape}, snapshot v{snap.version}"
    )
    return {
        "job_id": job_id,
        "operation": action,
        "snapshot_version": snap.version,
        "before_shape": list(before_shape),
        "after_shape": list(after_shape),
        "summary": summary,
    }
