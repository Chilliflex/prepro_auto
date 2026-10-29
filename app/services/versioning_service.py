"""
Versioning service — the single source of truth for snapshot history and the
undo/redo pointer.

Model
-----
Every job has an ordered list of snapshots:
    v0  = raw parsed data (implicit; the raw upload)
    v1, v2, ... = each executed stage or transform, in order.

The job carries an `active_version` pointer. The "current dataset" is always the
snapshot at `active_version` (or the raw file when active_version == 0).

- LOAD always reads the ACTIVE version, never blindly the max. This is what
  makes undo/redo affect every section (view, stages, export) consistently.
- COMMIT a new dataset: discard any snapshots AFTER the active version
  (undo-tree: making a new change from an undone state forks forward history),
  then append a new snapshot and move the pointer to it.
- UNDO: move the pointer back one version (down to 0).
- REDO: move the pointer forward one version (up to the max existing version).

All stages and the Transform feature go through commit_dataframe(), so they are
all uniformly undoable.
"""

from __future__ import annotations

import io

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.snapshot import PipelineSnapshot, TransformationLog
from app.services.storage import storage
from app.services.file_reader import read_dataframe

log = get_logger(__name__)


# ── reads ──────────────────────────────────────────────────
def _snapshot_at(job_id: str, version: int, db: Session) -> PipelineSnapshot | None:
    if version <= 0:
        return None
    return db.scalars(
        select(PipelineSnapshot).where(
            PipelineSnapshot.job_id == job_id,
            PipelineSnapshot.version == version,
        )
    ).first()


def _max_version(job_id: str, db: Session) -> int:
    snap = db.scalars(
        select(PipelineSnapshot)
        .where(PipelineSnapshot.job_id == job_id)
        .order_by(PipelineSnapshot.version.desc())
    ).first()
    return snap.version if snap else 0


def load_active_dataframe(job: PipelineJob, db: Session) -> pd.DataFrame:
    """Load the dataset at the job's ACTIVE version (raw file if version 0)."""
    version = job.active_version or 0
    snap = _snapshot_at(job.id, version, db)
    if snap is not None:
        return pd.read_parquet(io.BytesIO(storage.load_bytes(snap.storage_key)))
    # version 0 -> raw file
    return read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)


# ── writes ─────────────────────────────────────────────────
def commit_dataframe(
    job: PipelineJob, df: pd.DataFrame, stage_name: str, db: Session,
) -> PipelineSnapshot:
    """
    Save df as the next snapshot AFTER the active version, discarding any forward
    (redo) history, and advance the active pointer to it.
    """
    active = job.active_version or 0

    # Discard snapshots strictly after the active version (forked redo branch).
    orphans = db.scalars(
        select(PipelineSnapshot).where(
            PipelineSnapshot.job_id == job.id,
            PipelineSnapshot.version > active,
        )
    ).all()
    for o in orphans:
        try:
            storage.delete(o.storage_key)
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
        db.delete(o)
    # The audit entries for those snapshots go with them. Leaving them behind is
    # what let an exported pipeline replay a step the user had undone away.
    orphan_logs = db.scalars(
        select(TransformationLog).where(
            TransformationLog.job_id == job.id,
            TransformationLog.snapshot_version.isnot(None),
            TransformationLog.snapshot_version > active,
        )
    ).all()
    for lg in orphan_logs:
        db.delete(lg)
    if orphans or orphan_logs:
        db.commit()

    new_version = active + 1
    key = f"snapshots/{job.id}/v{new_version}.parquet"
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    storage.save_bytes(key, buf.getvalue())

    snap = PipelineSnapshot(
        job_id=job.id,
        version=new_version,
        stage_name=stage_name,
        storage_key=key,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
    )
    db.add(snap)
    job.active_version = new_version

    # Stamp the audit entries this commit is snapshotting. Stage execution writes
    # its TransformationLog rows BEFORE committing the frame, so any unstamped
    # row for this job belongs to the version being created right now. (Callers
    # that log AFTER the commit — the transform service — pass the version
    # explicitly instead.)
    pending_logs = db.scalars(
        select(TransformationLog).where(
            TransformationLog.job_id == job.id,
            TransformationLog.snapshot_version.is_(None),
        )
    ).all()
    for lg in pending_logs:
        lg.snapshot_version = new_version

    db.commit()
    db.refresh(snap)
    log.info(
        f"Committed v{new_version} for {job.id[:8]} ({stage_name}) "
        f"shape=({df.shape[0]},{df.shape[1]})"
    )
    return snap


# ── undo / redo ────────────────────────────────────────────
def undo(job: PipelineJob, db: Session) -> dict:
    if (job.active_version or 0) <= 0:
        return _state(job, db, moved=False, note="Already at the original data.")
    job.active_version -= 1
    db.commit()
    return _state(job, db, moved=True)


def redo(job: PipelineJob, db: Session) -> dict:
    mx = _max_version(job.id, db)
    if (job.active_version or 0) >= mx:
        return _state(job, db, moved=False, note="Nothing to redo.")
    job.active_version += 1
    db.commit()
    return _state(job, db, moved=True)


def history(job: PipelineJob, db: Session) -> dict:
    snaps = db.scalars(
        select(PipelineSnapshot)
        .where(PipelineSnapshot.job_id == job.id)
        .order_by(PipelineSnapshot.version)
    ).all()
    versions = [{"version": 0, "label": "Raw data", "stage": "raw"}]
    for s in snaps:
        versions.append({
            "version": s.version,
            "label": f"v{s.version} · {s.stage_name}",
            "stage": s.stage_name,
            "rows": s.row_count,
            "cols": s.column_count,
        })
    return {
        "job_id": job.id,
        "active_version": job.active_version or 0,
        "max_version": _max_version(job.id, db),
        "revision": data_revision(job, db),
        "can_undo": (job.active_version or 0) > 0,
        "can_redo": (job.active_version or 0) < _max_version(job.id, db),
        "versions": versions,
    }


def _state(job: PipelineJob, db: Session, moved: bool, note: str | None = None) -> dict:
    h = history(job, db)
    h["moved"] = moved
    if note:
        h["note"] = note
    return h


# ── change detection (notebook <-> browser sync) ───────────
def data_revision(job: PipelineJob, db: Session) -> str:
    """
    An opaque token that changes exactly when the ACTIVE dataset content changes.

    Two views of the same job — an open browser tab and the notebook that
    launched it — use this to notice each other's edits. The active version
    number alone is not enough: undo followed by a fresh change re-creates the
    same version number over different data, so the snapshot's own id (a UUID,
    regenerated on every commit) is folded in.
    """
    active = job.active_version or 0
    snap = _snapshot_at(job.id, active, db)
    if snap is None:
        return f"v0:raw:{job.storage_key}"
    created = snap.created_at.isoformat() if snap.created_at else ""
    return f"v{active}:{snap.id}:{created}"


def sync_state(job: PipelineJob, db: Session) -> dict:
    """
    A cheap "which version am I looking at?" payload.

    Deliberately never loads the dataframe, so the browser can poll it every
    couple of seconds without touching storage or re-profiling.
    """
    active = job.active_version or 0
    snap = _snapshot_at(job.id, active, db)
    mx = _max_version(job.id, db)
    if snap is not None:
        label = f"v{snap.version} · {snap.stage_name}"
        stage, rows, cols = snap.stage_name, snap.row_count, snap.column_count
    else:
        label, stage = "Raw data", "raw"
        rows, cols = job.row_count, job.column_count
    return {
        "job_id": job.id,
        "revision": data_revision(job, db),
        "active_version": active,
        "max_version": mx,
        "version_label": label,
        "stage_name": stage,
        "row_count": rows,
        "column_count": cols,
        "can_undo": active > 0,
        "can_redo": active < mx,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }
