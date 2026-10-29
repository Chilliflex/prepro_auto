"""
Profiling service.

Provides run_profiling_sync(job_id, db): the actual profiling work, callable
directly (no Redis/Celery needed). The Celery task and the synchronous API
endpoint both delegate here, so the logic lives in exactly one place.

This is what keeps local development unblocked: you can profile a dataset
inline via the API without running a Celery worker or Redis. When you DO run
the worker (later, with Redis), the same function executes in the background.

Two profiles, two jobs
----------------------
`run_profiling_sync` profiles the RAW upload. Its quality score is the BASELINE
the View section compares against ("has the data improved?"), so it must stay
pinned to the raw data.

`job.profile_json`, on the other hand, is what every cleaning stage reads to
learn each column's type and missing rate. That has to describe the data the
stage is about to analyse — the ACTIVE version — otherwise stages reason about
a dataset that no longer exists: columns added from the notebook are invisible,
dropped columns still generate cards, and an already-imputed column keeps
reporting the missing rate it had before it was cleaned.

`load_active_and_sync_profile()` is the single entry point every stage uses to
load its working frame; it re-profiles the active version first so analysis and
data can never drift apart.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.job import PipelineJob, JobStatus
from app.services.storage import storage
from app.services.file_reader import read_dataframe, FileReadError
from app.preprocessing.profiler import profile_dataframe

log = get_logger(__name__)


def ts_quality_for(job: PipelineJob, df: pd.DataFrame) -> dict:
    """Time-series quality for a job's frame, using the stage-0 diagnosis as
    the time-column hint when it exists (detection otherwise)."""
    from app.preprocessing.ts_quality import compute_ts_quality
    meta = job.ts_meta or {}
    return compute_ts_quality(df, time_column=meta.get("time_column"),
                              epoch_unit=meta.get("epoch_unit"))


def quality_for(job: PipelineJob, df: pd.DataFrame) -> tuple[float, dict]:
    """(score, breakdown) for `df` under the job's dataset type — the single
    quality entry point for routes, so a time-series job is never scored with
    the tabular dimensions anywhere in the app."""
    if (job.dataset_type or "tabular") == "time_series":
        q = ts_quality_for(job, df)
        return q["quality_score"], q["quality_breakdown"]
    profile = profile_dataframe(df, use_llm=False)
    return profile["quality_score"], profile.get("quality_breakdown") or {}


def _apply_ts_quality(job: PipelineJob, df: pd.DataFrame, profile: dict) -> dict:
    """Swap the tabular score/breakdown for the time-series ones in-place."""
    q = ts_quality_for(job, df)
    profile["quality_score"] = q["quality_score"]
    profile["quality_breakdown"] = q["quality_breakdown"]
    return profile


def run_profiling_sync(job_id: str, db: Session) -> PipelineJob:
    """
    Profile a job's dataset using the provided DB session. Updates the job
    in place and returns it. Raises FileReadError if the file can't be parsed
    (caller decides how to surface it).
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    job.status = JobStatus.PROFILING
    db.commit()

    try:
        data = storage.load_bytes(job.storage_key)
        df = read_dataframe(data, job.file_extension)
    except FileReadError as e:
        job.status = JobStatus.FAILED
        job.error_message = str(e)
        db.commit()
        raise

    profile = profile_dataframe(df)
    if (job.dataset_type or "tabular") == "time_series":
        profile = _apply_ts_quality(job, df, profile)

    job.profile_json = profile
    job.quality_score = profile["quality_score"]
    job.row_count = profile["row_count"]
    job.column_count = profile["column_count"]
    job.status = JobStatus.PROFILED
    db.commit()
    db.refresh(job)

    log.info(
        f"Profiled {job_id[:8]} quality={profile['quality_score']} "
        f"shape=({profile['row_count']},{profile['column_count']})"
    )
    return job


# ── keeping the working profile in step with the ACTIVE data ───────────────
# Semantics the LLM (or the offline dictionary) worked out for a column. They
# describe MEANING, not statistics, so they survive a re-profile as long as the
# column still exists with the same storage type — that keeps a cheap no-LLM
# re-profile from silently downgrading an LLM-enriched profile.
_CARRIED_SEMANTIC_KEYS = ("expanded_name", "refined_type", "is_ordinal", "ordinal_order")


def _carry_over_semantics(previous: dict | None, fresh_columns: list[dict]) -> list[dict]:
    """Copy LLM-derived semantics from the previous profile onto a fresh one."""
    if not previous:
        return fresh_columns
    by_name = {c.get("name"): c for c in (previous.get("columns") or [])}
    for col in fresh_columns:
        old = by_name.get(col["name"])
        if not old or old.get("semantics_source") != "llm":
            continue
        # A dtype change means the column was transformed; the old semantic
        # reading may no longer hold, so keep the freshly-inferred one.
        if old.get("pandas_dtype") != col.get("pandas_dtype"):
            continue
        for key in _CARRIED_SEMANTIC_KEYS:
            if old.get(key) is not None:
                col[key] = old[key]
        col["semantics_source"] = "llm"
    return fresh_columns


def sync_profile_to_dataframe(
    job: PipelineJob, df: pd.DataFrame, db: Session, *, use_llm: bool = False,
) -> dict:
    """
    Re-profile `df` and store it as the job's working profile.

    Called whenever a stage is about to analyse the data, so column types and
    missing rates always describe the frame in front of it rather than the raw
    upload. `quality_score` is only touched at version 0, because it is the raw
    baseline the View section measures improvement against.
    """
    profile = profile_dataframe(df, use_llm=use_llm)
    if (job.dataset_type or "tabular") == "time_series":
        profile = _apply_ts_quality(job, df, profile)
    profile["columns"] = _carry_over_semantics(job.profile_json, profile["columns"])

    # Carried-over refined types can change the type mix, so recount it.
    breakdown: dict[str, int] = {}
    for c in profile["columns"]:
        t = c.get("refined_type") or c["semantic_type"]
        breakdown[t] = breakdown.get(t, 0) + 1
    profile["type_breakdown"] = breakdown

    job.profile_json = profile
    job.row_count = profile["row_count"]
    job.column_count = profile["column_count"]
    if (job.active_version or 0) == 0:
        job.quality_score = profile["quality_score"]
    db.commit()
    return profile


def load_active_and_sync_profile(
    job: PipelineJob, db: Session, *, use_llm: bool = False,
) -> pd.DataFrame:
    """
    Load the dataset at the job's ACTIVE version and re-profile it in one step.

    Every cleaning stage loads its working frame through here, which is what
    guarantees the stage never analyses fresh data through a stale profile.
    """
    from app.services.versioning_service import load_active_dataframe

    df = load_active_dataframe(job, db)
    sync_profile_to_dataframe(job, df, db, use_llm=use_llm)
    return df
