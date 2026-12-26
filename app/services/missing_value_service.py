"""
Missing-value stage service.

Orchestrates the missing-value stage:
  1. Load the dataset + its profile.
  2. Run missing-value analysis (mechanism + strategy per column).
  3. Create a DecisionCard for each column with missing values.
  4. Auto-approve cards whose confidence is at/above the threshold; leave the
     rest PENDING for human review.

This is the first stage that emits HITL DecisionCards. It does NOT yet APPLY
the imputations to the data — that happens in Week 6 (stage execution). Week 5
is about surfacing the decisions.
"""

from __future__ import annotations

import io

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.decision_evidence import capture_card_evidence, delete_card_evidence
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.models.snapshot import PipelineSnapshot
from app.services.storage import storage
from app.services.file_reader import read_dataframe
from app.services.profiling_service import load_active_and_sync_profile
from app.preprocessing.missing_values import analyze_missing
from app.services.decision_alternatives import (
    missing_alternatives, ts_missing_alternatives,
)

log = get_logger(__name__)

STAGE_NAME = "missing_values"


def _ts_conf(x: float) -> float:
    """Clamp a computed confidence into this stage's honest band."""
    return round(max(0.50, min(0.95, x)), 2)


def _require_ts_ready(job: PipelineJob, df) -> str:
    """Time-series jobs must have run AND executed the time-index stage before
    time-aware cleaning: gap runs are measured in time order, which only exists
    once the time column is parsed. Returns the time column name."""
    ts_meta = job.ts_meta or {}
    tcol = ts_meta.get("time_column")
    if not tcol:
        raise ValueError(
            "This is a time-series job but the Time Index stage has not run "
            "yet. Run POST /datasets/{id}/stages/time_index (the Time Index "
            "tab) first — gap analysis needs the time column."
        )
    if tcol not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[tcol]):
        raise ValueError(
            f"Time column '{tcol}' is not parsed as datetime in the current "
            "data — EXECUTE the Time Index stage before running time-aware "
            "cleaning (its analysis ran, but the repairs were never applied)."
        )
    return tcol


def _run_ts_missing_stage(job: PipelineJob, df, db: Session,
                          auto_approve_threshold: float) -> list[DecisionCard]:
    """Time-aware missing-value cards: a gap's LENGTH decides its treatment."""
    from app.preprocessing.ts_cleaning import gap_profile, SHORT_RUN

    from app.services.forecast_stage_service import (
        forecast_target, is_forecast_column, target_handoff_card)

    tcol = _require_ts_ready(job, df)
    order = df[tcol].sort_values(kind="stable", na_position="last").index
    created: list[DecisionCard] = []
    fc_target = forecast_target(job)

    for col in df.columns:
        if col == tcol or "__was_" in str(col) or is_forecast_column(col):
            continue
        s = df[col].loc[order].reset_index(drop=True)
        if not s.isna().any():
            continue
        p = gap_profile(s)
        if col == fc_target:
            # The forecast target is flagged, never filled (see the card text).
            created.append(target_handoff_card(
                job, STAGE_NAME, str(col),
                f"{p['n_missing']} period(s) have no reading, in {p['n_runs']} gap(s)."))
            continue
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        smooth = p["autocorr1"] if p["autocorr1"] is not None else 0.0

        # The run-limited fill only touches short runs and leaves outages NaN,
        # so it is the right call whenever short-run cells EXIST at all;
        # flag-only is for columns whose missingness is essentially all outage.
        if p["share_short"] >= 0.05:
            if is_numeric and smooth >= 0.60:
                rec = "ts_interpolate_time"
                rec_label = (f"Time-weighted interpolation for runs ≤ "
                             f"{p['run_limit']} steps (longer runs stay NaN)")
                why_rec = (f"observed values are smooth (lag-1 autocorrelation "
                           f"{smooth:.2f}), so a line between the time-"
                           f"neighbours is a faithful bridge")
            else:
                rec = "ts_ffill"
                rec_label = (f"Forward-fill runs ≤ {p['run_limit']} steps "
                             f"(longer runs stay NaN)")
                why_rec = ("carrying the last known value forward suits this "
                           + ("state-like" if not is_numeric else
                              f"less-smooth (lag-1 autocorrelation {smooth:.2f})")
                           + " signal")
            conf = _ts_conf(0.52 + 0.28 * p["share_short"]
                            + 0.10 * max(smooth, 0.0)
                            - 0.30 * p["missing_rate"])
        else:
            rec = "ts_flag_missing"
            rec_label = "Leave NaN + add was-missing flag"
            why_rec = (f"only {p['share_short']:.0%} of missing cells sit in "
                       f"short runs — most of this is long outages, and "
                       f"filling an outage invents data")
            conf = _ts_conf(0.55 + 0.35 * (1 - p["share_short"]))

        finding = (
            f"Column '{col}' is {p['missing_rate']:.1%} missing "
            f"({p['n_missing']} cells in {p['n_runs']} run(s); longest "
            f"{p['max_run']} step(s), median {p['median_run']}). "
            f"{p['share_short']:.0%} of missing cells sit in short runs "
            f"(≤ {p['run_limit']} steps)."
            + (f" Lag-1 autocorrelation of observed values: {smooth:.2f}."
               if p["autocorr1"] is not None else "")
        )
        impact = (
            "Short gaps are bridged from neighbours IN TIME and every filled "
            "cell is flagged in a shadow column; longer runs stay NaN so an "
            "outage never masquerades as measurement. "
            + f"Recommended because {why_rec}."
        )
        params = {"issue_count": p["n_missing"], "run_limit": p["run_limit"]}
        if rec == "ts_interpolate_time":
            params["time_column"] = tcol
        auto = conf >= auto_approve_threshold
        created.append(DecisionCard(
            job_id=job.id, stage_name=STAGE_NAME, column_name=str(col),
            confidence=conf, finding=finding, recommendation=rec,
            recommendation_label=rec_label, business_impact=impact,
            alternatives=ts_missing_alternatives(
                is_numeric=is_numeric, missing_rate=p["missing_rate"],
                share_short=p["share_short"], run_limit=p["run_limit"],
                time_column=tcol, recommendation=rec, rec_confidence=conf,
            ),
            params=params,
            status=(DecisionStatus.AUTO_APPROVED if auto
                    else DecisionStatus.PENDING),
        ))

    for c in created:
        db.add(c)
    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(
        f"Missing-value stage (time-series) for {job.id[:8]}: {len(created)} "
        f"cards ({n_auto} auto-approved, {len(created) - n_auto} pending)."
    )
    return created


def _load_working_df(job: PipelineJob, db: Session):
    """
    Load the dataset at the job's ACTIVE version (respects undo/redo) and
    refresh job.profile_json to describe THAT frame — the analysis below reads
    missing rates and types straight out of the profile, so a stale one would
    report issues the current data no longer has (and miss columns the notebook
    just added).
    """
    return load_active_and_sync_profile(job, db)


def run_missing_value_stage(
    job_id: str,
    db: Session,
    auto_approve_threshold: float = 0.90,
) -> list[DecisionCard]:
    """
    Analyse missing values for a job and create DecisionCards.

    Returns the list of created cards. Cards with confidence >= threshold are
    marked AUTO_APPROVED; others are PENDING.
    """
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")

    # Remove any existing cards for this stage (so re-runs are idempotent).
    existing = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == STAGE_NAME,
        )
    ).all()
    for card in existing:
        delete_card_evidence(card)
        db.delete(card)
    db.commit()

    # Load the current working data (latest snapshot, else raw file).
    df = _load_working_df(job, db)

    # Time-series jobs use the gap-structured, time-aware path.
    if (job.dataset_type or "tabular") == "time_series":
        return _run_ts_missing_stage(job, df, db, auto_approve_threshold)

    recommendations = analyze_missing(df, job.profile_json["columns"])

    # Column type lookup (from the profile) for building contextual options.
    type_by_col = {
        c["name"]: (c.get("refined_type") or c.get("semantic_type", "unknown"))
        for c in job.profile_json["columns"]
    }

    created: list[DecisionCard] = []
    for rec in recommendations:
        confidence = rec["confidence"]
        auto = confidence >= auto_approve_threshold
        finding = (
            f"Column '{rec['column_name']}' is {rec['missing_rate']:.1%} missing. "
            f"Mechanism: {rec['mechanism']}. {rec['mechanism_reason']}"
        )
        card = DecisionCard(
            job_id=job_id,
            stage_name=STAGE_NAME,
            column_name=rec["column_name"],
            confidence=confidence,
            finding=finding,
            recommendation=rec["recommendation"],
            recommendation_label=rec["recommendation_label"],
            business_impact=rec.get("business_impact"),
            alternatives=missing_alternatives(
                refined_type=type_by_col.get(rec["column_name"], "unknown"),
                missing_rate=rec["missing_rate"],
                recommendation=rec["recommendation"],
                rec_confidence=confidence,
            ),
            params={
                **(rec.get("params") or {}),
                "issue_count": int(df[rec["column_name"]].isna().sum())
                if rec["column_name"] in df.columns else 0,
            },
            status=DecisionStatus.AUTO_APPROVED if auto else DecisionStatus.PENDING,
        )
        db.add(card)
        created.append(card)

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)

    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(
        f"Missing-value stage for {job_id[:8]}: {len(created)} cards "
        f"({n_auto} auto-approved, {len(created) - n_auto} pending)."
    )
    return created
