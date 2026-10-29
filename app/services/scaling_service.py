"""
Scaling + correlation/leakage stage services.

Two stages, sharing a module:

  run_scaling_stage:  one card per numeric column with the recommended scaler.
  run_correlation_stage: cards for highly-correlated pairs + leakage findings.

Both follow the established pattern: clear prior cards (idempotent), build new
DecisionCards, auto-approve high-confidence ones, leave the rest PENDING.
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
from app.preprocessing.scaling import select_scalers
from app.preprocessing.correlation import find_correlated_pairs, detect_leakage
from app.services.decision_alternatives import (
    scaling_alternatives, drop_only_alternatives,
)

log = get_logger(__name__)

SCALING_STAGE = "scaling"
CORRELATION_STAGE = "correlation"


def _load_working_df(job: PipelineJob, db: Session):
    """
    Load the dataset at the job's ACTIVE version (respects undo/redo) and
    refresh job.profile_json to describe THAT frame — the analysis below reads
    column types and stats straight out of the profile, so a stale one would
    reason about a dataset that no longer exists.
    """
    return load_active_and_sync_profile(job, db)


def _clear_stage(job_id: str, stage: str, db: Session) -> None:
    existing = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == stage,
        )
    ).all()
    for c in existing:
        delete_card_evidence(c)
        db.delete(c)
    db.commit()


def run_scaling_stage(
    job_id: str, db: Session, auto_approve_threshold: float = 0.90,
) -> list[DecisionCard]:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")

    _clear_stage(job_id, SCALING_STAGE, db)
    df = _load_working_df(job, db)
    recs = select_scalers(df, job.profile_json["columns"])

    created = []
    for r in recs:
        conf = r["confidence"]
        finding = (
            f"Column '{r['column_name']}': {r['reason']} "
            f"(skew={r['stats'].get('skew')})."
        )
        card = DecisionCard(
            job_id=job_id, stage_name=SCALING_STAGE,
            column_name=r["column_name"], confidence=conf,
            finding=finding,
            recommendation=r["recommendation"],
            recommendation_label=r["recommendation_label"],
            business_impact=(
                "Choosing the right scaler keeps features comparable without "
                "distorting their distribution. The wrong scaler (e.g. standard "
                "scaling on heavily-skewed data) can hurt model performance."
            ),
            alternatives=scaling_alternatives(
                skew=r["stats"].get("skew", 0.0),
                outlier_rate=r["stats"].get("outlier_rate", 0.0),
                recommendation=r["recommendation"],
                rec_confidence=conf,
            ),
            params=r.get("params", {}),
            status=DecisionStatus.AUTO_APPROVED if conf >= auto_approve_threshold else DecisionStatus.PENDING,
        )
        db.add(card)
        created.append(card)

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(f"Scaling stage for {job_id[:8]}: {len(created)} cards ({n_auto} auto).")
    return created


def run_correlation_stage(
    job_id: str, db: Session, auto_approve_threshold: float = 0.90,
    target_column: str | None = None,
) -> list[DecisionCard]:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")

    _clear_stage(job_id, CORRELATION_STAGE, db)
    df = _load_working_df(job, db)
    cols = job.profile_json["columns"]

    pairs = find_correlated_pairs(df, cols)
    leaks = detect_leakage(df, cols, target_column)

    # A time-series job's designated time column is unique BY DESIGN — that is
    # what makes it a time index, not evidence of an id-like leak. Without this
    # guard the stage would recommend dropping the very column the time-index
    # stage just repaired.
    ts_col = ((job.ts_meta or {}).get("time_column")
              if (job.dataset_type or "tabular") == "time_series" else None)
    if ts_col:
        skipped = [f for f in leaks if f["column_name"] == ts_col]
        leaks = [f for f in leaks if f["column_name"] != ts_col]
        if skipped:
            log.info(
                f"Correlation stage: '{ts_col}' matched "
                f"{[f['type'] for f in skipped]} but is the designated time "
                f"column of this time-series job — not flagged."
            )

    created = []

    # Correlated-pair cards (recommend dropping one of the pair).
    for p in pairs:
        finding = (
            f"'{p['col_a']}' and '{p['col_b']}' are highly correlated "
            f"({p['method']} = {p['correlation']}). They are largely redundant."
        )
        # The card's confidence IS the evidence: |corr|=0.999 is a much
        # stronger case for dropping one of the pair than |corr|=0.85. Clamped
        # to 0.95 so it never auto-claims certainty; the dropdown uses the same
        # number, so card and options can no longer contradict each other.
        pair_conf = round(min(0.95, abs(float(p["correlation"]))), 2)

        # Time series: two trending series correlate even when unrelated (both
        # follow the clock). The honest redundancy measure is the correlation
        # of their STEP-TO-STEP CHANGES — so for time-series jobs the card
        # shows both numbers and its confidence follows the differenced one.
        if ts_col is not None:
            da = pd.to_numeric(df[p["col_a"]], errors="coerce").diff()
            db_ = pd.to_numeric(df[p["col_b"]], errors="coerce").diff()
            diff_r = da.corr(db_)
            if pd.notna(diff_r) and da.notna().sum() >= 10:
                diff_r = float(diff_r)
                if abs(diff_r) >= 0.7:
                    verdict = ("the step-to-step changes co-move too — the "
                               "redundancy is real, not just shared trend")
                else:
                    verdict = ("the step-to-step changes barely co-move — the "
                               "raw correlation is likely shared trend or "
                               "seasonality, NOT true redundancy; dropping "
                               "would lose independent signal")
                finding += (f" Differenced (step-to-step changes): "
                            f"r = {diff_r:.3f} — {verdict}.")
                pair_conf = round(min(0.95, max(0.31, abs(diff_r))), 2)
        card = DecisionCard(
            job_id=job_id, stage_name=CORRELATION_STAGE,
            column_name=p["col_b"], confidence=pair_conf,
            finding=finding,
            recommendation="none",
            recommendation_label=f"Review redundancy: consider dropping '{p['col_b']}'",
            business_impact=(
                "Highly correlated features add little new information and can "
                "destabilise some models. Dropping one is common — but keep both "
                "if each is needed for reporting or interpretability."
            ),
            alternatives=drop_only_alternatives(
                why=(f"'{p['col_b']}' duplicates most of '{p['col_a']}' "
                     f"({p['method']} {p['correlation']}); dropping one removes the redundancy."),
                # pair_conf, not raw |corr|: for time-series jobs the drop case
                # follows the DIFFERENCED correlation (see above), and the
                # dropdown must agree with the card.
                confidence=pair_conf,
            ),
            params={"correlated_with": p["col_a"], "correlation": p["correlation"]},
            status=DecisionStatus.PENDING,
        )
        db.add(card)
        created.append(card)

    # Leakage cards.
    severity_conf = {"critical": 0.90, "high": 0.80, "moderate": 0.70}
    for f in leaks:
        sev = f["severity"]
        rec = "drop_column" if f["type"] in ("constant", "id_like", "target_leak", "name_contains_target") else "none"
        card = DecisionCard(
            job_id=job_id, stage_name=CORRELATION_STAGE,
            column_name=f["column_name"], confidence=severity_conf.get(sev, 0.7),
            finding=f"[{sev.upper()}] {f['column_name']}: {f['detail']}",
            recommendation=rec,
            recommendation_label=(
                f"Drop '{f['column_name']}'" if rec == "drop_column" else "Review"
            ),
            business_impact=(
                "Leaking or useless columns inflate apparent model accuracy and "
                "fail in production. Removing them is usually correct — confirm "
                "the column truly isn't a legitimate feature first."
            ),
            alternatives=drop_only_alternatives(
                why=(f"{f['column_name']} looks like {f['type'].replace('_', ' ')} "
                     f"({sev} severity); dropping it prevents inflated, unreliable model scores."),
                confidence=severity_conf.get(sev, 0.7),
            ),
            params={"leak_type": f["type"], "severity": sev},
            status=DecisionStatus.PENDING,  # leakage always needs human eyes
        )
        db.add(card)
        created.append(card)

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    log.info(
        f"Correlation stage for {job_id[:8]}: {len(pairs)} pair(s), "
        f"{len(leaks)} leakage finding(s)."
    )
    return created
