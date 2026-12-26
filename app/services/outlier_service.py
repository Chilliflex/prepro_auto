"""
Outlier stage service.

Runs outlier detection on the current working dataset and creates a
DecisionCard per finding:
  - univariate findings -> recommend cap (data_error) or keep (rare_event)
  - the multivariate finding -> recommend review (keep with optional row drop)

Like the missing-value stage, high-confidence cards auto-approve; the rest are
PENDING. Execution (Week 6 engine) applies the chosen action.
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
from app.preprocessing.outliers import detect_outliers
from app.services.decision_alternatives import (
    outlier_alternatives, multivariate_outlier_alternatives,
    ts_outlier_alternatives, ts_stuck_alternatives,
)

log = get_logger(__name__)

STAGE_NAME = "outliers"


def _load_working_df(job: PipelineJob, db: Session):
    """
    Load the dataset at the job's ACTIVE version (respects undo/redo) and
    refresh job.profile_json to describe THAT frame — the analysis below reads
    column types and stats straight out of the profile, so a stale one would
    reason about a dataset that no longer exists.
    """
    return load_active_and_sync_profile(job, db)


def _conf(x: float) -> float:
    """Clamp rule confidence to an honest band (never certain, never a coin flip).

    Capped below the 0.90 auto-approve threshold: capping or dropping outliers
    edits real observations, so an outlier card is always reviewed by a human —
    the behaviour this stage has always had."""
    return round(max(0.50, min(0.88, x)), 2)


def _card_from_univariate(job_id: str, f: dict, threshold: float) -> DecisionCard:
    is_error = f["classification"] == "data_error"
    if is_error:
        recommendation = "cap_outliers"
        rec_label = (
            f"Cap {f['n_flagged']} outliers to the IQR fence "
            f"[{f['iqr_low']}, {f['iqr_high']}]"
        )
        # The further past the Z=3.5 error threshold and the more isolated the
        # points (low flag rate), the more these look like genuine data errors.
        mz = float(f.get("max_modified_z") or 3.5)
        confidence = _conf(0.72 + min(0.15, (mz - 3.5) * 0.02) - 1.2 * float(f.get("flag_rate") or 0.0))
        impact = (
            "These values are far outside the normal range and look like data "
            "errors (e.g. typos or unit mistakes). Capping pulls them to the "
            "fence so they stop distorting scaling and model training. Confirm "
            "they aren't legitimate extreme values before capping."
        )
    else:
        recommendation = "none"
        rec_label = f"Keep {f['n_flagged']} rare-but-plausible values"
        # "Keep" is safer the more the flags look like a real tail: many
        # moderate outliers => probably a heavy-tailed distribution, keep.
        confidence = _conf(0.62 + 2.0 * min(float(f.get("flag_rate") or 0.0), 0.10))
        impact = (
            "These values are unusual but may be genuine rare events (e.g. a very "
            "large legitimate transaction). Keeping them preserves real signal; "
            "cap or drop only if you know they're errors."
        )

    finding = (
        f"Column '{f['column_name']}': {f['n_flagged']} outliers "
        f"({f['flag_rate']:.1%} of values), max modified-Z {f['max_modified_z']}. "
        f"Classified as {f['classification'].replace('_', ' ')}. "
        f"Sample extreme values: {f['sample_values'][:8]}"
    )

    return DecisionCard(
        job_id=job_id,
        stage_name=STAGE_NAME,
        column_name=f["column_name"],
        confidence=confidence,
        finding=finding,
        recommendation=recommendation,
        recommendation_label=rec_label,
        business_impact=impact,
        alternatives=outlier_alternatives(
            classification=f["classification"],
            flag_rate=f["flag_rate"],
            recommendation=recommendation,
            rec_confidence=confidence,
        ),
        params={"low": f["iqr_low"], "high": f["iqr_high"], "issue_count": int(f["n_flagged"])},
        status=DecisionStatus.AUTO_APPROVED if confidence >= threshold else DecisionStatus.PENDING,
    )


def _card_from_multivariate(job_id: str, f: dict, threshold: float) -> DecisionCard:
    finding = (
        f"{f['n_flagged']} rows ({f['flag_rate']:.1%}) are unusual in combination "
        f"across {len(f['columns_used'])} numeric columns (Isolation Forest). "
        "Each looks normal column-by-column but is rare as a whole row."
    )
    row_indices = [r["__row_index"] for r in f.get("sample_rows", [])]
    # Review-confidence: the fewer rows the forest flags, the more plausible it
    # is that each flagged row really is anomalous (and vice versa).
    mv_conf = _conf(0.72 - 1.5 * min(float(f.get("flag_rate") or 0.0), 0.10))
    return DecisionCard(
        job_id=job_id,
        stage_name=STAGE_NAME,
        column_name=None,
        confidence=mv_conf,
        finding=finding,
        recommendation="none",
        recommendation_label="Review multivariate outlier rows (keep by default)",
        business_impact=(
            "Multivariate outliers are often legitimate rare combinations, not "
            "errors. Review the sample rows; drop only the ones you confirm are "
            "invalid. Dropping blindly can remove real, informative records."
        ),
        alternatives=multivariate_outlier_alternatives(
            flag_rate=f["flag_rate"], rec_confidence=mv_conf,
        ),
        params={"row_indices": row_indices, "issue_count": int(f["n_flagged"])},
        status=DecisionStatus.PENDING,  # multivariate always needs human eyes
    )


def _run_ts_outlier_stage(job: PipelineJob, df, db: Session,
                          auto_approve_threshold: float) -> list[DecisionCard]:
    """
    Time-aware outlier cards: Hampel (rolling median ± k·MAD — each value is
    judged against its OWN neighbourhood, so daily peaks aren't 'outliers'
    against the global distribution) and stuck-sensor runs. Values are
    replaced or masked, never dropped: dropping a row deletes a timestamp.

    Both repairs edit real observations, so — like the tabular outlier stage —
    their confidence is capped below the 0.90 auto-approve line: a human
    always reviews.
    """
    from app.services.missing_value_service import _require_ts_ready
    from app.preprocessing.ts_cleaning import (
        hampel_window, hampel_flags, stuck_threshold, stuck_report, HAMPEL_K,
    )

    from app.services.forecast_stage_service import (
        forecast_target, is_forecast_column, target_handoff_card)

    tcol = _require_ts_ready(job, df)
    freq_sec = (job.ts_meta or {}).get("freq_seconds")
    window = hampel_window(freq_sec)
    order = df[tcol].sort_values(kind="stable", na_position="last").index
    created: list[DecisionCard] = []
    fc_target = forecast_target(job)

    for col in df.columns:
        if col == tcol or "__was_" in str(col) or is_forecast_column(col):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if col == fc_target:
            # Spikes and frozen runs of the forecast target are reviewed as
            # flags in Forecast · Quality flags; nothing is replaced here.
            created.append(target_handoff_card(
                job, STAGE_NAME, str(col),
                "Sudden changes and repeated values are not replaced or masked."))
            continue
        s = pd.to_numeric(df[col].loc[order], errors="coerce").reset_index(drop=True)
        n_obs = int(s.notna().sum())
        if n_obs < 20:
            continue

        # ── Hampel ──────────────────────────────────────────────────────────
        mask, _med, score = hampel_flags(s, window)
        n_flagged = int(mask.sum())
        if n_flagged:
            flag_rate = n_flagged / n_obs
            max_score = float(score[mask].max())
            # Stronger evidence when flags are far past K and sparse; capped at
            # 0.88 because replacing measurements always gets human eyes.
            conf = min(0.88, _conf(0.58 + 0.05 * min(max_score - HAMPEL_K, 6.0)
                                   - 1.5 * flag_rate))
            sample = [round(float(v), 4) for v in s[mask].head(5)]
            created.append(DecisionCard(
                job_id=job.id, stage_name=STAGE_NAME, column_name=str(col),
                confidence=conf,
                finding=(
                    f"Column '{col}': {n_flagged} value(s) ({flag_rate:.2%}) "
                    f"deviate > {HAMPEL_K:g}×MAD from their rolling median "
                    f"(window {window} steps"
                    + (f" ≈ {window * freq_sec / 3600:.1f} h at the detected "
                       f"frequency" if freq_sec else "")
                    + f"); strongest deviation {max_score:.1f}×. "
                    f"Sample flagged values: {sample}"
                ),
                recommendation="ts_hampel_replace",
                recommendation_label=(
                    f"Replace {n_flagged} spike(s) with the rolling median"
                ),
                business_impact=(
                    "Each value is judged against its own time-neighbourhood, "
                    "so legitimate daily peaks are not flagged the way a "
                    "global fence would. Flagged values are replaced with the "
                    "local median and marked in a shadow column; no rows are "
                    "dropped. Confirm the spikes aren't real events first."
                ),
                alternatives=ts_outlier_alternatives(window, flag_rate, conf),
                params={"window": window, "issue_count": n_flagged},
                status=DecisionStatus.PENDING,
            ))

        # ── stuck sensor ────────────────────────────────────────────────────
        thr = stuck_threshold(s)
        rep = stuck_report(s, thr)
        if rep["values"]:
            v0 = rep["values"][0]
            vtxt = ", ".join(
                f"value {v['value']}: {v['n_runs']} run(s), longest "
                f"{v['longest_run']} step(s)" for v in rep["values"]
            )
            if v0["is_mode"] and rep["mode_share"] >= 0.15:
                # Long runs of the DOMINANT value are usually a legitimate
                # state (night zeros, 'off') — review, don't repair.
                conf = _conf(0.55 + 0.30 * rep["mode_share"])
                rec, rec_label = "none", (
                    f"Review: long runs of the dominant value "
                    f"({v0['value']}) — often a legitimate state"
                )
                impact = (
                    f"'{v0['value']}' makes up {rep['mode_share']:.0%} of this "
                    "column, so long runs of it look like a real operating "
                    "state (e.g. night-time zero production), not a frozen "
                    "sensor. Masking stays available in the dropdown if you "
                    "know these runs are invalid."
                )
                alts = ts_stuck_alternatives(thr, True, conf)
            else:
                conf = min(0.88, _conf(0.55 + 0.25 * min(
                    v0["longest_run"] / (3.0 * thr), 1.0)))
                rec = "ts_mask_stuck"
                rec_label = (f"Mask {rep['n_cells']} stuck cell(s) "
                             f"(runs ≥ {thr} identical steps) to NaN")
                impact = (
                    "A sensor repeating one exact value far beyond the "
                    f"column's natural repeat length (threshold {thr} = "
                    f"5 × its median run) is frozen, not measuring. Masked "
                    "cells become flagged NaNs — invalid readings are not "
                    "values to smooth over."
                )
                alts = ts_stuck_alternatives(thr, False, conf)
            created.append(DecisionCard(
                job_id=job.id, stage_name=STAGE_NAME, column_name=str(col),
                confidence=conf,
                finding=(
                    f"Column '{col}': {rep['n_cells']} cell(s) sit in runs of "
                    f"≥ {thr} identical consecutive values ({vtxt}). "
                    f"Threshold {thr} = max(5, 5 × median natural run length)."
                ),
                recommendation=rec, recommendation_label=rec_label,
                business_impact=impact, alternatives=alts,
                params={"min_run": thr, "issue_count": rep["n_cells"]},
                status=DecisionStatus.PENDING,
            ))

    for c in created:
        db.add(c)
    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    log.info(
        f"Outlier stage (time-series) for {job.id[:8]}: {len(created)} cards "
        f"(Hampel window {window}, all pending — repairs edit observations)."
    )
    return created


def run_outlier_stage(
    job_id: str, db: Session, auto_approve_threshold: float = 0.90,
) -> list[DecisionCard]:
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")

    # Idempotent: clear prior cards for this stage.
    existing = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == STAGE_NAME,
        )
    ).all()
    for c in existing:
        delete_card_evidence(c)
        db.delete(c)
    db.commit()

    df = _load_working_df(job, db)

    # Time-series jobs use the rolling-window (Hampel) + stuck-sensor path;
    # the tabular detectors (global IQR/Z fences, Isolation Forest row drops)
    # are wrong on ordered data and are not run for them.
    if (job.dataset_type or "tabular") == "time_series":
        return _run_ts_outlier_stage(job, df, db, auto_approve_threshold)

    findings = detect_outliers(df, job.profile_json["columns"])

    created: list[DecisionCard] = []
    for f in findings:
        if f["method"] == "univariate":
            card = _card_from_univariate(job_id, f, auto_approve_threshold)
        else:
            card = _card_from_multivariate(job_id, f, auto_approve_threshold)
        db.add(card)
        created.append(card)

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)

    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(
        f"Outlier stage for {job_id[:8]}: {len(created)} cards "
        f"({n_auto} auto-approved, {len(created) - n_auto} pending)."
    )
    return created
