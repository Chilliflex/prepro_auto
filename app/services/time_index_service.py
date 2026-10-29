"""
Time-index stage service (Stage 0 — time-series jobs only).

Runs the time-index diagnosis and turns it into ordered DecisionCards:

  1. ts_set_time_column   — which column is the time axis (parse it)
  2. ts_sort_by_time      — only when rows are out of order
  3. ts_dedupe_timestamps — only when timestamps repeat
  4. grid card            — record the detected frequency; reindex to the grid
                            when the evidence supports one

The cards are created in execution order (execute_stage applies them by
created_at), which is also the order the analysis simulated — so the numbers
each card cites are exactly what execution will encounter.

Confidence scores here follow the house rule: computed from measured evidence,
clamped into an honest band, and NEVER presented as calibrated probabilities.
Repairs that can lose information (parsing that NaTs values, dropping duplicate
rows with conflicting values) are capped below the 0.90 auto-approve threshold
so a human always reviews them; purely lossless repairs (sorting, dedupe of
exact repeats) may auto-approve.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.decision_evidence import capture_card_evidence, delete_card_evidence
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.preprocessing.time_index import detect_time_columns, analyze_time_series
from app.services.profiling_service import load_active_and_sync_profile
from app.services.decision_alternatives import (
    time_column_alternatives, dedupe_alternatives, time_grid_alternatives,
)

log = get_logger(__name__)

STAGE_NAME = "time_index"

# Below this share of steps matching the detected frequency the series is
# treated as irregular (event data): a canonical grid would invent structure,
# so reindexing is offered but not recommended.
_REGULAR_CONFORMANCE = 0.90


def _conf(x: float) -> float:
    """Clamp a computed confidence into this stage's honest band."""
    return round(max(0.50, min(0.95, x)), 2)


_TZ_TEXT = {
    "aware_utc": "timestamps carry a timezone and were normalised to UTC",
    "mixed_offsets": "rows carry DIFFERENT UTC offsets; normalised to UTC "
                     "(the only lossless common ground)",
    "naive": "timestamps carry no timezone; values are kept exactly as written",
    "epoch_utc": "Unix-epoch numbers (UTC by definition of the epoch)",
    "already_datetime": "column is already a datetime type",
}


def run_time_index_stage(
    job_id: str,
    db: Session,
    auto_approve_threshold: float = 0.90,
    time_column: str | None = None,
) -> list[DecisionCard]:
    """Analyse the time index and create DecisionCards. Returns created cards."""
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError(
            "The time-index stage only applies to time-series jobs; this job "
            f"was uploaded as '{job.dataset_type or 'tabular'}'. Re-upload the "
            "file with dataset type 'time_series' (or launch(df, "
            "dataset_type=\"time_series\") from a notebook) to use it."
        )

    # Idempotent re-runs: replace this stage's earlier cards.
    for card in db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.stage_name == STAGE_NAME,
        )
    ).all():
        delete_card_evidence(card)
        db.delete(card)
    db.commit()

    df = load_active_and_sync_profile(job, db)
    candidates = detect_time_columns(df)

    if time_column is not None:
        chosen = next((c for c in candidates if c["column"] == time_column), None)
        if chosen is None:
            checked = ", ".join(f"'{c['column']}'" for c in candidates) or "none"
            raise ValueError(
                f"Column '{time_column}' did not qualify as a time column "
                f"(needs ≥80% of sampled values to parse as timestamps). "
                f"Columns that DID qualify: {checked}."
            )
    elif candidates:
        chosen = candidates[0]
    else:
        raise ValueError(
            f"No time column found: none of the {df.shape[1]} columns had ≥80% "
            "of sampled values parse as timestamps (datetime dtypes, date/time "
            "strings, and Unix-epoch numbers were all checked; bare 1–4 digit "
            "integers are excluded as more likely years/codes). If this IS a "
            "time series, convert the timestamp column to a recognisable "
            "format first."
        )

    a = analyze_time_series(df, chosen["column"], epoch_unit=chosen.get("epoch_unit"))
    created: list[DecisionCard] = []

    # Execution applies cards in created_at order, but cards created inside one
    # transaction can collide on the clock's resolution — so each card gets an
    # explicit +1µs offset. Repair order (parse → sort → dedupe → grid) is
    # load-bearing here.
    from datetime import datetime, timedelta, timezone as _tz
    t0 = datetime.now(_tz.utc)

    def add(card: DecisionCard) -> None:
        card.created_at = t0 + timedelta(microseconds=len(created))
        auto = card.confidence >= auto_approve_threshold
        card.status = DecisionStatus.AUTO_APPROVED if auto else DecisionStatus.PENDING
        db.add(card)
        created.append(card)

    # ── card 1: set the time column ─────────────────────────────────────────
    unparse_rate = a["n_unparseable"] / a["n_rows"] if a["n_rows"] else 0.0
    conf1 = _conf(
        0.55
        + 0.28 * chosen["parse_rate"]
        + 0.07 * chosen["monotonic_frac"]
        + 0.05 * chosen["uniqueness"]
        + (0.03 if chosen["name_hint"] else 0.0)
        - 0.50 * unparse_rate
    )
    if a["n_unparseable"] > 0:
        # Parsing would turn real values into NaT — a human confirms that.
        conf1 = min(conf1, 0.88)
    runner_up = (f" Next-best candidate: '{candidates[1]['column']}' "
                 f"(score {candidates[1]['score']:.2f} vs {chosen['score']:.2f})."
                 if len(candidates) > 1 else
                 " No other column qualified as a time axis.")
    add(DecisionCard(
        job_id=job_id,
        stage_name=STAGE_NAME,
        column_name=chosen["column"],
        confidence=conf1,
        finding=(
            f"Column '{chosen['column']}' reads as the time axis: "
            f"{chosen['parse_rate']:.1%} of sampled values parse as timestamps "
            f"({chosen['kind']}), {chosen['monotonic_frac']:.1%} are already in "
            f"order, {chosen['uniqueness']:.1%} unique. Full parse: "
            f"{a['n_valid']} valid of {a['n_rows']} rows "
            f"({a['n_unparseable']} unparseable, {a['n_null']} null). "
            f"Timezone: {_TZ_TEXT.get(a['tz_status'], a['tz_status'])}."
            + runner_up
        ),
        recommendation="ts_set_time_column",
        recommendation_label=(
            f"Parse '{chosen['column']}' as the time column"
            + (f" (Unix epoch, {chosen['epoch_unit']})" if chosen.get("epoch_unit") else "")
        ),
        business_impact=(
            "Every later time-aware step (sorting, gap detection, interpolation, "
            "lag features) keys off this column. "
            + (f"{a['n_unparseable']} value(s) do not parse and would become "
               f"empty (NaT) — check them before approving."
               if a["n_unparseable"] else
               "Parsing is lossless here: every non-null value parses.")
        ),
        alternatives=time_column_alternatives(candidates, chosen, conf1),
        params={
            "column": chosen["column"],
            **({"epoch_unit": chosen["epoch_unit"]} if chosen.get("epoch_unit") else {}),
            "issue_count": int(a["n_unparseable"]),
        },
    ))

    # ── card 2: sort (only when out of order) ───────────────────────────────
    if a["n_backward"] > 0:
        backward_frac = a["n_backward"] / max(a["n_valid"] - 1, 1)
        # Sorting is a lossless reorder → high base; heavy disorder lowers it a
        # touch because it may mean the chosen column isn't really the axis.
        conf2 = _conf(0.95 - 0.25 * backward_frac)
        add(DecisionCard(
            job_id=job_id,
            stage_name=STAGE_NAME,
            column_name=chosen["column"],
            confidence=conf2,
            finding=(
                f"{a['n_backward']} of {a['n_valid'] - 1} consecutive steps "
                f"({backward_frac:.1%}) go BACKWARD in time — the file is not "
                f"in chronological order."
            ),
            recommendation="ts_sort_by_time",
            recommendation_label="Sort rows chronologically (stable)",
            business_impact=(
                "Time-series methods assume chronological order; on an unsorted "
                "frame, gap detection, interpolation and train/test splitting "
                "are all wrong. Stable sort — rows with equal timestamps keep "
                "their file order; nothing is dropped or changed."
            ),
            alternatives=[],
            params={"issue_count": int(a["n_backward"]),
                    **({"epoch_unit": chosen["epoch_unit"]}
                       if chosen.get("epoch_unit") else {})},
        ))

    # ── card 3: duplicate timestamps ────────────────────────────────────────
    if a["n_duplicate_rows"] > 0:
        n_groups = a["n_conflicting_groups"] + a["n_identical_groups"]
        conflict_share = (a["n_conflicting_groups"] / n_groups) if n_groups else 0.0
        dup_frac = a["n_duplicate_rows"] / a["n_valid"] if a["n_valid"] else 0.0
        if a["n_conflicting_groups"] == 0:
            # Every duplicate group is an exact repeat — dropping is lossless.
            conf3 = _conf(0.93 - 0.20 * dup_frac)
        else:
            # Conflicting readings: keep-last DISCARDS real values → human
            # reviews (same 0.88 cap the outlier stage uses for data edits).
            conf3 = min(_conf(0.82 - 0.40 * conflict_share), 0.88)
        add(DecisionCard(
            job_id=job_id,
            stage_name=STAGE_NAME,
            column_name=chosen["column"],
            confidence=conf3,
            finding=(
                f"{a['n_duplicate_rows']} extra row(s) share a timestamp with "
                f"another row ({n_groups} affected timestamp(s): "
                f"{a['n_identical_groups']} exact repeat(s), "
                f"{a['n_conflicting_groups']} with conflicting values)."
            ),
            recommendation="ts_dedupe_timestamps",
            recommendation_label="Keep the last row per timestamp",
            business_impact=(
                "Duplicate timestamps break grid reindexing and double-count "
                "readings. "
                + ("All duplicates are exact repeats, so removing them loses "
                   "nothing." if a["n_conflicting_groups"] == 0 else
                   f"{a['n_conflicting_groups']} timestamp(s) have CONFLICTING "
                   "values — keeping the last row discards the others; review "
                   "or pick averaging instead.")
            ),
            alternatives=dedupe_alternatives(
                a["n_conflicting_groups"], a["n_identical_groups"], "last", conf3
            ),
            params={"keep": "last", "issue_count": int(a["n_duplicate_rows"]),
                    **({"epoch_unit": chosen["epoch_unit"]}
                       if chosen.get("epoch_unit") else {})},
        ))

    # ── card 4: frequency + grid ────────────────────────────────────────────
    if a["freq_seconds"]:
        conformance = a["conformance"] or 0.0
        missing_share = (a["total_missing_steps"] / a["expected_rows"]
                         if a["expected_rows"] else 0.0)
        biggest = a["gaps"][0] if a["gaps"] else None
        gap_text = (
            f"{a['n_gaps']} gap(s) totalling {a['total_missing_steps']} missing "
            f"step(s); largest: {biggest['missing_steps']} step(s) after "
            f"{biggest['after']}." if biggest else "No gaps — the grid is complete."
        )
        freq_text = (
            f"Detected frequency: {a['freq_label']} — {conformance:.1%} of "
            f"consecutive steps match it ({a['n_valid']} valid rows spanning "
            f"{a['span_start']} → {a['span_end']}, {a['expected_rows']} expected "
            f"grid rows, {a['coverage']:.1%} coverage). {gap_text}"
        )

        if conformance < _REGULAR_CONFORMANCE:
            rec, rec_label = "none", "Record the series as irregular (no grid)"
            # The LESS the steps agree, the MORE confident we are it's irregular.
            conf4 = _conf(0.60 + 0.35 * (1 - conformance))
            impact = (
                f"Only {conformance:.1%} of steps match the most common spacing "
                f"({a['freq_label']}), so this looks like event data rather than "
                "a fixed-rate series. Forcing a grid would invent structure; "
                "reindexing stays available in the dropdown if you know the "
                "true rate."
            )
        elif a["total_missing_steps"] == 0:
            rec, rec_label = "none", f"Grid complete at {a['freq_label']} — nothing to repair"
            conf4 = _conf(0.88 + 0.07 * conformance)
            impact = ("Every step matches the detected frequency and no rows are "
                      "missing — the frequency is recorded for later stages.")
        else:
            rec = "ts_reindex_to_grid"
            rec_label = (f"Reindex to the {a['freq_label']} grid "
                         f"(insert {a['total_missing_steps']} empty row(s))")
            conf4 = _conf(0.60 + 0.30 * conformance - 0.80 * min(missing_share, 0.25))
            impact = (
                "Inserting a NaN row per missing step makes every gap a visible, "
                "countable missing value the next stage can treat deliberately "
                "(fill short gaps, leave long outages). Adds rows; existing "
                "values are untouched and off-grid timestamps are kept."
            )

        add(DecisionCard(
            job_id=job_id,
            stage_name=STAGE_NAME,
            column_name=chosen["column"],
            confidence=conf4,
            finding=freq_text,
            recommendation=rec,
            recommendation_label=rec_label,
            business_impact=impact,
            alternatives=time_grid_alternatives(
                a["freq_label"], a["total_missing_steps"], a["freq_seconds"],
                rec, conf4,
            ),
            params={
                "freq_seconds": a["freq_seconds"],
                "issue_count": int(a["total_missing_steps"]),
            },
        ))

    # Persist the diagnosis for later stages / the UI (survives re-profiling).
    job.ts_meta = {
        "time_column": chosen["column"],
        "epoch_unit": chosen.get("epoch_unit"),
        "tz_status": a["tz_status"],
        "freq_seconds": a["freq_seconds"],
        "freq_label": a["freq_label"],
        "conformance": a["conformance"],
        "n_gaps": a["n_gaps"],
        "total_missing_steps": a["total_missing_steps"],
        "expected_rows": a["expected_rows"],
        "coverage": a["coverage"],
        "span_start": a["span_start"],
        "span_end": a["span_end"],
        "gaps": a["gaps"],
        "gaps_truncated": a.get("gaps_truncated", 0),
        "analyzed_at_version": job.active_version or 0,
    }
    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)

    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(
        f"Time-index stage for {job_id[:8]}: {len(created)} cards "
        f"({n_auto} auto-approved, {len(created) - n_auto} pending); "
        f"column='{chosen['column']}' freq={a.get('freq_label')} "
        f"conformance={a.get('conformance')}"
    )
    return created
