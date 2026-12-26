"""
Time-series feature-engineering stage (runs LAST in the time-series flow).

Three kinds of cards, every number computed from this dataset:

  * Calendar — which timestamp features the data can support, decided by the
    detected frequency and span (hour needs sub-daily data, weekday needs a
    ≥2-week span, …), cyclical sin/cos where the quantity is circular.
  * Lags (per numeric column) — candidates are the short lags plus the
    daily/weekly periods the detected frequency defines; each candidate's
    PACF (or ACF, when statsmodels is absent — the card names the method)
    coefficient is measured against the ±1.96/√n significance band, and only
    lags that clear it are suggested.
  * Rolling windows (per numeric column) — ~1 h and ~1 day of steps at the
    detected frequency, always shifted by one step so the window at time t
    never contains time t.

Feature columns are ADDITIVE (rows untouched, existing columns never
overwritten), so confident cards may auto-approve; the leakage guarantees are
stated on each card rather than assumed.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.decision_evidence import capture_card_evidence, delete_card_evidence
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.decision import DecisionCard, DecisionStatus
from app.services.profiling_service import load_active_and_sync_profile
from app.services.missing_value_service import _require_ts_ready
from app.preprocessing.ts_features import (
    lag_candidates, lag_strengths, suggest_lags, seasonal_periods,
    rolling_windows, calendar_parts,
)
from app.services.decision_alternatives import (
    ts_lag_alternatives, ts_rolling_alternatives,
)

log = get_logger(__name__)

STAGE_NAME = "ts_features"


def _conf(x: float) -> float:
    """Clamp a computed confidence into this stage's honest band."""
    return round(max(0.50, min(0.95, x)), 2)


def run_ts_feature_stage(
    job_id: str,
    db: Session,
    auto_approve_threshold: float = 0.90,
) -> list[DecisionCard]:
    """Analyse lag/rolling/calendar potential and create DecisionCards."""
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if not job.profile_json:
        raise ValueError("Job has no profile. Run profiling first.")
    if (job.dataset_type or "tabular") != "time_series":
        raise ValueError(
            "The feature-engineering stage only applies to time-series jobs; "
            f"this job was uploaded as '{job.dataset_type or 'tabular'}'."
        )

    # Idempotent re-runs.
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
    tcol = _require_ts_ready(job, df)
    meta = job.ts_meta or {}
    freq_sec = meta.get("freq_seconds")
    n = len(df)

    t = df[tcol].dropna()
    span_days = (float((t.max() - t.min()).total_seconds()) / 86400.0
                 if len(t) >= 2 else 0.0)

    created: list[DecisionCard] = []

    def add(card: DecisionCard, auto_allowed: bool = True) -> None:
        auto = auto_allowed and card.confidence >= auto_approve_threshold
        card.status = DecisionStatus.AUTO_APPROVED if auto else DecisionStatus.PENDING
        db.add(card)
        created.append(card)

    # ── calendar card (one, on the time column) ─────────────────────────────
    parts = calendar_parts(freq_sec, span_days)
    if parts:
        names = {"hour": "time-of-day (sin/cos)", "dayofweek": "day-of-week",
                 "month": "month", "dayofyear": "day-of-year (sin/cos)"}
        reasons = "; ".join(f"{names[p['part']]}: {p['reason']}" for p in parts)
        n_cols = sum(2 if p["kind"] == "cyclical" else 1 for p in parts)
        # Additive + deterministic; more supported parts = broader evidence.
        conf = _conf(0.82 + 0.03 * len(parts))
        add(DecisionCard(
            job_id=job_id, stage_name=STAGE_NAME, column_name=tcol,
            confidence=conf,
            finding=(
                f"The time axis supports {len(parts)} calendar feature(s) "
                f"({n_cols} column(s)) — {reasons}."
            ),
            recommendation="ts_add_calendar",
            recommendation_label=(
                "Add " + ", ".join(names[p["part"]] for p in parts)
            ),
            business_impact=(
                "Deterministic functions of the timestamp — no leakage "
                "possible. Cyclical pairs (sin/cos) put 23:45 next to 00:00 "
                "the way a plain hour number cannot. Features the span can't "
                "support (e.g. seasonality from a 4-day file) are not offered."
            ),
            alternatives=[],
            params={"parts": parts, "issue_count": n_cols},
        ))

    # ── per-column lag + rolling cards ──────────────────────────────────────
    cands = lag_candidates(freq_sec, n)
    seasonal = seasonal_periods(freq_sec, n)
    windows = rolling_windows(freq_sec, n)

    for col in df.columns:
        if col == tcol or "__was_" in str(col) or "__fc_" in str(col):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = df[col]
        if int(s.notna().sum()) < 30:
            continue

        st = lag_strengths(s, cands, seasonal=seasonal.values())
        suggested = suggest_lags(st)
        if suggested:
            coefs = ", ".join(
                f"lag {l}: {st['strengths'][l]:+.2f}"
                + (" (daily)" if l == seasonal.get("daily")
                   else " (weekly)" if l == seasonal.get("weekly") else "")
                for l in suggested
            )
            strongest = max(abs(st["strengths"][l]) for l in suggested)
            conf = _conf(0.52 + 0.38 * strongest)
            add(DecisionCard(
                job_id=job_id, stage_name=STAGE_NAME, column_name=str(col),
                confidence=conf,
                finding=(
                    f"Column '{col}': {len(suggested)} of {len(cands)} "
                    f"candidate lag(s) clear the ±{st['band']} significance "
                    f"band — {coefs}. Method: {st['method_note']}."
                ),
                recommendation="ts_add_lags",
                recommendation_label=(
                    f"Add {len(suggested)} lag column(s): "
                    + ", ".join(f"lag {l}" for l in suggested)
                ),
                business_impact=(
                    "Lag k is the value k steps in the past — the most "
                    "important features for forecasting this column. The "
                    "first k rows of each lag have no past and stay NaN."
                ),
                alternatives=ts_lag_alternatives(
                    suggested,
                    {l: v for l, v in st["strengths"].items()
                     if abs(v) > st["band"]},
                    seasonal, conf,
                ),
                params={"lags": suggested, "issue_count": len(suggested)},
            ))
        elif st["method"] == "none":
            log.info(f"ts_features {job_id[:8]}: '{col}' skipped — {st['method_note']}")

        if windows and suggested:
            # Rolling summaries earn their columns when the series actually
            # carries autocorrelation (same evidence the lag card measured).
            lag1 = st["strengths"].get(1)
            base_ac = abs(lag1) if lag1 is not None else 0.0
            conf = _conf(0.50 + 0.35 * base_ac)
            wtxt = " and ".join(w["label"] for w in windows)
            add(DecisionCard(
                job_id=job_id, stage_name=STAGE_NAME, column_name=str(col),
                confidence=conf,
                finding=(
                    f"Column '{col}': rolling mean/std over {wtxt} summarise "
                    f"the recent level and volatility (lag-1 coefficient "
                    f"{(lag1 if lag1 is not None else 0):+.2f} shows the past "
                    f"carries signal). Windows are shifted by one step: the "
                    f"window at time t ends at t-1."
                ),
                recommendation="ts_add_rolling",
                recommendation_label=(
                    f"Add rolling mean + std over {wtxt} "
                    f"({2 * len(windows)} column(s))"
                ),
                business_impact=(
                    "Smoothed context the raw lags don't give: where the "
                    "signal has been sitting and how hard it is moving. "
                    "Leakage-safe by construction — no window contains the "
                    "row it describes."
                ),
                alternatives=ts_rolling_alternatives(windows, conf),
                params={"windows": [w["window"] for w in windows],
                        "stats": ["mean", "std"],
                        "issue_count": 2 * len(windows)},
            ))

    capture_card_evidence(job, df, created, db)
    db.commit()
    for c in created:
        db.refresh(c)
    n_auto = sum(1 for c in created if c.status == DecisionStatus.AUTO_APPROVED)
    log.info(
        f"Feature stage for {job_id[:8]}: {len(created)} cards "
        f"({n_auto} auto-approved, {len(created) - n_auto} pending); "
        f"lag candidates {cands}, windows {[w['window'] for w in windows]}."
    )
    return created
