"""ML pipeline service — orchestration wired to PrePro Auto's real store.

Two entry points, with the leakage contract made concrete:

  * train_from_session(job_id, ...) — loads the RAW dataframe and compiles the
    job's TransformationLog into an unfitted recipe. STRICT: preprocessing
    re-fits per CV fold, so metrics are leakage-free and match serve time.
  * train_from_upload(df, ...) — a dataset the user uploaded as already-clean.
    No recipe. TRUSTED_INPUT: we add no target encoding of our own, scan for
    obvious leaks, and warn.

Runs are PERSISTED: each train saves the fitted bundle to `storage` and an MLRun
row to the DB, so predict / export / drift can reload a run by `run_id` even in a
fresh process (survives a restart/deploy). A process-local cache fronts it.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import get_logger
from app.models.job import PipelineJob
from app.models.snapshot import TransformationLog
from app.services.file_reader import read_dataframe
from app.services.storage import storage

from app.ml import suggest as _suggest, train as _train
from app.ml.export import (
    emit_scorer_script,
    report_to_json,
    save_bundle,
    save_onnx,
)
from app.ml.inference import predict_records
from app.ml.recipe import PreproRecipe
from app.ml.trainer import TrainArtifacts
from app.ml.types import TrainSpec

log = get_logger(__name__)

# In-process cache. The source of truth is the DB row (MLRun) + the joblib bundle
# in storage, so a run survives a restart/deploy and is lazily reloaded on access.
# run_id -> {"art": TrainArtifacts, "reference": DataFrame|None, "target": str}
_RUNS: dict[str, dict[str, Any]] = {}


def _bundle_key(run_id: str) -> str:
    return f"ml_runs/{run_id}/bundle.joblib"


def _reference_key(run_id: str) -> str:
    return f"ml_runs/{run_id}/reference.parquet"


def _short_db():
    """A short-lived DB session (tables ensured). Mirrors app.notebook's pattern."""
    from app.db.session import get_db, init_db
    init_db()
    gen = get_db()
    return gen, next(gen)


# --------------------------------------------------------------------------- #
# Loaders (the real wiring — these replace the previous stubs)
# --------------------------------------------------------------------------- #
def load_raw_dataframe(job_id: str, db: Session) -> pd.DataFrame:
    """The RAW (version-0) dataframe for a job, in original units."""
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    return read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)


def load_current_dataframe(job_id: str, db: Session) -> pd.DataFrame:
    """The CURRENT (active-version) dataframe for a job — what the user sees in
    View/Train after every stage, transform, and undo/redo. This is what we train
    on, so the model's feature schema (and the Test window) match the cleaned data
    the user actually prepared, including columns created by Transform steps that
    a from-raw recipe could never reproduce."""
    from app.services.versioning_service import load_active_dataframe
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    return load_active_dataframe(job, db)


def load_recipe(job_id: str, db: Session, target: Optional[str]) -> PreproRecipe:
    """Compile the job's TransformationLog into an UNFITTED training recipe."""
    logs = db.scalars(
        select(TransformationLog)
        .where(TransformationLog.job_id == job_id)
        .order_by(TransformationLog.created_at)
    ).all()
    return PreproRecipe.from_transformation_log(logs, target=target)


def _fill_ts_time_column(job_id: str, spec: TrainSpec, db: Session) -> TrainSpec:
    """Forecast runs on time-series jobs: default spec.time_column from the
    Time Index stage's designated column, so "H steps ahead" needs no extra
    configuration. Only fills a blank — an explicit choice always wins."""
    if not getattr(spec, "forecast_horizon", None) or spec.time_column:
        return spec
    job = db.get(PipelineJob, job_id)
    if job is not None and (job.dataset_type or "tabular") == "time_series":
        tcol = (job.ts_meta or {}).get("time_column")
        if tcol:
            from dataclasses import replace
            return replace(spec, time_column=tcol)
    return spec


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def split_preview_from_job(job_id: str, spec: TrainSpec, db: Session,
                           training_mode: str = "trusted") -> dict:
    """
    Phase 1: show the split that WOULD be used, fitting nothing.

    The two feature sets matter here and nowhere else, because the choice
    between them is a Phase-1 decision with a real cost:

      TRUSTED trains on the frame you prepared, keeping every engineered column,
      but cannot prove the absence of leakage introduced before you split.
      STRICT replays your cleaning recipe from the RAW upload and re-fits it
      inside every fold — leakage-free by construction, but it can only see
      columns that exist in the raw file, so anything created by a Transform
      step or a notebook edit is simply not there.

    Computing both lists now means the trade-off is visible at the moment of
    the decision rather than discovered in the leaderboard.
    """
    from app.services.versioning_service import load_active_dataframe
    from app.services.storage import storage
    from app.services.file_reader import read_dataframe
    from app.ml.split import plan_split

    spec = _fill_ts_time_column(job_id, spec, db)
    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")

    current = load_active_dataframe(job, db)
    trusted_features = [str(c) for c in current.columns]

    # What a from-raw recipe replay could actually offer as features.
    strict_features: Optional[list[str]] = None
    try:
        raw = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
        recipe = load_recipe(job_id, db, spec.target)
        dropped = set(recipe.dropped_columns)
        strict_features = [str(c) for c in raw.columns if str(c) not in dropped]
    except Exception as e:  # noqa: BLE001 - the preview degrades, never fails, on this
        log.warning(f"split preview: could not resolve STRICT features for {job_id[:8]}: {e}")

    frame = _mode_frame(job_id, db, training_mode, spec.target)
    out = plan_split(
        frame, spec,
        strict_features=strict_features,
        trusted_features=trusted_features if strict_features is not None else None,
    )
    out["job_id"] = job_id
    out["data_source"] = "session"
    out["training_mode"] = training_mode
    if strict_features is None:
        out.setdefault("warnings", []).append(
            "Could not read the raw upload, so the STRICT feature list is unavailable. "
            "TRUSTED mode is unaffected."
        )
    return out


def _mode_frame(job_id: str, db: Session, training_mode: str, target: str) -> pd.DataFrame:
    """
    The dataframe the chosen training mode actually fits on.

    trusted -> the ACTIVE (prepared) frame, every engineered column included.
    strict  -> the RAW upload minus recipe-dropped columns: what a from-raw
               recipe replay can see. An engineered target cannot exist there,
               and that has to be said plainly rather than surfacing as a
               KeyError three phases later.
    """
    from app.services.versioning_service import load_active_dataframe
    from app.services.storage import storage
    from app.services.file_reader import read_dataframe

    job = db.get(PipelineJob, job_id)
    if job is None:
        raise KeyError(f"Job {job_id} not found.")
    if training_mode == "trusted":
        return load_active_dataframe(job, db)

    raw = read_dataframe(storage.load_bytes(job.storage_key), job.file_extension)
    recipe = load_recipe(job_id, db, target)
    frame = raw.drop(columns=[c for c in recipe.dropped_columns if c in raw.columns])
    if target not in frame.columns:
        # Two different mistakes deserve two different messages: a typo (the
        # column exists nowhere) and a genuinely engineered target (exists in
        # the prepared frame but not the raw upload). Telling someone with a
        # typo to "switch to trusted mode" sends them somewhere it also fails.
        active = load_active_dataframe(job, db)
        if target in active.columns:
            raise ValueError(
                f"'{target}' does not exist in the raw upload, so strict mode "
                f"cannot train on it (it was created by a Transform step or "
                f"notebook edit). Switch to trusted mode, or pick a column "
                f"present in the raw file."
            )
        raise ValueError(f"Target column '{target}' not found in data.")
    return frame


def candidates_from_job(job_id: str, spec: TrainSpec, db: Session,
                        training_mode: str = "strict") -> dict:
    """
    Phase 2: every catalog model scored against THIS dataset's training
    partition, using the same split (same primitives, same seed) Phase 1
    previewed — so the rows the scores describe are the rows Phase 4 will fit on,
    and the test partition influences nothing, including this ranking.
    """
    from app.ml.split import plan_split, resolve_frame, holdout_split, choose_strategy
    from app.ml.forecast import apply_forecast_spec
    from app.ml.candidates import plan_candidates
    from app.ml.problem import detect_problem_type, select_primary_metric

    spec = _fill_ts_time_column(job_id, spec, db)
    frame = _mode_frame(job_id, db, training_mode, spec.target)

    # Same guards, same partition arithmetic as the Phase-1 preview.
    split = plan_split(frame, spec)

    # Forecast runs: the same shared transform the preview and trainer apply,
    # so this phase reasons about the shifted label and purged partitions too.
    frame, spec, _fc = apply_forecast_spec(frame, spec)

    data, X, y, groups_all, features, _keys = resolve_frame(frame, spec)
    problem = detect_problem_type(y, spec.problem_type)
    strategy = choose_strategy(spec)
    X_train, _X_test, y_train, _y_test, _g = holdout_split(
        X, y, groups_all, data, spec, problem, strategy
    )

    out = plan_candidates(X_train, y_train, problem)
    primary, metric_reason = select_primary_metric(
        problem, y_train, spec.business_goal, spec.primary_metric
    )
    out.update({
        "job_id": job_id,
        "training_mode": training_mode,
        "problem_type": problem.value,
        "primary_metric": primary,
        "metric_reason": metric_reason,
        "split": {"strategy": split["strategy"], "rows": split["rows"],
                  "random_state": spec.random_state},
        "warnings": split["warnings"],
    })
    return out


def tuning_plan_from_job(job_id: str, spec: TrainSpec, db: Session,
                         training_mode: str = "strict") -> dict:
    """
    Phase 3: the hyperparameter search each selected model WILL get — spaces
    adapted to the measured training partition, methods resolved from the
    requested strategy, everything priced in fits. Computed by the same
    functions the trainer calls, on the same split, so the plan is a promise.

    `spec.models` names the Phase-2 selection; when it is empty the Phase-2
    preselection is planned instead, so the endpoint stands on its own.
    """
    from app.ml.split import plan_split, resolve_frame, holdout_split, choose_strategy
    from app.ml.forecast import apply_forecast_spec
    from app.ml.tuning import plan_tuning
    from app.ml.problem import detect_problem_type, select_primary_metric

    spec = _fill_ts_time_column(job_id, spec, db)
    frame = _mode_frame(job_id, db, training_mode, spec.target)

    # Same guards, same partition arithmetic as the Phase-1 preview.
    split = plan_split(frame, spec)

    # Forecast runs: the same shared transform the preview and trainer apply.
    frame, spec, _fc = apply_forecast_spec(frame, spec)

    data, X, y, groups_all, features, _keys = resolve_frame(frame, spec)
    problem = detect_problem_type(y, spec.problem_type)
    strategy = choose_strategy(spec)
    X_train, _X_test, y_train, _y_test, groups_train = holdout_split(
        X, y, groups_all, data, spec, problem, strategy
    )

    model_ids = list(spec.models or [])
    models_source = "selection"
    if not model_ids:
        from app.ml.candidates import plan_candidates
        cand = plan_candidates(X_train, y_train, problem)
        model_ids = [c["model_id"] for c in cand["candidates"] if c["preselected"]]
        models_source = "phase2_preselection"

    for i, custom in enumerate(spec.custom_models or []):
        mid = custom.get("id") or f"custom_{i+1}"
        if custom.get("estimator") and mid not in model_ids:
            model_ids.append(mid)
    out = plan_tuning(model_ids, X_train, y_train, groups_train, problem, spec)
    primary, metric_reason = select_primary_metric(
        problem, y_train, spec.business_goal, spec.primary_metric
    )
    out.update({
        "job_id": job_id,
        "training_mode": training_mode,
        "models_source": models_source,
        "problem_type": problem.value,
        "primary_metric": primary,
        "metric_reason": metric_reason,
        "optimises": f"every setting is ranked by mean {primary} across the "
                     f"{out['cv_folds']} folds; ties break toward the first evaluated",
        "split": {"strategy": split["strategy"], "rows": split["rows"],
                  "random_state": spec.random_state},
        "warnings": split["warnings"],
    })
    return out


def suggest_from_job(job_id: str, spec: TrainSpec, db: Session) -> dict:
    df = load_current_dataframe(job_id, db)        # suggest off the CURRENT cleaned data
    return _suggest(df, spec, leakage_safe=False)


class RunPending(Exception):
    """The run's champion has not been selected yet — no test number exists."""


class RunEvaluated(Exception):
    """The run's test set has already been read; a second read is refused."""


# Phase-4 pending runs: CV done, champion not yet chosen, test set unread.
# Deliberately in-memory only — selection is an interactive step, and a pending
# run that outlives its dataset version would price rows that no longer exist.
# run_id -> {"runs": CandidateRuns, "df", "target", "job_id", "training_mode", "data_source"}
_PENDING: dict[str, dict[str, Any]] = {}


def _session_frame_and_recipe(job_id: str, spec: TrainSpec, db: Session,
                              training_mode: str):
    """What the chosen training mode ACTUALLY trains on — the same resolution
    the Phase-1/2/3 previews used, now honoured by the run itself.

    strict  -> the RAW upload minus recipe-dropped columns, plus the compiled
               unfitted recipe: preprocessing re-fits inside every CV fold, so
               the STRICT guarantee is earned, not asserted.
    trusted -> the ACTIVE prepared frame, no recipe: engineered columns kept,
               scanned and warned (TRUSTED_INPUT).
    """
    if training_mode == "strict":
        frame = _mode_frame(job_id, db, "strict", spec.target)
        recipe = load_recipe(job_id, db, spec.target)
        return frame, recipe
    return _mode_frame(job_id, db, "trusted", spec.target), None


def train_from_session(job_id: str, spec: TrainSpec, db: Session,
                       training_mode: str = "trusted",
                       selection: str = "cv") -> dict:
    """
    Train from the session's data in the requested mode (strict replays the
    cleaning recipe from the raw upload inside every fold — the toggle now
    changes the RUN, not just the previews).

    selection="cv"     -> one shot: CV winner auto-selected, evaluated once.
    selection="manual" -> Phase 4: returns the CV-only leaderboard and holds
                          the run pending; select_champion() reads the test
                          set once for the model the user picks.
    """
    from app.ml.trainer import evaluate_champion, train_candidates

    spec = _fill_ts_time_column(job_id, spec, db)
    frame, recipe = _session_frame_and_recipe(job_id, spec, db, training_mode)
    runs = train_candidates(frame, spec, recipe=recipe)

    if selection == "manual":
        _PENDING[runs.run_id] = {"runs": runs, "df": frame, "target": spec.target,
                                 "job_id": job_id, "training_mode": training_mode,
                                 "data_source": "session"}
        log.info(f"ML candidates (session) job={job_id[:8]} run={runs.run_id[:8]} "
                 f"mode={training_mode} pending selection")
        out = _cv_summary(runs)
        out.update({"data_source": "session", "training_mode": training_mode})
        return out

    art = evaluate_champion(runs)
    _register(art, frame, spec.target, job_id=job_id)
    log.info(f"ML train (session) job={job_id[:8]} run={art.report.run_id[:8]} "
             f"mode={training_mode} best={art.report.best_model_id}")
    out = _summary(art)
    out.update({"data_source": "session", "training_mode": training_mode})
    return out


def select_champion(run_id: str, model_id: Optional[str] = None) -> dict:
    """
    Phase 4, step 2: evaluate the chosen candidate — the single read of this
    run's test partition. Once read, the choice is sealed: evaluating a second
    candidate against the same rows would turn the test set into a validation
    set, so it is refused rather than quietly allowed.
    """
    from app.ml.trainer import evaluate_champion

    entry = _PENDING.get(run_id)
    if entry is None:
        if run_id in _RUNS:
            raise RunEvaluated(
                "This run's champion is already evaluated — its test set has "
                "been read. Train a new run to compare a different champion.")
        raise KeyError(f"Unknown run_id '{run_id}'.")

    art = evaluate_champion(entry["runs"], model_id)
    del _PENDING[run_id]
    _register(art, entry["df"], entry["target"], job_id=entry["job_id"])
    log.info(f"ML select run={run_id[:8]} champion={art.report.best_model_id} "
             f"({art.report.selected_by})")
    out = _summary(art)
    out.update({"data_source": entry["data_source"],
                "training_mode": entry["training_mode"]})
    return out


def _ensure_not_pending(run_id: str) -> None:
    if run_id in _PENDING:
        raise RunPending(
            "This run is awaiting champion selection — no model has been "
            "evaluated yet. Select a champion first.")


def train_from_upload(df: pd.DataFrame, spec: TrainSpec) -> dict:
    art = _train(df, spec)  # no recipe -> TRUSTED_INPUT (scan + warn)
    _register(art, df, spec.target)
    log.info(f"ML train (upload) run={art.report.run_id[:8]} best={art.report.best_model_id}")
    out = _summary(art)
    out["data_source"] = "upload"
    return out


# --------------------------------------------------------------------------- #
# Read / act on a run
# --------------------------------------------------------------------------- #
def get_run(run_id: str) -> TrainArtifacts:
    _ensure_not_pending(run_id)                    # a pending run has no artifact yet
    return _load_entry(run_id)["art"]


def get_contract(run_id: str) -> dict:
    """The model input contract, introspected from the shipped artifact."""
    from app.ml.contract import input_contract
    return input_contract(get_run(run_id))


def _original_spec(rep) -> TrainSpec:
    """The spec as the USER gave it. Forecast runs store the transformed spec
    (target = the shifted label) — re-running that through the engine would
    shift the label a second time, so the source target is restored first."""
    from dataclasses import replace
    spec = rep.spec
    if rep.forecast:
        spec = replace(spec, target=rep.forecast["source_target"])
    return spec


def prune_features(run_id: str, threshold: float, db: Session,
                   apply: bool = False) -> dict:
    """
    Drop features whose NORMALISED permutation importance falls below
    `threshold`, then re-run the champion's cross-validation on the kept set —
    a CV-ONLY before/after comparison (the test partition is not read).
    `apply=True` additionally trains the pruned configuration as a NEW sealed
    run (its own single test read) and registers it.

    Near-zero importance can mean "redundant with a correlated twin", not
    "useless" — which is exactly why the comparison, not the threshold, is
    the referee.
    """
    from dataclasses import replace
    from app.ml.trainer import evaluate_champion, train_candidates

    art = get_run(run_id)
    rep = art.report
    if not rep.feature_importance:
        raise ValueError(
            "This run recorded no permutation importance — train with "
            "importance=True first (the contract endpoint says the same)."
        )

    from app.models.ml_run import MLRun
    row = db.get(MLRun, run_id)
    job_id = row.job_id if row is not None else None
    if not job_id:
        raise ValueError("Pruning needs a job-backed run — the training frame "
                         "must be reconstructable to re-run the comparison.")

    max_pos = max((r["importance"] for r in rep.feature_importance), default=0.0)
    if max_pos <= 0:
        raise ValueError("Every recorded importance is ≤ 0 — there is no "
                         "positive scale to normalise against; pruning by "
                         "threshold would be arbitrary.")
    norm = {r["feature"]: max(0.0, r["importance"]) / max_pos
            for r in rep.feature_importance}

    all_feats = list(art.feature_schema.keys())
    # A feature with NO recorded importance is unmeasured — never dropped.
    dropped = [f for f in all_feats if f in norm and norm[f] < threshold]
    kept = [f for f in all_feats if f not in dropped]
    if not dropped:
        raise ValueError(f"No feature falls below normalised importance "
                         f"{threshold:g} — nothing to prune.")
    if not kept:
        raise ValueError("The threshold would drop EVERY feature.")

    champion = rep.best_model_id
    before_row = next((m for m in rep.leaderboard
                       if m.model_id == champion), None)
    before_cv = (before_row.cv.get(rep.primary_metric)
                 if before_row is not None else None)

    mode = "strict" if art.recipe is not None else "trusted"
    spec2 = replace(_original_spec(rep), feature_columns=kept,
                    models=[champion], explain=False)
    frame, recipe = _session_frame_and_recipe(job_id, spec2, db, mode)
    runs2 = train_candidates(frame, spec2, recipe=recipe)
    after_row = next(m for m in runs2.results if m.model_id == champion)
    after_cv = after_row.cv.get(runs2.primary)

    out = {
        "run_id": run_id,
        "threshold": threshold,
        "dropped": [{"feature": f, "importance_norm": round(norm[f], 4)}
                    for f in dropped],
        "n_kept": len(kept),
        "kept": kept,
        "before_cv": ({"metric": rep.primary_metric,
                       "mean": before_cv.mean, "std": before_cv.std}
                      if before_cv else None),
        "after_cv": ({"metric": runs2.primary,
                      "mean": after_cv.mean, "std": after_cv.std}
                     if after_cv else None),
        "note": ("CV-only comparison on the training partition — the test "
                 "set was NOT read. Near-zero importance can mean redundant-"
                 "with-a-twin, not useless; this comparison is the referee."),
        "applied": False,
    }
    if before_cv and after_cv:
        out["delta"] = round(after_cv.mean - before_cv.mean, 6)

    if apply:
        art2 = evaluate_champion(runs2)
        _register(art2, frame, spec2.target, job_id=job_id)
        summary = _summary(art2)
        summary.update({"pruned_from_run": run_id,
                        "dropped": out["dropped"], "applied": True})
        log.info(f"Pruned run {run_id[:8]} -> {art2.report.run_id[:8]}: "
                 f"dropped {len(dropped)} feature(s).")
        return summary
    return out


def get_report_json(run_id: str) -> str:
    return report_to_json(get_run(run_id))


def predict(run_id: str, records: list[dict]) -> dict:
    art = get_run(run_id)
    bundle = {"pipeline": art.pipeline,
              "meta": {"problem_type": art.report.problem_type.value,
                       "feature_schema": art.feature_schema}}
    return predict_records(bundle, records)


def export(run_id: str, fmt: str, *, prepro_auto_version: str = settings.APP_VERSION) -> dict[str, str]:
    art = get_run(run_id)
    out_dir = Path("./storage/ml_exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "joblib":
        p = save_bundle(art, out_dir / f"model_{run_id}.joblib", prepro_auto_version=prepro_auto_version)
        return {"path": str(p)}
    if fmt == "pipeline":
        bundle = save_bundle(art, out_dir / f"model_{run_id}.joblib", prepro_auto_version=prepro_auto_version)
        script = emit_scorer_script(art, str(bundle), out_dir / f"score_{run_id}.py")
        return {"bundle": str(bundle), "script": str(script), "path": str(script)}
    if fmt == "onnx":
        import numpy as np
        sample = pd.DataFrame([{c: 0 for c in art.feature_schema}]).to_numpy().astype(np.float32)
        p = save_onnx(art, out_dir / f"model_{run_id}.onnx", sample)
        return {"path": str(p)}
    if fmt == "train_script":
        from app.ml.train_script_export import emit_train_script
        p = emit_train_script(art, out_dir / f"train_{run_id}.py")
        return {"path": str(p)}
    if fmt == "forecast_html":
        p = out_dir / f"forecast_{run_id}.html"
        p.write_bytes(forecast_chart_html(run_id))
        return {"path": str(p)}
    raise ValueError("Unknown export format. Use joblib | pipeline | onnx | train_script | forecast_html.")


def forecast_chart_html(run_id: str) -> bytes:
    """The champion's actual-vs-predicted-over-time chart (its SINGLE test
    read, thinned as the report states) as one self-contained .html file."""
    from app.services.plot_html_service import actual_vs_predicted_figure, standalone_html
    art = get_run(run_id)
    ev = art.report.evaluation or {}
    fs = ev.get("forecast_series")
    unordered = not bool(fs)
    if not fs and ev.get("over_rows"):
        r = ev["over_rows"]
        fs = {"t": r["t"], "actual": r["actual"], "predicted": r["predicted"],
              "persistence": None, "source_target": art.report.spec.target,
              "horizon_steps": 0, "x_note": r["x_note"], "thinning_note": r.get("thinning_note")}
    if not fs:
        raise ValueError("This run has no actual-vs-predicted series — only regression "
                         "runs draw one.")
    best = art.report.best
    hold = dict(best.holdout or {})
    base = (art.report.baselines or {}).get("persistence") or {}
    bits = [f"{fs['horizon_steps']} step(s) ahead" if fs.get("horizon_steps") else "test rows in split order"]
    if hold.get("r2") is not None:
        bits.append(f"R² {round(float(hold['r2']), 4)}")
    if hold.get("mae") is not None:
        bits.append(f"model MAE <b>{round(float(hold['mae']), 4)}</b>")
    if (base.get("holdout") or {}).get("mae") is not None:
        bits.append(f"persistence {round(float(base['holdout']['mae']), 4)}")
    sk = (base.get("champion_skill") or {}).get("rmse")
    if sk is not None:
        bits.append(f"skill {'+' if sk > 0 else ''}{round(100 * sk, 1)}%")
    traces, layout = actual_vs_predicted_figure(
        fs["t"], fs["actual"], [{"name": f"{best.model_id} (predicted)", "y": fs["predicted"], "hue_index": 0}],
        fs.get("persistence"), fs["source_target"], " · ".join(bits))
    if unordered:
        for trace in traces:
            trace["mode"] = "markers"
            trace["marker"] = {"size": 5, "color": trace.get("line", {}).get("color")}
        layout["xaxis"]["title"] = "Test sample (split order; no chronological meaning)"
    manifest = {
        "run": run_id, "champion": best.model_id, "target": fs["source_target"],
        "horizon": f"{fs['horizon_steps']} steps",
        "test read": "the champion's single read of the sealed test partition",
        "holdout": hold, "persistence": base.get("holdout"),
        "skill vs persistence": base.get("champion_skill"),
        "x axis": fs.get("x_note"), "thinning": fs.get("thinning_note") or "none",
    }
    return standalone_html(
        f"Actual vs predicted · {fs['source_target']}",
        f"Champion {best.model_id} on held-out test {'samples' if unordered else 'window'} · run {run_id[:8]}",
        traces, layout, manifest)


def model_input_drift(run_id: str, new_df: pd.DataFrame) -> dict:
    """Drift on the MODEL'S input features, via the product's own drift engine.

    Reference = the (raw) feature frame the model was trained on. We restrict
    both sides to the model's feature columns and delegate to detect_drift
    (PSI + KS), so this reuses the exact methodology used elsewhere.
    """
    from app.services.drift_service import detect_drift
    _ensure_not_pending(run_id)
    entry = _load_entry(run_id)
    if entry.get("reference") is None:
        return {"columns": [], "summary": {},
                "note": "No training reference was stored for this run; drift unavailable."}
    feats = list(entry["art"].feature_schema.keys())
    ref = entry["reference"][[c for c in feats if c in entry["reference"].columns]]
    present = [c for c in feats if c in new_df.columns]
    missing = [c for c in feats if c not in new_df.columns]
    report = detect_drift(ref[present], new_df[present]) if present else {"columns": [], "summary": {}}
    report["missing_features_in_new_data"] = missing
    return report


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _register(art: TrainArtifacts, df: pd.DataFrame, target: str,
              job_id: Optional[str] = None) -> None:
    feats = list(art.feature_schema.keys())
    ref = df[[c for c in feats if c in df.columns]].head(5000).copy()
    _RUNS[art.report.run_id] = {"art": art, "reference": ref, "target": target}
    # Persist so the run survives a restart/deploy. Never let a persistence
    # hiccup fail the training call — the in-memory cache still works.
    try:
        _persist(art, ref, target, job_id)
    except Exception as e:  # noqa: BLE001
        log.warning(f"ML run {art.report.run_id[:8]} kept in-memory only (persist failed): {e}")


def _persist(art: TrainArtifacts, ref: Optional[pd.DataFrame],
             target: str, job_id: Optional[str]) -> None:
    """Save the fitted bundle + drift reference to storage and index it in the DB."""
    from app.models.ml_run import MLRun
    rid = art.report.run_id

    buf = io.BytesIO()
    joblib.dump(art, buf)                                   # whole TrainArtifacts (pipeline + report)
    storage.save_bytes(_bundle_key(rid), buf.getvalue())

    ref_key = None
    if ref is not None and not ref.empty:
        rbuf = io.BytesIO()
        ref.to_parquet(rbuf, index=False)
        ref_key = _reference_key(rid)
        storage.save_bytes(ref_key, rbuf.getvalue())

    gen, db = _short_db()
    try:
        db.merge(MLRun(
            run_id=rid, job_id=job_id, target=target,
            problem_type=art.report.problem_type.value,
            primary_metric=art.report.primary_metric,
            best_model_id=art.report.best_model_id,
            bundle_key=_bundle_key(rid), reference_key=ref_key,
            summary_json=json.dumps(_summary(art)),
        ))
        db.commit()
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def _load_entry(run_id: str) -> dict[str, Any]:
    """Return the run from the in-process cache, lazily reloading the persisted
    bundle from storage (by DB row) if this process never trained it."""
    if run_id in _RUNS:
        return _RUNS[run_id]
    from app.models.ml_run import MLRun
    gen, db = _short_db()
    try:
        row = db.get(MLRun, run_id)
    finally:
        try:
            next(gen)
        except StopIteration:
            pass
    if row is None:
        raise KeyError(f"Unknown run_id '{run_id}'.")
    art = joblib.load(io.BytesIO(storage.load_bytes(row.bundle_key)))
    ref = None
    if row.reference_key:
        try:
            ref = pd.read_parquet(io.BytesIO(storage.load_bytes(row.reference_key)))
        except Exception:  # noqa: BLE001
            ref = None
    entry = {"art": art, "reference": ref, "target": row.target}
    _RUNS[run_id] = entry
    return entry


def _row_summary(m, primary: str) -> dict:
    """One leaderboard row's CV-side numbers — shared by the pending (Phase-4)
    and evaluated payloads so the two views cannot disagree."""
    return {"model_id": m.model_id, "display_name": m.display_name, "family": m.family,
            "reason": m.reason,
            "primary_cv": (m.cv[primary].mean if m.ok and primary in m.cv else None),
            "cv": {k: {"mean": fs.mean, "std": fs.std} for k, fs in m.cv.items()},
            "fit_seconds": m.fit_seconds, "failed": m.failed,
            "best_params": m.best_params, "tuning_method": m.tuning_method}


def _cv_summary(runs) -> dict:
    """The Phase-4 selection payload: everything a person needs to choose a
    champion, and nothing from the test partition — it is still unread."""
    return {
        "run_id": runs.run_id,
        "evaluated": False,
        "problem_type": runs.problem.value,
        "primary_metric": runs.primary,
        "cv_winner_id": next(m.model_id for m in runs.results if m.ok),
        "split_strategy": runs.strategy,
        "n_rows": runs.n_rows,
        "n_features": len(runs.features),
        "rows": {"train": int(len(runs.X_train)), "test": int(len(runs.X_test))},
        "cv_folds": int(getattr(runs.cv, "n_splits", 0)) or None,
        "leakage_guarantee": runs.leak.guarantee.value,
        "leakage_warnings": list(runs.leak.warnings),
        "leaderboard": [_row_summary(m, runs.primary) for m in runs.results],
        # Forecast runs: the persistence/physics reference is visible WHILE
        # choosing — CV numbers only, the test partition is still unread.
        "forecast": runs.forecast,
        "baselines": runs.baselines,
        "seal": (f"Ranked by mean {runs.primary} across cross-validation folds of the "
                 f"{len(runs.X_train):,} training rows. The {len(runs.X_test):,} test "
                 f"rows are still unread — they are read once, by the champion you "
                 f"select, and by nothing else."),
    }


def _summary(art: TrainArtifacts) -> dict:
    rep = art.report
    return {
        "run_id": rep.run_id,
        "evaluated": True,
        "problem_type": rep.problem_type.value,
        "primary_metric": rep.primary_metric,
        "best_model_id": rep.best_model_id,
        "cv_winner_id": rep.cv_winner_id,
        "selected_by": rep.selected_by,
        "positive_class": rep.positive_class,
        "positive_class_reason": rep.positive_class_reason,
        "best_holdout": rep.best.holdout,
        "leakage_guarantee": rep.leakage.guarantee.value,
        "leakage_warnings": rep.leakage.warnings,
        "narrative": rep.narrative,
        "feature_schema": art.feature_schema,
        "leaderboard": [
            {**_row_summary(m, rep.primary_metric),
             "holdout": m.holdout, "evaluated": bool(m.holdout)}
            for m in rep.leaderboard
        ],
        "decision_threshold": rep.decision_threshold,
        "calibrated": rep.calibrated,
        "split_strategy": rep.split_strategy,
        "feature_importance": rep.feature_importance,
        "evaluation": rep.evaluation,
        "forecast": rep.forecast,
        "baselines": rep.baselines,
    }


def current_columns(job_id: str) -> list[dict[str, str]]:
    """Columns (name + dtype) of a job's ACTIVE version — for the target picker."""
    from app.db.session import get_db
    from app.services.versioning_service import load_active_dataframe
    gen = get_db()
    db = next(gen)
    try:
        job = db.get(PipelineJob, job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found.")
        df = load_active_dataframe(job, db)
        return [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns]
    finally:
        try:
            next(gen)
        except StopIteration:
            pass
