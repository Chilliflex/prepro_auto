"""Notebook bridge for the ML pipeline.

The developer-facing one-liner. It trains on the dataset you actually prepared:

    import prepro_auto

    # from a cleaning session — trains on your CURRENT cleaned data (the active
    # version: every stage, every transform, after undo/redo).
    session = prepro_auto.launch_file("Bengaluru_House_Data.csv")
    # ...clean in the workbench...
    res = session.train(target="price", business_goal="estimate house price")

    # Train a prepared DataFrame:
    res = prepro_auto.train(my_clean_df, target="price")

    print(res)                       # leaderboard + metric + guarantee
    res.predict({"location": "Whitefield", "total_sqft": 1200, "BHK": 2})
    res.export("model.joblib")       # bundled preprocessing + model

`session.train(...)` is attached by
`register_chaining()` — call it once where Session are defined
(see docs/INTEGRATION.md).

Why a session trains from the CLEANED active version, not the raw upload: that is
the dataset the user actually built — including columns created by Transform
steps (renames, merges, math) that a from-raw recipe cannot reproduce. Training
is TRUSTED-INPUT: the finishing steps re-fit inside each CV fold, cleaning the
user already applied is baked in, and we scan and warn for obvious leaks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

DataLike = Union[pd.DataFrame, str, Path, Any]   # Any = Session


class TrainResult:
    """Friendly wrapper around the trained artifacts."""

    def __init__(self, art):
        self._art = art
        self.report = art.report

    @property
    def best(self):
        return self.report.best

    @property
    def leakage(self):
        return self.report.leakage

    def contract(self) -> dict:
        """The model input contract, introspected from the SHIPPED artifact:
        every required raw column with dtype, the preprocessing branch it
        flows through inside the pipeline, and (when the run computed it)
        each column's permutation importance normalised 0–1."""
        from app.ml.contract import input_contract
        return input_contract(self._art)

    @property
    def leaderboard(self) -> pd.DataFrame:
        rep = self.report
        rows = []
        for m in rep.leaderboard:
            row = {"model": m.display_name, "ok": m.ok}
            if m.ok and rep.primary_metric in m.cv:
                row[f"cv_{rep.primary_metric}"] = round(m.cv[rep.primary_metric].mean, 4)
            for k, v in (m.holdout or {}).items():
                row[f"holdout_{k}"] = round(v, 4)
            row["fit_s"] = m.fit_seconds
            if m.failed:
                row["error"] = m.failed
            rows.append(row)
        return pd.DataFrame(rows)

    def predict(self, data: Union[dict, list[dict], pd.DataFrame]) -> Any:
        from app.ml.inference import predict_records
        if isinstance(data, dict):
            records = [data]
        elif isinstance(data, pd.DataFrame):
            records = data.to_dict(orient="records")
        else:
            records = list(data)
        bundle = {"pipeline": self._art.pipeline,
                  "meta": {"problem_type": self.report.problem_type.value,
                           "feature_schema": self._art.feature_schema}}
        return predict_records(bundle, records)

    def export(self, path: Union[str, Path], fmt: str = "joblib") -> Path:
        from app.ml.export import emit_scorer_script, save_bundle, save_onnx
        path = Path(path)
        if fmt == "joblib":
            return save_bundle(self._art, path)
        if fmt == "pipeline":
            bundle = save_bundle(self._art, path.with_suffix(".joblib"))
            return emit_scorer_script(self._art, str(bundle), path.with_suffix(".py"))
        if fmt == "onnx":
            import numpy as np
            sample = pd.DataFrame([{c: 0 for c in self._art.feature_schema}]).to_numpy().astype(np.float32)
            return save_onnx(self._art, path.with_suffix(".onnx"), sample)
        raise ValueError("fmt must be joblib | pipeline | onnx")

    def __repr__(self) -> str:
        rep = self.report
        head = (f"TrainResult({rep.problem_type.value}, metric={rep.primary_metric}, "
                f"guarantee={rep.leakage.guarantee.value})\n  best: {rep.best.display_name}\n")
        lines = []
        for m in rep.leaderboard:
            mark = "*" if m.model_id == rep.best_model_id else " "
            if not m.ok:
                lines.append(f"  {mark} {m.display_name}: FAILED"); continue
            cv = m.cv.get(rep.primary_metric)
            lines.append(f"  {mark} {m.display_name}: cv {rep.primary_metric}={cv.mean:.4f}" if cv
                         else f"  {mark} {m.display_name}")
        warn = ("\n  ! " + "\n  ! ".join(rep.leakage.warnings[:3])) if rep.leakage.warnings else ""
        nar = f"\n  {rep.narrative}" if rep.narrative else ""
        return head + "\n".join(lines) + warn + nar


# --------------------------------------------------------------------------- #
# Resolving the input into (df, recipe)
# --------------------------------------------------------------------------- #
def _resolve(data: DataLike, target: str, mode: str = "trusted"):
    """Return (dataframe, recipe_or_None) for the chosen training mode.

    Job-backed inputs (Session):
      * mode="trusted" (default) -> the CURRENT cleaned (active) frame, every
        engineered column included; the finishing steps re-fit per fold and a
        leakage scan warns (TRUSTED_INPUT).
      * mode="strict"  -> the RAW upload minus recipe-dropped columns, plus the
        compiled unfitted recipe: preprocessing re-fits inside every CV fold,
        so the STRICT guarantee is earned — but columns created by Transform
        steps or notebook edits do not exist there.

    Bare frames / file paths are always trusted (there is no recipe to replay).
    """
    job_id = getattr(data, "job_id", None)
    if job_id:
        from app.db.session import get_db
        from app.services.ml_service import _mode_frame, load_recipe
        db_gen = get_db(); db = next(db_gen)
        try:
            if mode == "strict":
                frame = _mode_frame(job_id, db, "strict", target)
                return frame, load_recipe(job_id, db, target)
            return _mode_frame(job_id, db, "trusted", target), None
        finally:
            try:
                next(db_gen)
            except StopIteration:
                pass
    if isinstance(data, pd.DataFrame):
        return data, None
    if isinstance(data, (str, Path)):
        return _read_any(Path(data)), None
    raise TypeError("train() accepts a Session, a DataFrame, or a file path.")


def _read_any(path: Path) -> pd.DataFrame:
    """Use the product's tolerant reader so encodings 'just work'."""
    try:
        from app.services.file_reader import read_dataframe
        return read_dataframe(path.read_bytes(), path.suffix.lstrip(".").lower())
    except Exception:
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path, encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def train(
    data: DataLike,
    target: str,
    *,
    business_goal: Optional[str] = None,
    problem: Optional[str] = None,
    metric: Optional[str] = None,
    models: Optional[list[str]] = None,
    features: Optional[list[str]] = None,
    test_size: float = 0.2,
    cv: int = 5,
    explain: bool = False,
    refit_on_full: bool = True,
    # hyperparameter search: "none" | "random" | "grid" | "halving" | "optuna"
    tuning: str = "none",
    tuning_iter: int = 25,
    # b6+ real-world rigor
    time_column: Optional[str] = None,
    group_column: Optional[str] = None,
    calibrate: bool = False,
    importance: bool = False,
    tune_threshold: bool = False,
    # "trusted" trains the prepared frame as-is (scan + warn); "strict" replays
    # the cleaning recipe from the RAW upload, re-fit inside every fold
    # (job-backed inputs only — a bare frame has no recipe to replay).
    mode: str = "trusted",
    # Forecasting (T7): predict the target `forecast_horizon` steps AHEAD.
    # Needs time_column; persistence is always scored as a baseline,
    # forecast_baseline_col adds a physics estimate, clip_min/max bound the
    # champion's predictions inside the shipped pipeline.
    forecast_horizon: Optional[int] = None,
    forecast_baseline_col: Optional[str] = None,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> TrainResult:
    from app.ml import train as _engine_train
    from app.ml.types import ProblemType, TrainSpec

    df, recipe = _resolve(data, target, mode=mode)
    spec = TrainSpec(
        target=target, feature_columns=features, business_goal=business_goal,
        problem_type=ProblemType(problem) if problem else None,
        primary_metric=metric, models=models, test_size=test_size,
        cv_folds=cv, explain=explain, refit_on_full=refit_on_full,
        tuning=tuning, tuning_iter=tuning_iter,
        time_column=time_column, group_column=group_column,
        calibrate=calibrate, importance=importance, tune_threshold=tune_threshold,
        forecast_horizon=forecast_horizon,
        forecast_baseline_col=forecast_baseline_col,
        clip_min=clip_min, clip_max=clip_max,
    )
    return TrainResult(_engine_train(df, spec, recipe=recipe))


def train_horizons(data: DataLike, target: str, horizons: list[int],
                   **kwargs) -> pd.DataFrame:
    """
    Skill-vs-lead-time: one SEALED run per horizon (same spec otherwise),
    returning a frame of the champion's holdout metrics and its skill against
    persistence at each horizon. Each run reads its own test partition
    exactly once — this is N honest runs side by side, not one test set
    reused N times.

        curve = prepro_auto.train_horizons(df, "power_kw",
                                           horizons=[1, 4, 16, 96],
                                           time_column="ts")
    """
    rows = []
    for h in horizons:
        res = train(data, target, forecast_horizon=int(h), **kwargs)
        rep = res.report
        hold = rep.best.holdout or {}
        base = (rep.baselines or {}).get("persistence") or {}
        row = {
            "horizon_steps": int(h),
            "champion": rep.best_model_id,
            **{f"holdout_{k}": v for k, v in hold.items()},
        }
        if base.get("holdout"):
            row["persistence_rmse"] = base["holdout"]["rmse"]
            row["persistence_mae"] = base["holdout"]["mae"]
        for m, v in (base.get("champion_skill") or {}).items():
            row[f"skill_vs_persistence_{m}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def list_models(task: str = "classification") -> pd.DataFrame:
    """Every model id you can pass to ``train(..., models=[...])``, grouped by
    category — the notebook equivalent of the workbench's searchable picker.

        prepro_auto.list_models()             # classifiers
        prepro_auto.list_models("regression") # regressors

    Columns: id, name, category, recommended (a curated default), needs_install
    (the optional pip extra, if any) and available (whether it's installed).
    """
    from app.ml.model_zoo import catalog_descriptors
    from app.ml.types import ProblemType
    pm = ProblemType.REGRESSION if str(task).lower().startswith("reg") else ProblemType.BINARY
    rows = []
    for g in catalog_descriptors(pm)["groups"]:
        for m in g["models"]:
            rows.append({
                "id": m["model_id"], "name": m["display_name"], "category": g["category"],
                "recommended": m["builtin"], "needs_install": m["requires"] or "",
                "available": m["available"],
            })
    return pd.DataFrame(rows)


def register_chaining(*classes: type) -> None:
    """Attach `.train(target=..., ...)` to Session.

        from prepro_auto._ml import register_chaining
        register_chaining(Session)
    """
    def _method(self, target: str, **kw):
        return train(self, target, **kw)

    for cls in classes:
        setattr(cls, "train", _method)
