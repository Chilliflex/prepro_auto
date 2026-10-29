"""Notebook bridge for the PHASED training workflow — the web workbench's
five phases and the AI planner, callable from a session:

    session = prepro_auto.launch_file("data.csv")

    session.plan_split("churned")                  # Phase 1: the exact split, nothing fit
    session.candidates("churned")                  # Phase 2: catalog scored for THIS data
    session.plan_tuning("churned",
                        models=["gradient_boosting", "logistic"])   # Phase 3

    cmp = session.compare("churned",
                          models=["gradient_boosting", "logistic"]) # Phase 4: CV only
    cmp.leaderboard                                # no test numbers exist yet
    res = cmp.select()                             # Phase 5: the SINGLE test read
    res.predict({...}); res.export("model.joblib")

    plan = session.ai_plan("catch the rare churners")   # C1: LLM plans, engine runs
    cmp = plan.compare()                                # ...through the same phases

Everything calls the same service layer the web UI calls — same guards, same
seals: the comparison is cross-validation only, the champion's evaluation is
the one read of the test partition, and a second `select()` on the same
comparison is refused because the test set has been spent.
"""
from __future__ import annotations

from typing import Any, Optional

import pandas as pd


def _db_scope():
    from app.notebook import _DbScope
    return _DbScope()


def _spec(target: str, **kw):
    from app.ml.types import TrainSpec
    return TrainSpec(target=target, **kw)


# --------------------------------------------------------------------------- #
# result wrappers — printable, honest, with the full payload a getattr away
# --------------------------------------------------------------------------- #
class SplitPlan:
    """Phase 1: the split the run will use. Nothing was fit to produce this."""

    def __init__(self, data: dict):
        self.data = data

    def __repr__(self) -> str:
        d, R = self.data, self.data["rows"]
        cv = d["cross_validation"]
        lines = [
            f"SplitPlan({d['strategy']}, {d['problem_type']}, metric={d['primary_metric']})",
            f"  rows:  {R['train']:,} train / {R['test']:,} test of {R['usable']:,} usable"
            + (f" ({R['dropped_missing_target']:,} dropped: missing target)"
               if R.get("dropped_missing_target") else ""),
            f"  cv:    {cv['actual_folds']} folds ({cv['splitter']})",
            f"  why:   {d['strategy_reason']}",
            f"  metric:{d['metric_reason']}",
            f"  leak:  {d['leakage']['guarantee']} — {len(d['leakage']['suspicious_features'])} suspicious feature(s)",
        ]
        for w in d.get("warnings", []):
            lines.append(f"  ! {w}")
        lines.append("  sealed: the test rows are read once, at the end, by the champion only")
        return "\n".join(lines)


class Candidates:
    """Phase 2: the catalog scored against the TRAINING partition."""

    def __init__(self, data: dict):
        self.data = data

    @property
    def df(self) -> pd.DataFrame:
        rows = []
        for c in self.data["candidates"]:
            rows.append({
                "model": c["model_id"], "score": c["score"], "family": c["family"],
                "cost": c["est_cost"], "recommended": c["recommended"],
                "preselected": c["preselected"], "available": c["available"],
                "why": "; ".join(f"{f['effect']:+g} {f['why']}" for f in c["factors"][:2]),
            })
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        d = self.data
        t = d["traits"]
        head = (f"Candidates({d['problem_type']}, metric={d['primary_metric']}, "
                f"mode={d['training_mode']})\n"
                f"  scored on {t['n_train']:,} TRAINING rows · {t['n_features']} features "
                f"→ {t['expanded_width']} after encoding\n")
        lines = []
        for c in d["candidates"][:10]:
            mark = "*" if c["recommended"] else ("+" if c["preselected"] else " ")
            lines.append(f"  {mark} {c['model_id']:<24} {c['score']:>5}  ({c['est_cost']} fit)")
        more = len(d["candidates"]) - 10
        tail = f"\n  ... and {more} more (see .df)" if more > 0 else ""
        return head + "\n".join(lines) + tail + "\n  (* recommended, + preselected; .df for factors)"


class TuningPlan:
    """Phase 3: the search each model gets, priced in fits."""

    def __init__(self, data: dict):
        self.data = data

    @property
    def df(self) -> pd.DataFrame:
        rows = []
        for m in self.data["models"]:
            rows.append({
                "model": m["model_id"], "method": m["method"],
                "settings": m["n_settings"], "fits": m["n_fits"],
                "adapted_params": sum(1 for p in m.get("space", []) if p["adapted"]),
                "why": m["method_reason"],
            })
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        d = self.data
        lines = [f"TuningPlan(method={d['requested_method']}, budget={d['budget']}, "
                 f"{d['cv_folds']} folds, smallest fold trains on {d['min_fold_train']:,} rows)"]
        for m in d["models"]:
            fits = "adaptive" if m["n_fits"] is None else m["n_fits"]
            lines.append(f"  {m['model_id']:<24} {m['method']:<7} fits={fits}")
            for n in m.get("notes", []):
                lines.append(f"      - {n['note']}")
        if d.get("total_fits"):
            lines.append(f"  total: {d['total_fits']} fits")
        lines.append(f"  {d['seal']}")
        return "\n".join(lines)


class Comparison:
    """Phase 4: candidates compared by CROSS-VALIDATION ONLY.

    No test number exists yet — `.leaderboard` cannot leak what was never
    computed. `.select()` evaluates the champion once (the CV winner unless you
    name another candidate); a second select is refused, because evaluating a
    different model against the same rows would turn the test set into a
    validation set.
    """

    def __init__(self, summary: dict):
        self._s = summary
        self.run_id = summary["run_id"]
        self.cv_winner_id = summary["cv_winner_id"]

    @property
    def leaderboard(self) -> pd.DataFrame:
        primary = self._s["primary_metric"]
        rows = []
        for m in self._s["leaderboard"]:
            cv = (m.get("cv") or {}).get(primary)
            rows.append({
                "model": m["model_id"],
                f"cv_{primary}": round(cv["mean"], 4) if cv else None,
                "std": round(cv["std"], 4) if cv else None,
                "fit_s": m["fit_seconds"], "tuning": m.get("tuning_method"),
                "params": m.get("best_params"), "error": m.get("failed"),
            })
        return pd.DataFrame(rows)

    def select(self, model_id: Optional[str] = None):
        """Evaluate the champion — the single read of this run's test rows."""
        from app.services import ml_service
        from prepro_auto._ml import TrainResult
        out = ml_service.select_champion(self.run_id, model_id)
        return TrainResult(ml_service.get_run(out["run_id"]))

    def __repr__(self) -> str:
        s = self._s
        primary = s["primary_metric"]
        lines = [f"Comparison({s['problem_type']}, metric={primary}, "
                 f"mode={s.get('training_mode', '?')}) — CV ONLY, test unread"]
        for m in s["leaderboard"]:
            mark = "*" if m["model_id"] == self.cv_winner_id else " "
            if m.get("failed"):
                lines.append(f"  {mark} {m['model_id']}: FAILED ({m['failed']})")
                continue
            cv = (m.get("cv") or {}).get(primary)
            val = f"{cv['mean']:.4f} ± {cv['std']:.4f}" if cv else "—"
            lines.append(f"  {mark} {m['model_id']:<24} {val}")
        lines.append(f"  {s['seal']}")
        lines.append("  .select() confirms the CV winner (*); .select('model_id') overrides")
        return "\n".join(lines)


class AIPlan:
    """C1: the AI's proposal, validated field-by-field by the server.

    `.compare()` runs it through the ordinary phases (CV first, then your
    `.select()`); `.train()` is the one-shot path (CV winner auto-selected).
    The AI computed none of the numbers either way.
    """

    def __init__(self, payload: dict, session: Any):
        self.data = payload
        self._session = session

    @property
    def ok(self) -> bool:
        return bool(self.data.get("ok"))

    def _kwargs(self) -> dict:
        if not self.ok:
            raise RuntimeError(f"No usable plan: {self.data.get('reason')}")
        p = self.data["plan"]
        return dict(
            target=p["target"], goal=p["business_goal"] or None,
            time_column=p["time_column"], group_column=p["group_column"],
            test_size=p["test_size"], cv_folds=p["cv_folds"],
            models=p["models"], tuning=p["tuning"], tuning_iter=p["tuning_iter"],
            calibrate=p["calibrate"], tune_threshold=p["tune_threshold"],
            importance=p["importance"], mode=p["training_mode"],
        )

    def compare(self) -> "Comparison":
        return self._session.compare(**self._kwargs())

    def train(self):
        kw = self._kwargs()
        kw["selection"] = "cv"
        return self._session.compare(**kw)

    def __repr__(self) -> str:
        d = self.data
        if not self.ok:
            return f"AIPlan(unusable)\n  {d.get('reason')}"
        p, dv, R = d["plan"], d["derived"], d.get("reasons", {})
        split = (f"time on {p['time_column']}" if p["time_column"]
                 else f"group on {p['group_column']}" if p["group_column"] else "random")
        lines = [
            f"AIPlan(target={p['target']}, {dv['problem_type']}, mode={p['training_mode']})",
            f"  goal → metric: {p['business_goal']!r} → {dv['primary_metric']} "
            f"(derived by the engine, not the AI)",
            f"  split: {split} · test {p['test_size']} · {p['cv_folds']} folds "
            f"→ {dv['rows']['train']:,} train / {dv['rows']['test']:,} test",
            f"  models: {', '.join(p['models'])}",
            f"  tuning: {p['tuning']} (budget {p['tuning_iter']})",
        ]
        for k in ("target", "split", "models", "tuning"):
            if R.get(k):
                lines.append(f"    {k}: {R[k]}")
        for a in d.get("adjustments", []):
            lines.append(f"  ! validator: {a}")
        for mid, why in d.get("model_reasons", {}).items():
            lines.append(f"    {mid}: {why}")
        for g in d.get("setting_guidance", []):
            lines.extend([f"  {g['setting']}: {g['why']}",
                          f"    increase when: {g['increase_when']}",
                          f"    decrease when: {g['decrease_when']}"])
        for advice in dv.get("preparation_warnings", []) + d.get("preparation_advice", []):
            lines.append(f"  preparation to review: {advice}")
        for model in (dv.get("tuning_plan") or {}).get("models", []):
            space = (", ".join(f"{s['param']}={s['values']}" for s in model.get("space", []))
                     if model.get("tunable") else "defaults (no parameter search)")
            lines.append(f"  engine search {model['model_id']} ({model['method']}): {space or 'defaults'}")
        lines.append("  .compare() runs the phases (CV first, you pick); .train() is one-shot")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# the Session methods
# --------------------------------------------------------------------------- #
def _plan_split(self, target: str, *, mode: str = "trusted", time_column: Optional[str] = None,
                group_column: Optional[str] = None, test_size: float = 0.2,
                cv_folds: int = 5, seed: int = 42, goal: Optional[str] = None) -> SplitPlan:
    """Phase 1: preview the exact split a run would use — nothing is fit."""
    from app.services import ml_service
    spec = _spec(target, time_column=time_column, group_column=group_column,
                 test_size=test_size, cv_folds=cv_folds, random_state=seed,
                 business_goal=goal)
    with _db_scope() as db:
        return SplitPlan(ml_service.split_preview_from_job(self.job_id, spec, db, mode))


def _candidates(self, target: str, *, mode: str = "trusted", goal: Optional[str] = None,
                time_column: Optional[str] = None, group_column: Optional[str] = None,
                test_size: float = 0.2, cv_folds: int = 5, seed: int = 42) -> Candidates:
    """Phase 2: every catalog model scored against the training partition."""
    from app.services import ml_service
    spec = _spec(target, business_goal=goal, time_column=time_column,
                 group_column=group_column, test_size=test_size,
                 cv_folds=cv_folds, random_state=seed)
    with _db_scope() as db:
        return Candidates(ml_service.candidates_from_job(self.job_id, spec, db,
                                                         training_mode=mode))


def _plan_tuning(self, target: str, *, models: Optional[list[str]] = None,
                 tuning: str = "auto", budget: int = 25, mode: str = "trusted",
                 goal: Optional[str] = None, time_column: Optional[str] = None,
                 group_column: Optional[str] = None, test_size: float = 0.2,
                 cv_folds: int = 5, seed: int = 42) -> TuningPlan:
    """Phase 3: the search each selected model gets, priced in fits."""
    from app.services import ml_service
    spec = _spec(target, models=models, tuning=tuning, tuning_iter=budget,
                 business_goal=goal, time_column=time_column,
                 group_column=group_column, test_size=test_size,
                 cv_folds=cv_folds, random_state=seed)
    with _db_scope() as db:
        return TuningPlan(ml_service.tuning_plan_from_job(self.job_id, spec, db,
                                                          training_mode=mode))


def _compare(self, target: str, *, models: Optional[list[str]] = None,
             mode: str = "trusted", goal: Optional[str] = None,
             time_column: Optional[str] = None, group_column: Optional[str] = None,
             test_size: float = 0.2, cv_folds: int = 5, seed: int = 42,
             tuning: str = "none", tuning_iter: int = 25,
             calibrate: bool = False, tune_threshold: bool = False,
             importance: bool = False, refit_on_full: bool = True,
             selection: str = "manual"):
    """Phase 4: train the candidates and compare on CROSS-VALIDATION ONLY.

    Returns a Comparison whose leaderboard carries no test numbers (none
    exist); call `.select()` for the single test read. `selection="cv"`
    collapses both steps: the CV winner is auto-selected and evaluated once,
    returning a TrainResult directly.
    """
    from app.services import ml_service
    from prepro_auto._ml import TrainResult
    spec = _spec(target, models=models, business_goal=goal,
                 time_column=time_column, group_column=group_column,
                 test_size=test_size, cv_folds=cv_folds, random_state=seed,
                 tuning=tuning, tuning_iter=tuning_iter, calibrate=calibrate,
                 tune_threshold=tune_threshold, importance=importance,
                 refit_on_full=refit_on_full)
    with _db_scope() as db:
        out = ml_service.train_from_session(self.job_id, spec, db,
                                            training_mode=mode, selection=selection)
    if selection == "cv":
        return TrainResult(ml_service.get_run(out["run_id"]))
    return Comparison(out)


def _ai_plan(self, instruction: str, *, target: str | None = None) -> AIPlan:
    """C1: describe the goal; the AI plans, the server validates every field,
    and the plan runs through the ordinary phases only when YOU call
    `.compare()` or `.train()` on it."""
    from app.services import ml_ai_service
    with _db_scope() as db:
        payload = ml_ai_service.propose_training_plan(self.job_id, db, instruction, target)
    return AIPlan(payload, self)


def register_phases(*classes: type) -> None:
    """Attach the phased training methods to Session (and anything job-backed)."""
    for cls in classes:
        cls.plan_split = _plan_split
        cls.candidates = _candidates
        cls.plan_tuning = _plan_tuning
        cls.compare = _compare
        cls.ai_plan = _ai_plan
