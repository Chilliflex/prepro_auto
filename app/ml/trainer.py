"""The training engine.

Flow (the order is the safety guarantee):

  detect problem + metric  ->  split FIRST  ->  build preprocessing  ->
  cross-validate each candidate on TRAIN (preprocessing re-fits per fold)  ->
  rank by the primary metric  [train_candidates: the test set is still unread]
  ->  select a champion (CV winner, or the user's pick)  ->  score it ONCE on
  the held-out TEST in the configuration that ships  [evaluate_champion]  ->
  bundle preprocessing + estimator into one Pipeline.

Why split before building preprocessing: target encoding, imputation stats and
scaler parameters must never see test rows. Inside a sklearn Pipeline,
cross-validation re-fits them on each training fold automatically.

Entry points:
  * STRICT          -> raw df + unfitted recipe (leakage-safe by construction)
  * TRUSTED_INPUT   -> a dataset the user calls "clean" (we add no target
                       encoding of our own, scan for obvious leaks, and warn)
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import metrics as M
from .encoders import FrequencyEncoder, NumericStringEncoder, finisher_layout
from .leakage import scan_for_leakage
from .model_zoo import candidates_for, custom_candidates, ranked_candidates
from .problem import class_balance, detect_problem_type, select_primary_metric
from .recipe import PreproRecipe
from .split import (
    choose_strategy,
    cv_splitter as _cv_splitter,        # one implementation, shared with the
    holdout_split as _holdout_split,    # Phase-1 preview so they cannot drift
    resolve_frame,
    time_sort_order,                    # same ordering the split used
)
from .forecast import (
    apply_forecast_spec,                # one implementation, shared with the
    ClipRegressor,                      # Phase-1 preview: the label, tail drop
    baseline_cv_scores,                 # and purge the preview shows are the
    baseline_holdout_scores,            # ones that train
)
from .tuning import (
    adapt_space,                        # one implementation, shared with the
    min_fold_train_size,                # Phase-3 plan so the search spaces and
    resolve_method,                     # methods it shows are the ones that run
    space_size,
)
from .types import (
    FoldScore,
    LeakageGuarantee,
    ModelResult,
    ProblemType,
    TrainReport,
    TrainSpec,
    higher_is_better,
)


@dataclass
class TrainArtifacts:
    """Everything a caller needs after training."""
    report: TrainReport
    pipeline: Pipeline                 # fitted best: preprocessing + estimator
    feature_schema: dict[str, str]     # input column -> dtype string
    classes: Optional[list]            # classification only
    recipe: Optional[PreproRecipe] = None   # STRICT runs: the exact recipe that trained


@dataclass
class CandidateRuns:
    """Phase 4's input: cross-validation is DONE and the test set is UNREAD.

    `results` carries CV scores only — holdout dicts are deliberately empty,
    because a leaderboard that shows every candidate's test score has spent the
    test set on the comparison. Selection happens on these numbers;
    `evaluate_champion` then reads the held-out rows exactly once, for the one
    model that ships.
    """
    spec: TrainSpec
    problem: ProblemType
    primary: str
    strategy: str
    results: list[ModelResult]         # ranked by CV primary; holdout empty
    fitted: dict[str, Pipeline]        # candidate pipelines, fit on TRAIN only
    pool: list                         # Candidate descriptors (builders, grids)
    make_prep: object                  # () -> unfitted preprocessing (per-fold refit)
    X: pd.DataFrame                    # all usable rows (for refit_on_full)
    y: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: object
    cv: object                         # the CV splitter selection used
    cv_kw: dict
    features: list[str]
    balance: Optional[dict]
    leak: object                       # LeakageReport
    n_rows: int
    run_id: str
    positive: object = None            # binary: the computed event class
    positive_reason: Optional[str] = None
    recipe: Optional[PreproRecipe] = None   # STRICT runs: the recipe being re-fit per fold
    forecast: Optional[dict] = None    # forecast runs: horizon/purge facts
    baselines: Optional[dict] = None   # forecast runs: persistence/physics CV scores
    test_times: object = None          # time-strategy runs: the test rows' timestamps


# --------------------------------------------------------------------------- #
# Preprocessing for the TRUSTED_INPUT path: never uses the target, so it can
# add no leakage of its own. Routing (OHE vs frequency) is structural only and
# is computed from the training split.
# --------------------------------------------------------------------------- #
def build_finisher(X_train: pd.DataFrame, high_card: int = 20) -> ColumnTransformer:
    layout = finisher_layout(X_train, high_card)
    numeric, low_card, hi_card = layout["num"], layout["cat"], layout["freq"]

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if low_card:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), low_card))
    if layout["parsed_num"]:
        transformers.append(("parsed_num", Pipeline([
            ("parse", NumericStringEncoder()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), layout["parsed_num"]))
    if layout["bounded_cat"]:
        transformers.append(("bounded_cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  max_categories=256, sparse_output=False)),
        ]), layout["bounded_cat"]))
    if hi_card:
        # frequency (NOT target) encoding — we refuse to introduce target leakage
        transformers.append(("freq", FrequencyEncoder(), hi_card))
    return ColumnTransformer(transformers=transformers, remainder="drop",
                             verbose_feature_names_out=False)


def train_candidates(
    df: pd.DataFrame,
    spec: TrainSpec,
    *,
    recipe: Optional[PreproRecipe] = None,
) -> CandidateRuns:
    """Phase 4, step 1: split, then cross-validate every candidate on TRAIN.

    Returns the ranked comparison with the test partition untouched — no
    candidate is scored on it, so the numbers a person selects from cannot
    have been shaped by the rows that will judge the final choice.
    """
    # Forecast runs: the SAME transform the Phase-1 preview applied (shared
    # function) — the shifted label, the dropped tail, and the purge the
    # preview disclosed are exactly what trains here.
    df, spec, forecast_info = apply_forecast_spec(df, spec)

    if spec.target not in df.columns:
        raise ValueError(f"Target column '{spec.target}' not found in data.")

    # Split keys (time / group) are NOT model features — they only decide how rows
    # are partitioned so the holdout + CV match how the data is generated. This
    # resolution is shared with the Phase-1 preview, so what the user approved
    # is exactly what trains here.
    data, X, y, groups_all, features, split_keys = resolve_frame(df, spec)

    problem = detect_problem_type(y, spec.problem_type)
    primary, _reason = select_primary_metric(problem, y, spec.business_goal, spec.primary_metric)
    balance = class_balance(y) if problem is not ProblemType.REGRESSION else None

    guarantee = LeakageGuarantee.STRICT if recipe is not None else LeakageGuarantee.TRUSTED_INPUT
    leak = scan_for_leakage(X, y, problem, guarantee)

    # ---- split FIRST, matching how the data is generated (time / group / random) ----
    strategy = choose_strategy(spec)
    X_train, X_test, y_train, y_test, groups_train = _holdout_split(
        X, y, groups_all, data, spec, problem, strategy
    )

    # ---- build preprocessing AFTER the split (re-fit per CV fold) ----
    if recipe is not None:
        make_prep = lambda: recipe.build_preprocessor(frame=X)   # STRICT: recipe replay, refit per fold
    else:
        finisher = build_finisher(X_train)              # TRUSTED: target-free finisher
        make_prep = lambda: finisher

    # The event class is decided BEFORE any scoring, from the training
    # partition's minority — so cross-validation, the decision threshold and
    # the final holdout all describe the same outcome (A3c). sklearn's string
    # scorers would otherwise assume pos_label=1 and crash on string labels.
    positive, positive_reason = (None, None)
    if problem is ProblemType.BINARY:
        positive, positive_reason = _positive_class(y_train)

    scorers = M.scorer_dict(problem, primary, positive=positive)
    cv = _cv_splitter(strategy, problem, y_train, groups_train, spec.cv_folds,
                      spec.random_state,
                      gap=(forecast_info or {}).get("purge_gap", 0))
    cv_kw = {"groups": groups_train} if strategy == "group" else {}
    tuning = (spec.tuning or "none").lower()

    # Phase-3 inputs, computed ONCE from the training partition: the measured
    # traits reshape each model's search space, and the smallest fold bounds
    # what is feasible (a k of 21 neighbours cannot run on a 16-row fold).
    if tuning != "none":
        from .candidates import dataset_traits
        traits = dataset_traits(X_train, y_train, problem)
        min_fold = min_fold_train_size(cv, X_train, y_train,
                                       groups_train if strategy == "group" else None,
                                       spec.cv_folds)

    pool, _rec = ranked_candidates(problem, len(data), len(features), spec.models)
    customs = custom_candidates(getattr(spec, "custom_models", None), problem)
    if customs:
        have = {c.model_id for c in pool}
        pool = pool + [c for c in customs if c.model_id not in have]
    if not pool:
        raise ValueError("No models selected to train. Pick at least one model.")
    fitted: dict[str, Pipeline] = {}
    results: list[ModelResult] = []
    for cand in pool:
        mr = ModelResult(model_id=cand.model_id, display_name=cand.display_name,
                         reason=cand.reason, family=cand.family)
        t0 = time.perf_counter()
        try:
            base = Pipeline([("prep", make_prep()), ("model", cand.builder(spec.random_state))])
            if tuning != "none" and cand.param_dist:
                # The SAME space adaptation and method resolution the Phase-3
                # plan showed — the plan is a promise, not an estimate.
                adapted = adapt_space(cand.model_id, cand.param_dist, traits, min_fold)
                method = resolve_method(tuning, space_size(adapted["space"]), spec.tuning_iter)
                mr.tuning_method = method["method"]
                search = _make_search(base, adapted["space"], method["method"],
                                      spec, scorers[primary], cv)
                search.fit(X_train, y_train, **cv_kw)
                est = search.best_estimator_
                mr.best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                res, bi = search.cv_results_, search.best_index_
                mr.cv[primary] = FoldScore(primary, float(res["mean_test_score"][bi]),
                                           float(res["std_test_score"][bi]))
            else:
                cvres = cross_validate(base, X_train, y_train, scoring=scorers, cv=cv,
                                       n_jobs=-1, error_score="raise", **cv_kw)
                for metric in scorers:
                    arr = cvres[f"test_{metric}"]
                    mr.cv[metric] = FoldScore(metric, float(np.mean(arr)), float(np.std(arr)))
                base.fit(X_train, y_train)
                est = base
            fitted[cand.model_id] = est
            # NO holdout here: scoring every candidate on the test rows would
            # spend the test set on the comparison. The champion alone is
            # evaluated, once, in evaluate_champion().
        except Exception as e:                          # a model failing must not sink the run
            mr.failed = f"{type(e).__name__}: {e}"
        mr.fit_seconds = round(time.perf_counter() - t0, 3)
        results.append(mr)

    ranked = _rank(results, primary)
    if not any(m.ok for m in ranked):
        detail = "; ".join(f"{m.display_name}: {m.failed}" for m in ranked if m.failed)
        raise RuntimeError(f"Every candidate model failed to train. {detail}")

    # Forecast baselines, scored on the SAME validation windows the models
    # were: persistence (predict y(t+H) = y(t)) always; a physics estimate
    # column when named. These are the reference every forecaster must beat.
    baselines = None
    if forecast_info and problem is ProblemType.REGRESSION:
        baselines = baseline_cv_scores(X_train, y_train, cv,
                                       forecast_info["baseline_columns"])

    # Time-strategy runs: the test rows' own timestamps, from the SAME
    # ordering the split used — the evaluation's over-time chart plots the
    # real clock, not row numbers.
    test_times = None
    if strategy == "time" and len(X_test):
        t_ordered = data[spec.time_column].iloc[time_sort_order(data, spec)]
        test_times = t_ordered.iloc[len(t_ordered) - len(X_test):].reset_index(drop=True)

    return CandidateRuns(
        spec=spec, problem=problem, primary=primary, strategy=strategy,
        results=ranked, fitted=fitted, pool=pool, make_prep=make_prep,
        X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        groups_train=groups_train, cv=cv, cv_kw=cv_kw,
        features=features, balance=balance, leak=leak,
        n_rows=len(data), run_id=uuid.uuid4().hex,
        positive=positive, positive_reason=positive_reason,
        recipe=recipe,
        forecast=forecast_info, baselines=baselines,
        test_times=test_times,
    )


def _positive_class(y_train: pd.Series):
    """The class binary ranking metrics treat as the event: the MINORITY of the
    training partition — computed, because 'which outcome is rare' is a fact of
    the data, where the old convention (last in sort order) was an accident of
    label spelling. Falls back to sort order when the classes are balanced."""
    counts = y_train.value_counts()
    if len(counts) != 2:
        return None, None
    total = int(counts.sum())
    if int(counts.iloc[0]) == int(counts.iloc[1]):
        pos = sorted(counts.index, key=str)[-1]
        return pos, (f"classes are exactly balanced ({int(counts.iloc[0]):,} rows each); "
                     f"'{pos}' (last in sort order) is reported as the positive class")
    pos = counts.idxmin()
    n_pos = int(counts.min())
    return pos, (f"'{pos}' is the minority class of the training partition "
                 f"({n_pos:,} of {total:,} rows, {n_pos / total:.1%}) — the rare "
                 f"outcome is the event the ranking metrics score")


def evaluate_champion(runs: CandidateRuns, model_id: Optional[str] = None) -> TrainArtifacts:
    """Phase 4, step 2 — and the ONLY step that reads the test partition.

    The champion (the CV winner by default, or the user's explicit pick) is
    evaluated once, in exactly the configuration that ships: tuned parameters
    plus the calibration wrapper when requested, fit on the training partition.
    Previously the uncalibrated CV fit was scored while a calibrated artifact
    shipped — two different models, one number claimed for both. Refit-on-full
    happens AFTER evaluation, the standard production practice (evaluate
    honestly, then use every row for the artifact).
    """
    spec, problem, primary = runs.spec, runs.problem, runs.primary
    ranked = runs.results
    winner = next(m.model_id for m in ranked if m.ok)
    champion = model_id or winner
    row = next((m for m in ranked if m.model_id == champion), None)
    if row is None:
        raise ValueError(f"'{champion}' is not among this run's candidates.")
    if not row.ok:
        raise ValueError(f"'{champion}' failed to train ({row.failed}) — pick another candidate.")

    # The same event class CV ranked by — computed once, in train_candidates.
    positive, positive_reason = runs.positive, runs.positive_reason

    calibrate = bool(spec.calibrate and problem is not ProblemType.REGRESSION)
    # Serve-time clipping (forecast runs): physical outputs live in
    # [clip_min, clip_max]. The clip is INSIDE the evaluated pipeline — the
    # configuration the test read judges is the configuration that ships.
    clip_active = bool(problem is ProblemType.REGRESSION
                       and (spec.clip_min is not None or spec.clip_max is not None))
    cand = next(c for c in runs.pool if c.model_id == champion)
    best_params = row.best_params

    def _model_step():
        m = cand.builder(spec.random_state)
        if best_params:
            try:
                m.set_params(**best_params)
            except Exception:  # noqa: BLE001
                pass
        if calibrate:
            method = "isotonic" if len(runs.y) >= 1000 else "sigmoid"   # isotonic needs more data
            return CalibratedClassifierCV(m, method=method, cv=3)
        if clip_active:
            return ClipRegressor(m, clip_min=spec.clip_min, clip_max=spec.clip_max)
        return m

    if calibrate or clip_active:
        eval_pipe = Pipeline([("prep", runs.make_prep()), ("model", _model_step())])
        eval_pipe.fit(runs.X_train, runs.y_train)
    else:
        eval_pipe = runs.fitted[champion]              # already fit on train, tuned

    # ---- the single read of the test partition ----
    row.holdout = M.holdout_metrics(problem, eval_pipe, runs.X_test, runs.y_test,
                                    positive=positive)

    # Forecast baselines share the SAME single test read: the persistence /
    # physics columns are scored on the same rows at the same moment, and the
    # champion's skill against each is computed right here — never later,
    # never from a second look.
    baselines = None
    if runs.baselines:
        baselines = baseline_holdout_scores(runs.X_test, runs.y_test,
                                            runs.baselines, row.holdout)

    # Decision threshold: OUT-OF-FOLD on train, on the same probability scale
    # as the shipped model (calibration included) — the test rows choose nothing.
    decision_threshold = (
        _best_threshold_oof(eval_pipe, runs.X_train, runs.y_train, runs.cv, runs.cv_kw,
                            positive=positive)
        if (spec.tune_threshold and problem is ProblemType.BINARY) else None)

    # ---- Phase 5: the evaluation detail, captured NOW — part of the same
    # single read. The UI's charts replay these stored numbers; nothing
    # touches the test partition after this function returns.
    from .evaluation import build_evaluation
    forecast_ctx = None
    if runs.forecast:
        src = runs.forecast["source_target"]
        forecast_ctx = {
            "horizon_steps": runs.forecast["horizon_steps"],
            "source_target": src,
            "times": runs.test_times,
            "persistence": (runs.X_test[src] if src in runs.X_test.columns
                            else None),
        }
    evaluation = build_evaluation(problem, eval_pipe, runs.X_test, runs.y_test,
                                  positive=positive,
                                  decision_threshold=decision_threshold,
                                  random_state=spec.random_state,
                                  forecast_ctx=forecast_ctx)

    # ---- permutation feature importance on the holdout (model-agnostic) ----
    feature_importance = (_perm_importance(eval_pipe, runs.X_test, runs.y_test,
                                           primary, spec.random_state)
                          if spec.importance else None)

    if spec.refit_on_full:
        best_pipe = Pipeline([("prep", runs.make_prep()), ("model", _model_step())])
        best_pipe.fit(runs.X, runs.y)
    else:
        best_pipe = eval_pipe

    model_step = best_pipe.named_steps["model"]
    # The model step may itself be a pipeline (scaled KNN/SVM, or the MLP's
    # scale+net). Take its last step as the underlying estimator for classes_.
    final_est = list(model_step.named_steps.values())[-1] if hasattr(model_step, "named_steps") else model_step
    classes = list(getattr(final_est, "classes_", [])) if problem is not ProblemType.REGRESSION else None

    report = TrainReport(
        spec=spec, problem_type=problem, primary_metric=primary,
        n_rows=runs.n_rows, n_features=len(runs.features), class_balance=runs.balance,
        leaderboard=ranked, best_model_id=champion, leakage=runs.leak,
        run_id=runs.run_id,
        split_strategy=runs.strategy, calibrated=calibrate,
        decision_threshold=decision_threshold, feature_importance=feature_importance,
        cv_winner_id=winner,
        selected_by="user" if model_id else "cv",
        positive_class=str(positive) if positive is not None else None,
        positive_class_reason=positive_reason,
        evaluation=evaluation,
        forecast=({**runs.forecast,
                   "clip": ({"min": spec.clip_min, "max": spec.clip_max}
                            if clip_active else None)}
                  if runs.forecast else None),
        baselines=baselines,
    )
    return TrainArtifacts(report=report, pipeline=best_pipe,
                          feature_schema={c: str(runs.X[c].dtype) for c in runs.features},
                          classes=classes, recipe=runs.recipe)


def train(
    df: pd.DataFrame,
    spec: TrainSpec,
    *,
    recipe: Optional[PreproRecipe] = None,
) -> TrainArtifacts:
    """One-shot convenience: compare on CV, auto-select the CV winner, evaluate
    it once. The two-step surface (train_candidates -> evaluate_champion)
    exists so a person can choose the champion BEFORE any test number is
    revealed; this wrapper keeps the notebook and upload paths working."""
    return evaluate_champion(train_candidates(df, spec, recipe=recipe))


def _best_threshold_oof(est, X_train, y_train, cv, cv_kw, positive=None) -> float:
    """The decision threshold on the positive-class probability that maximises
    F1 on OUT-OF-FOLD predictions over the TRAINING partition.

    Each fold's threshold candidates are scored on rows the fold's model never
    saw, and the test set plays no part at all — the Phase-1 seal ("the test
    rows choose nothing") applies to the threshold too. `positive` is the
    computed event class (the training minority); it defaults to sort order
    only when the caller has nothing better. Costs one extra fit of the best
    model per fold. Defaults to 0.5 when probabilities aren't available or the
    folds degenerate.
    """
    from sklearn.base import clone
    from sklearn.metrics import f1_score

    y_ser = pd.Series(y_train).reset_index(drop=True)
    Xr = X_train.reset_index(drop=True)
    oof_p, oof_y = [], []
    try:
        for tr, va in cv.split(Xr, y_ser, **cv_kw):
            if y_ser.iloc[tr].nunique() < 2:
                continue                       # a single-class fold cannot vote
            m = clone(est)
            m.fit(Xr.iloc[tr], y_ser.iloc[tr])
            classes = list(getattr(m, "classes_", []))
            if len(classes) != 2:
                continue
            pos = positive if positive in classes else classes[-1]
            p = m.predict_proba(Xr.iloc[va])[:, classes.index(pos)]
            oof_p.append(np.asarray(p))
            oof_y.append((np.asarray(y_ser.iloc[va]) == pos).astype(int))
    except Exception:  # noqa: BLE001 - no predict_proba, or a splitter quirk
        return 0.5
    if not oof_p:
        return 0.5
    p = np.concatenate(oof_p)
    yt = np.concatenate(oof_y)
    if yt.min() == yt.max():                   # out-of-fold rows saw one class
        return 0.5
    scored = [(f1_score(yt, (p >= t).astype(int), zero_division=0), float(t))
              for t in np.linspace(0.05, 0.95, 19)]
    return round(max(scored)[1], 3)


def _perm_importance(est, X_test, y_test, primary: str, rs: int,
                     top_k: int = 1000):
    """Permutation importance on the holdout: how much the primary metric drops
    when each INPUT column is shuffled. Model-agnostic and computed post-split,
    so it carries no leakage. EVERY input column is reported (top_k is a
    runaway cap, not a display choice) — the pruning flow needs the weak tail,
    which a top-20 cut would hide."""
    try:
        r = permutation_importance(est, X_test, y_test, n_repeats=5, random_state=rs,
                                   n_jobs=-1, scoring=M._SKLEARN_SCORING.get(primary))
    except Exception:  # noqa: BLE001
        return None
    cols = list(X_test.columns)
    rows = [{"feature": cols[i], "importance": float(r.importances_mean[i]),
             "std": float(r.importances_std[i])} for i in range(len(cols))]
    rows.sort(key=lambda d: d["importance"], reverse=True)
    return rows[:top_k]


def _make_search(pipe: Pipeline, param_dist: dict, strategy: str, spec: TrainSpec,
                 primary_scorer, cv):
    """Build a hyperparameter search over the estimator step. A single primary
    scorer + refit=True keeps cv_results_ uniform across strategies."""
    grid = {f"model__{k}": v for k, v in param_dist.items()}
    n_iter = max(1, int(spec.tuning_iter))
    if strategy == "grid":
        from sklearn.model_selection import GridSearchCV
        return GridSearchCV(pipe, grid, scoring=primary_scorer, refit=True, cv=cv, n_jobs=-1)
    if strategy == "halving":
        from sklearn.experimental import enable_halving_search_cv  # noqa: F401
        from sklearn.model_selection import HalvingRandomSearchCV
        return HalvingRandomSearchCV(pipe, grid, scoring=primary_scorer, refit=True, cv=cv,
                                     n_jobs=-1, random_state=spec.random_state, factor=3)
    if strategy == "optuna":
        try:
            import optuna
            from optuna.integration import OptunaSearchCV
            dists = {k: optuna.distributions.CategoricalDistribution(v) for k, v in grid.items()}
            return OptunaSearchCV(pipe, dists, n_trials=n_iter, scoring=primary_scorer,
                                  cv=cv, random_state=spec.random_state, refit=True)
        except Exception:
            pass   # optuna not installed -> fall back to randomized search
    from sklearn.model_selection import RandomizedSearchCV
    combos = 1
    for v in grid.values():
        combos *= max(1, len(v))
    return RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, combos), scoring=primary_scorer,
                              refit=True, cv=cv, n_jobs=-1, random_state=spec.random_state)


def _rank(results: list[ModelResult], primary: str) -> list[ModelResult]:
    hi = higher_is_better(primary)

    def key(m: ModelResult):
        if not m.ok or primary not in m.cv:
            return (1, 0.0)                              # failures sink to the bottom
        v = m.cv[primary].mean
        return (0, -v if hi else v)

    return sorted(results, key=key)
