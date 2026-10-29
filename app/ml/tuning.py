"""Phase 3 of training: plan the hyperparameter search, before it runs.

A search space is two kinds of knowledge meeting — the same shape as Phase 2:

  * the zoo's `param_dist` grids — ALGORITHM knowledge: which few parameters
    actually move each estimator, and the ranges practitioners search.
    They do not change with the dataset.

  * `adapt_space()` — MEASUREMENTS of this dataset's training partition
    reshaping those grids: a k of 21 neighbours is meaningless when a CV fold
    holds 16 rows; a (128, 64) network has more weights than a 300-row sample
    has examples; unlimited-depth boosted trees memorise small folds. Every
    adaptation is recorded with the numbers that produced it.

`resolve_method()` turns the requested strategy into the one that runs —
including "auto", which is not a preference but arithmetic: an exhaustive grid
is strictly better than sampling the same space whenever it costs no more fits.

The seal, same as Phase 1: `plan_tuning()` (the preview) and `trainer.train()`
call THESE functions with the same spec, so the spaces and methods the plan
shows are the spaces and methods the run uses. And the search only ever sees
cross-validation folds of the TRAINING partition — the test rows choose
nothing, hyperparameters included.
"""
from __future__ import annotations

import importlib.util
import math
from typing import Optional

import pandas as pd

from .types import ProblemType, TrainSpec

# Boosted-tree ids share one grid (learning_rate + max_depth); their depth rule
# differs from single/bagged trees, where an out-of-range depth is merely
# redundant with `None` rather than a memorisation risk.
_BOOSTED_IDS = {"gradient_boosting", "hist_gradient_boosting", "xgboost",
                "lightgbm", "catboost"}

# Below this many rows per CV fold, an UNBOUNDED tree inside boosting is a
# memorisation risk rather than a capacity option (each boosting round can fit
# the residuals of a small fold exactly).
_BOOSTED_UNLIMITED_DEPTH_MIN_FOLD = 1_000

# rows-per-encoded-feature below which the data is "wide" and regularisation
# strength deserves an extra decade in the search. Same threshold Phase 2's
# dimensionality factor uses, so the two phases agree on what "wide" means.
_WIDE_RPF = 10.0


def _optuna_available() -> bool:
    return importlib.util.find_spec("optuna") is not None


# --------------------------------------------------------------------------- #
# fold arithmetic
# --------------------------------------------------------------------------- #
def min_fold_train_size(splitter, X, y, groups=None, cv_folds: int = 5) -> int:
    """The SMALLEST number of rows any CV fit will see. Feasibility rules
    (k-neighbours, depths, network sizes) must hold for every fold, so the
    smallest one is the binding constraint. Computed from the real splitter."""
    try:
        kw = {"groups": groups} if groups is not None else {}
        sizes = [len(tr) for tr, _ in splitter.split(X, y, **kw)]
        if sizes:
            return max(1, min(sizes))
    except Exception:  # noqa: BLE001 - fall through to the arithmetic estimate
        pass
    return max(1, int(len(X) * (cv_folds - 1) / cv_folds))


def _mlp_weights(width: int, hidden: tuple) -> int:
    """Approximate trainable weights of an MLP: input->h1->...->output."""
    layers = [max(int(width), 1), *[int(h) for h in hidden], 1]
    return sum(layers[i] * layers[i + 1] + layers[i + 1] for i in range(len(layers) - 1))


# --------------------------------------------------------------------------- #
# the data-aware search space
# --------------------------------------------------------------------------- #
def adapt_space(model_id: str, base_space: dict, traits: dict,
                min_fold_train: int) -> dict:
    """
    Reshape an algorithm's standard grid to THIS training partition.

    Returns {"space": {param: values}, "notes": [{param, note}]}. Rules are
    deliberately few and each is a checkable claim about the data:

      * n_neighbors  — k must be < the smallest fold's rows; and k should grow
                       with n (≈ sqrt(n) is the standard heuristic), so large
                       data gets a larger option added.
      * max_depth    — boosted trees lose the unlimited option on small folds
                       (memorisation); single/bagged trees drop finite depths
                       that are indistinguishable from `None` at this row count.
      * hidden sizes — architectures with more weights than training rows are
                       dropped (more parameters than examples memorises).
      * alpha / C    — wide data (< 10 rows per encoded feature) gets one extra
                       decade of stronger regularisation to search.
      * max_features — all-features bagging is removed on wide data (correlated
                       trees compound the overfit regularisation would control).

    A parameter never comes back empty: if every value is infeasible, the
    nearest feasible one is substituted and the substitution is recorded.
    """
    n = max(int(traits["n_train"]), 1)
    rpf = float(traits["rows_per_feature"])
    width = max(int(traits["expanded_width"]), 1)

    space: dict = {}
    notes: list[dict] = []

    def note(param: str, text: str):
        notes.append({"param": param, "note": text})

    for key, values in base_space.items():
        vals = list(values)
        leaf = key.split("__")[-1]

        if leaf == "n_neighbors":
            feasible = [v for v in vals if int(v) < min_fold_train]
            dropped = [v for v in vals if int(v) >= min_fold_train]
            if dropped:
                note(key, f"k={dropped} dropped: every CV fit must have more rows "
                          f"than neighbours, and the smallest fold trains on "
                          f"{min_fold_train:,} rows")
            if not feasible:
                feasible = [max(1, min_fold_train - 1)]
                note(key, f"no standard k fits {min_fold_train:,}-row folds; "
                          f"substituting k={feasible[0]}")
            root = int(round(math.sqrt(n)))
            if root % 2 == 0:
                root += 1                      # odd k avoids ties in binary votes
            if root > max(feasible) and root < min_fold_train and root not in feasible:
                feasible = feasible + [root]
                note(key, f"k={root} (≈ sqrt of {n:,} training rows) added — "
                          f"neighbourhood size should grow with the data")
            vals = feasible

        elif leaf == "max_depth" and model_id in _BOOSTED_IDS:
            if None in vals and min_fold_train < _BOOSTED_UNLIMITED_DEPTH_MIN_FOLD:
                vals = [v for v in vals if v is not None] or [3]
                note(key, f"unlimited depth removed: boosted trees can memorise a "
                          f"fold of {min_fold_train:,} rows (threshold "
                          f"{_BOOSTED_UNLIMITED_DEPTH_MIN_FOLD:,})")

        elif leaf == "max_depth" and None in vals:
            # single / bagged trees: a finite depth whose balanced tree could not
            # be populated is just `None` again — searching it twice buys nothing.
            redundant = [v for v in vals if v is not None and (2 ** int(v)) > min_fold_train]
            if redundant and len(vals) - len(redundant) >= 1:
                vals = [v for v in vals if v not in redundant]
                note(key, f"depth {redundant} removed as redundant with unlimited: "
                          f"2^{redundant[0]} leaves cannot be filled from "
                          f"{min_fold_train:,} rows, so those trees grow "
                          f"identically to `None`")

        elif leaf == "hidden_layer_sizes":
            sized = [(h, _mlp_weights(width, tuple(h))) for h in vals]
            keep = [h for h, w in sized if w <= n]
            dropped = [(h, w) for h, w in sized if w > n]
            if dropped:
                if not keep:
                    smallest = min(sized, key=lambda t: t[1])
                    keep = [smallest[0]]
                    note(key, f"every architecture has more weights than the "
                              f"{n:,} training rows; keeping only the smallest, "
                              f"{tuple(smallest[0])} (≈{smallest[1]:,} weights)")
                    dropped = [d for d in dropped if d[0] != smallest[0]]
                for h, w in dropped:
                    note(key, f"{tuple(h)} dropped: ≈{w:,} weights for "
                              f"{n:,} training rows ({width} inputs after "
                              f"encoding) — more parameters than examples")
            vals = keep

        elif leaf == "alpha" and rpf < _WIDE_RPF:
            hi = max(v for v in vals)
            extra = hi * 10
            if extra not in vals:
                vals = vals + [extra]
                note(key, f"alpha={extra:g} added: only {rpf:g} rows per encoded "
                          f"feature — wide data often needs regularisation "
                          f"stronger than the standard range")

        elif leaf == "C" and rpf < _WIDE_RPF:
            lo = min(v for v in vals)
            extra = lo / 10
            if extra not in vals:
                vals = [extra] + vals
                note(key, f"C={extra:g} added: only {rpf:g} rows per encoded "
                          f"feature — smaller C (stronger regularisation) "
                          f"belongs in the search on wide data")

        elif leaf == "max_features" and rpf < _WIDE_RPF and 1.0 in vals and len(vals) > 1:
            vals = [v for v in vals if v != 1.0]
            note(key, f"max_features=1.0 removed: with {rpf:g} rows per encoded "
                      f"feature, trees given every feature are near-copies of "
                      f"each other — the ensemble loses the variance reduction "
                      f"it exists for")

        space[key] = vals

    return {"space": space, "notes": notes}


def space_size(space: dict) -> int:
    """Exhaustive combinations in a discrete space."""
    combos = 1
    for v in space.values():
        combos *= max(1, len(v))
    return combos


# --------------------------------------------------------------------------- #
# which search runs — computed, not preferred
# --------------------------------------------------------------------------- #
def resolve_method(requested: str, n_combos: int, budget: int,
                   optuna_ok: Optional[bool] = None) -> dict:
    """
    Map the requested strategy to the one that will actually run, with the
    reasoning attached. `n_settings` is how many parameter settings get
    evaluated (each costs one fit per CV fold); None marks an adaptive
    schedule whose fit count is not a simple product.
    """
    req = (requested or "none").lower()
    budget = max(1, int(budget))
    if optuna_ok is None:
        optuna_ok = _optuna_available()

    if req == "none":
        return {"method": "none", "n_settings": 0,
                "reason": "search disabled — the model trains with its build defaults"}

    if req == "auto":
        if n_combos <= budget:
            return {"method": "grid", "n_settings": n_combos,
                    "reason": f"{n_combos} combination(s) fit inside the budget of "
                              f"{budget} — an exhaustive grid costs no more fits "
                              f"than sampling and misses nothing"}
        return {"method": "random", "n_settings": budget,
                "reason": f"{n_combos} combinations exceed the budget of {budget} — "
                          f"a random sample of {budget} settings explores the "
                          f"space at fixed cost"}

    if req == "grid":
        return {"method": "grid", "n_settings": n_combos,
                "reason": f"exhaustive: all {n_combos} combination(s) are evaluated"}

    if req == "halving":
        return {"method": "halving", "n_settings": None,
                "reason": "successive halving: many settings start on a small row "
                          "budget and only the winners are promoted to the full "
                          "data — total fits follow the elimination schedule, "
                          "not settings × folds"}

    if req == "optuna":
        if optuna_ok:
            return {"method": "optuna", "n_settings": min(budget, n_combos),
                    "reason": f"Bayesian search: up to {min(budget, n_combos)} "
                              f"trial(s), each proposed from the results so far"}
        return {"method": "random", "n_settings": min(budget, n_combos),
                "reason": "optuna is not installed (`pip install optuna`) — "
                          "falling back to randomized search with the same budget"}

    # "random", and any unknown string the engine would also treat as randomized
    n = min(budget, n_combos)
    reason = (f"random sample of {n} of the {n_combos} combination(s)"
              if n < n_combos else
              f"budget of {budget} covers all {n_combos} combination(s) — sampled "
              f"without replacement, this evaluates the whole space")
    return {"method": "random", "n_settings": n, "reason": reason}


# --------------------------------------------------------------------------- #
# the plan payload
# --------------------------------------------------------------------------- #
def _display_value(v) -> str:
    if v is None:
        return "None (unlimited)"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(str(x) for x in v) + ")"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def plan_tuning(model_ids: list[str], X_train: pd.DataFrame, y_train: pd.Series,
                groups_train, problem: ProblemType, spec: TrainSpec) -> dict:
    """
    The search each selected model WILL get, priced in fits — computed from the
    same traits, the same splitter, and the same adaptation and method rules
    the trainer uses, without fitting anything.
    """
    from .candidates import baseline_id, dataset_traits
    from .model_zoo import catalog_descriptors, full_catalog
    from .split import choose_strategy, cv_splitter, _fold_sizes

    traits = dataset_traits(X_train, y_train, problem)
    strategy = choose_strategy(spec)
    splitter = cv_splitter(strategy, problem, y_train, groups_train,
                           spec.cv_folds, spec.random_state,
                           gap=int(getattr(spec, "forecast_horizon", None) or 0))
    folds = _fold_sizes(splitter, X_train, y_train, groups_train)
    n_folds = len(folds) or getattr(splitter, "n_splits", spec.cv_folds)
    min_fold = (min(f["train"] for f in folds) if folds
                else min_fold_train_size(splitter, X_train, y_train,
                                         groups_train, spec.cv_folds))

    by_id = {c.model_id: c for c in full_catalog(problem)}
    availability: dict[str, dict] = {}
    for group in catalog_descriptors(problem)["groups"]:
        for m in group["models"]:
            availability[m["model_id"]] = m
    base_id = baseline_id(problem)
    budget = max(1, int(spec.tuning_iter))
    requested = (spec.tuning or "none").lower()
    custom_configs = {c.get("id") or f"custom_{i+1}": c
                      for i, c in enumerate(spec.custom_models or [])}

    models: list[dict] = []
    total_fits = 0
    adaptive: list[str] = []
    for mid in model_ids:
        cand = by_id.get(mid)
        avail = availability.get(mid, {})
        row = {
            "model_id": mid,
            "display_name": (cand.display_name if cand else mid),
            "available": bool(avail.get("available", cand is not None)),
            "requires": avail.get("requires"),
            "is_baseline": mid == base_id,
        }
        if mid in custom_configs and cand is None:
            from .estimator_catalog import validate_custom_estimator
            custom = custom_configs[mid]
            try:
                check = validate_custom_estimator(custom["estimator"], custom.get("params") or {},
                    "regression" if problem.value == "regression" else "classification")
                row.update(available=True, display_name=check["name"] + " (custom)")
                reason = "Custom configuration uses your supplied parameters. It is cross-validated on TRAIN; no automatic search space is defined."
            except ValueError as e:
                row["available"] = False
                reason = str(e)
            row.update(tunable=False, method="none", n_settings=0, n_fits=0,
                       method_reason=reason, space=[], notes=[])
        elif cand is None:
            row.update({
                "tunable": False, "method": "none", "n_settings": 0, "n_fits": 0,
                "method_reason": "not in the catalog for this problem type — a "
                                 "custom estimator trains with exactly the "
                                 "parameters you gave it",
                "space": [], "notes": [],
            })
        elif not cand.param_dist:
            row.update({
                "tunable": False, "method": "none", "n_settings": 0, "n_fits": 0,
                "method_reason": "no search space is defined for this estimator — "
                                 "it trains once with its build defaults",
                "space": [], "notes": [],
            })
        else:
            adapted = adapt_space(mid, cand.param_dist, traits, min_fold)
            combos = space_size(adapted["space"])
            method = resolve_method(requested, combos, budget)
            n_settings = method["n_settings"]
            n_fits = (n_settings * n_folds) if n_settings else None
            if requested == "none":
                n_fits = 0
            if method["method"] == "halving":
                adaptive.append(mid)
            noted = {n["param"] for n in adapted["notes"]}
            row.update({
                "tunable": requested != "none",
                "method": method["method"],
                "method_reason": method["reason"],
                "n_settings": n_settings,
                "n_fits": n_fits,
                "n_combinations": combos,
                "space": [
                    {"param": k, "values": [_display_value(v) for v in vals],
                     "adapted": k in noted}
                    for k, vals in adapted["space"].items()
                ],
                "notes": adapted["notes"],
            })
            if n_fits:
                total_fits += n_fits
        models.append(row)

    return {
        "requested_method": requested,
        "budget": budget,
        "cv_folds": n_folds,
        "min_fold_train": min_fold,
        "traits": traits,
        "models": models,
        "total_fits": total_fits,
        "adaptive_models": adaptive,
        "seal": (
            "Every one of these fits happens inside cross-validation folds of the "
            f"{traits['n_train']:,} TRAINING rows. The test partition is not read "
            "by the search, the winner's refit, or the decision threshold — it is "
            "scored once, at the end, by the single winning model."
        ),
    }
