"""Phase 2 of training: propose candidate models, scored against THIS dataset.

Nothing here asserts that a model is good; it computes how well each candidate's
known operating envelope matches the dataset's measured traits, and shows the
arithmetic. Two kinds of knowledge meet:

  * MODEL_PROFILES — practitioner knowledge about each ALGORITHM: how much data
    it needs before it beats simpler baselines, how it behaves when features
    outnumber rows, how its cost scales, whether it can weight a rare class.
    These are properties of the algorithms, documented per entry; they do not
    change with the dataset.

  * dataset_traits() — measurements of THIS dataset's TRAINING partition:
    rows, effective feature width after encoding, rows-per-feature, class
    balance, categorical mix.

score_candidate() combines them into an auditable score: a base from the
algorithm's tabular track record, plus a signed adjustment per matched factor,
each carrying the numbers that produced it. The recommended model is simply the
top scorer — there is no separate hand-picked default.

Two deliberate rules:

  1. Traits come from the TRAINING partition only. Choosing models by looking
     at statistics of the full dataset uses the test rows for a modelling
     decision — mild, but exactly the kind of thing the Phase-1 seal exists to
     prevent. The same shared split primitives produce the partition, so the
     rows scored here are the rows Phase 4 will fit on.

  2. Rows-per-feature is computed against the EXPANDED width — the matrix after
     one-hot/frequency encoding (mirroring trainer.build_finisher) — because
     that is the dimensionality the model actually sees. 30 raw columns hiding
     a 25-category city column is a 54-column problem, not a 30-column one.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from .types import ProblemType, TrainSpec
from .encoders import finisher_layout

# Shared finisher_layout also routes numeric text and bounded repeated categories.
_ONEHOT_CAP = 20


# --------------------------------------------------------------------------- #
# measured traits of the training partition
# --------------------------------------------------------------------------- #
def dataset_traits(X_train: pd.DataFrame, y_train: pd.Series,
                   problem: ProblemType) -> dict:
    """Everything the scoring needs, measured — no assumptions."""
    n_train = int(len(X_train))
    layout = finisher_layout(X_train, _ONEHOT_CAP)
    numeric_cols = layout["num"] + layout["parsed_num"]
    low_card = layout["cat"]
    high_card = layout["bounded_cat"] + layout["freq"]
    expanded = len(numeric_cols) + len(layout["freq"])
    expanded += sum(max(1, X_train[c].nunique(dropna=True)) for c in low_card)
    expanded += sum(max(1, min(256, X_train[c].nunique(dropna=True)))
                    for c in layout["bounded_cat"])

    n_features = int(X_train.shape[1])
    rows_per_feature = n_train / max(expanded, 1)

    minority = None
    n_classes = None
    if problem is not ProblemType.REGRESSION:
        counts = y_train.value_counts(normalize=True)
        n_classes = int(len(counts))
        minority = float(counts.min()) if len(counts) else None

    missing_share = float(X_train.isna().mean().mean()) if n_features else 0.0

    return {
        "n_train": n_train,
        "n_features": n_features,
        "expanded_width": int(expanded),
        "rows_per_feature": round(rows_per_feature, 1),
        "numeric_features": len(numeric_cols),
        "categorical_features": len(low_card) + len(high_card),
        "high_cardinality_features": len(high_card),
        "missing_share": round(missing_share, 4),
        "n_classes": n_classes,
        "minority_fraction": round(minority, 4) if minority is not None else None,
        "imbalanced": bool(minority is not None and minority < 0.20),
    }


# --------------------------------------------------------------------------- #
# algorithm profiles — properties of the ALGORITHMS, not of any dataset
# --------------------------------------------------------------------------- #
# prior          0-10: tabular track record. Gradient boosting sits at the top
#                (the consistent benchmark/competition winner on tabular data);
#                forests just behind; regularised linear the strong honest
#                baseline; distance/kernel/neural methods below — capable, but
#                rarely the best first pick on tabular problems.
# min_rows       below this many TRAINING rows the model is data-starved
#                relative to simpler baselines and the sample-size factor
#                penalises it on a log scale.
# cheap_rows     above this many rows fitting cost stops being negligible for
#                this algorithm (kernel SVMs are ~quadratic, KNN pays at
#                predict time, MLPs iterate many epochs); the cost factor
#                penalises on a log scale past it.
# wide           behaviour when rows-per-feature is small (p approaching n):
#                'good' = regularisation is built for it, 'ok' = tolerates,
#                'poor' = fragments or overfits.
# imbalance      'weighted' = class weights supported and wired in our builders,
#                'native' = additionally robust via ensembling/boosting,
#                'neutral' = no particular handling, 'poor' = degrades
#                (majority-vote neighborhoods, margin dominated by majority).
# small_bonus    True for models that remain honest on very small samples
#                (few parameters, strong bias) — they get a nudge when
#                n_train < 1000 instead of a starvation penalty.
_DEF = {"prior": 5.0, "min_rows": 300, "cheap_rows": 500_000, "wide": "ok",
        "imbalance": "neutral", "small_bonus": False}

MODEL_PROFILES: dict[str, dict] = {
    # boosting
    "gradient_boosting":      {"prior": 9.0, "min_rows": 500, "cheap_rows": 2_000_000,
                               "wide": "ok", "imbalance": "native"},
    "hist_gradient_boosting": {"prior": 8.5, "min_rows": 500, "cheap_rows": 2_000_000,
                               "wide": "ok", "imbalance": "native"},
    "xgboost":                {"prior": 9.0, "min_rows": 500, "cheap_rows": 2_000_000,
                               "wide": "ok", "imbalance": "native"},
    "lightgbm":               {"prior": 9.0, "min_rows": 500, "cheap_rows": 5_000_000,
                               "wide": "ok", "imbalance": "native"},
    "catboost":               {"prior": 8.5, "min_rows": 500, "cheap_rows": 1_000_000,
                               "wide": "ok", "imbalance": "native"},
    "adaboost":               {"prior": 6.0, "min_rows": 500, "cheap_rows": 200_000,
                               "wide": "ok", "imbalance": "neutral"},
    # forests & trees
    "random_forest":          {"prior": 8.0, "min_rows": 300, "cheap_rows": 500_000,
                               "wide": "poor", "imbalance": "weighted"},
    "extra_trees":            {"prior": 7.5, "min_rows": 300, "cheap_rows": 500_000,
                               "wide": "poor", "imbalance": "weighted"},
    "bagging":                {"prior": 6.0, "min_rows": 300, "cheap_rows": 200_000,
                               "wide": "poor", "imbalance": "neutral"},
    "decision_tree":          {"prior": 4.5, "min_rows": 200, "cheap_rows": 1_000_000,
                               "wide": "poor", "imbalance": "weighted", "small_bonus": True},
    # linear family — the honest baselines
    "linear":                 {"prior": 6.0, "min_rows": 30, "cheap_rows": 5_000_000,
                               "wide": "good", "imbalance": "neutral", "small_bonus": True},
    "logistic":               {"prior": 6.0, "min_rows": 30, "cheap_rows": 2_000_000,
                               "wide": "good", "imbalance": "weighted", "small_bonus": True},
    "linear_regression":      {"prior": 5.0, "min_rows": 30, "cheap_rows": 5_000_000,
                               "wide": "poor",  # OLS without regularisation blows up as p->n
                               "imbalance": "neutral", "small_bonus": True},
    "lasso":                  {"prior": 5.5, "min_rows": 30, "cheap_rows": 2_000_000,
                               "wide": "good", "imbalance": "neutral", "small_bonus": True},
    "elasticnet":             {"prior": 5.5, "min_rows": 30, "cheap_rows": 2_000_000,
                               "wide": "good", "imbalance": "neutral", "small_bonus": True},
    "ridge_classifier":       {"prior": 5.5, "min_rows": 30, "cheap_rows": 2_000_000,
                               "wide": "good", "imbalance": "weighted", "small_bonus": True},
    "sgd_classifier":         {"prior": 5.0, "min_rows": 5_000, "cheap_rows": 10_000_000,
                               "wide": "good", "imbalance": "weighted"},
    # margins, neighbours, bayes
    "svc":                    {"prior": 5.5, "min_rows": 300, "cheap_rows": 20_000,
                               "wide": "ok", "imbalance": "weighted"},
    "svr":                    {"prior": 5.5, "min_rows": 300, "cheap_rows": 20_000,
                               "wide": "ok", "imbalance": "neutral"},
    "linear_svc":             {"prior": 5.5, "min_rows": 300, "cheap_rows": 500_000,
                               "wide": "good", "imbalance": "weighted"},
    "linear_svr":             {"prior": 5.5, "min_rows": 300, "cheap_rows": 500_000,
                               "wide": "good", "imbalance": "neutral"},
    "knn":                    {"prior": 4.0, "min_rows": 300, "cheap_rows": 50_000,
                               "wide": "poor", "imbalance": "poor"},
    "gaussian_nb":            {"prior": 4.0, "min_rows": 50, "cheap_rows": 5_000_000,
                               "wide": "ok", "imbalance": "neutral", "small_bonus": True},
    "bernoulli_nb":           {"prior": 4.0, "min_rows": 50, "cheap_rows": 5_000_000,
                               "wide": "ok", "imbalance": "neutral", "small_bonus": True},
    # neural
    "neural_net":             {"prior": 4.5, "min_rows": 2_000, "cheap_rows": 100_000,
                               "wide": "poor", "imbalance": "neutral"},
}


def _profile(model_id: str) -> dict:
    """Known ids get their profile; unknown (custom) ids get the neutral one, so
    a user-supplied estimator is scored on the measurable factors only."""
    return {**_DEF, **MODEL_PROFILES.get(model_id, {})}


# --------------------------------------------------------------------------- #
# scoring — base from the algorithm, adjustments from the data, all shown
# --------------------------------------------------------------------------- #
def score_candidate(model_id: str, traits: dict) -> dict:
    """
    Suitability of one candidate for one dataset: 5–95, with the factor
    arithmetic attached. Deliberately the same auditable shape as the quality
    score — a number you can disagree with beats a number you must trust.
    """
    p = _profile(model_id)
    n = max(int(traits["n_train"]), 1)
    rpf = float(traits["rows_per_feature"])
    width = int(traits["expanded_width"])
    factors: list[dict] = []

    def add(name: str, effect: float, why: str):
        effect = round(float(effect), 1)
        if effect:
            factors.append({"factor": name, "effect": effect, "why": why})

    base = round(50 + 4 * (p["prior"] - 5), 1)

    # ── sample size ────────────────────────────────────────
    if n < p["min_rows"]:
        deficit = math.log10(p["min_rows"] / n)
        add("sample_size", -min(28.0, 6 + 18 * deficit),
            f"needs roughly {p['min_rows']:,}+ training rows to earn its "
            f"complexity; this split provides {n:,}")
    elif p["small_bonus"] and n < 1_000:
        add("sample_size", +6,
            f"few parameters and strong bias keep it honest at {n:,} rows, "
            f"where flexible models overfit")
    elif p["prior"] >= 8 and n >= 4 * p["min_rows"]:
        add("sample_size", +4,
            f"{n:,} training rows is comfortable territory for boosted/ensemble trees")

    # ── dimensionality (against the ENCODED width) ─────────
    if rpf < 10:
        tight = rpf < 2
        why = (f"~{rpf:g} rows per encoded feature ({n:,} rows / {width} columns "
               f"after encoding)")
        if p["wide"] == "good":
            add("dimensionality", +14 if tight else +10,
                why + " — regularisation is built for exactly this shape")
        elif p["wide"] == "poor":
            add("dimensionality", -18 if tight else -12,
                why + " — splits/neighbourhoods fragment when features rival rows")
        else:
            add("dimensionality", -6 if tight else -3,
                why + " — workable, but variance control gets harder")

    # ── class imbalance ────────────────────────────────────
    minority = traits.get("minority_fraction")
    if traits.get("imbalanced") and minority is not None:
        pct = f"{minority:.1%}"
        if p["imbalance"] == "native":
            add("imbalance", +5, f"minority class at {pct}: boosting reweights "
                                 f"hard examples every round")
        elif p["imbalance"] == "weighted":
            add("imbalance", +4, f"minority class at {pct}: class weights are "
                                 f"applied in this build")
        elif p["imbalance"] == "poor":
            add("imbalance", -8, f"minority class at {pct}: majority-dominated "
                                 f"neighbourhoods/margins swamp the rare class")

    # ── training cost ──────────────────────────────────────
    if n > p["cheap_rows"]:
        over = math.log10(n / p["cheap_rows"])
        add("compute_cost", -min(18.0, 4 + 10 * over),
            f"cost stops being negligible past ~{p['cheap_rows']:,} rows for "
            f"this algorithm; this split has {n:,}")

    # ── high-cardinality categoricals ──────────────────────
    hc = int(traits.get("high_cardinality_features") or 0)
    if hc:
        if p["wide"] == "poor" and model_id not in ("knn",):
            # tree family: frequency-encoded categories still give usable splits
            add("categoricals", +3,
                f"{hc} high-cardinality column(s) arrive frequency-encoded; "
                f"trees split on them directly")
        elif p["wide"] == "good":
            add("categoricals", -3,
                f"{hc} high-cardinality column(s) collapse to one frequency "
                f"number each — linear terms lose the category identities")

    score = base + sum(f["effect"] for f in factors)
    return {
        "model_id": model_id,
        "base": base,
        "factors": factors,
        "score": round(max(5.0, min(95.0, score)), 1),
    }


def estimate_cost(model_id: str, traits: dict) -> str:
    """A three-level fit-cost label from the same profile knowledge."""
    p = _profile(model_id)
    ratio = max(int(traits["n_train"]), 1) / p["cheap_rows"]
    if ratio >= 1:
        return "slow"
    if ratio >= 0.2:
        return "moderate"
    return "fast"


# --------------------------------------------------------------------------- #
# assembly: the full catalog, scored and ranked for this dataset
# --------------------------------------------------------------------------- #
def baseline_id(problem: ProblemType) -> str:
    return "linear" if problem is ProblemType.REGRESSION else "logistic"


def plan_candidates(X_train: pd.DataFrame, y_train: pd.Series,
                    problem: ProblemType) -> dict:
    """
    Score every catalog model against the training partition and rank them.

    Preselection policy (stated, because a default IS a decision):
      * the best AVAILABLE scorer from each of the top 3 FAMILIES, plus
      * the regularised linear baseline, always.
    One model per family, because three flavours of boosting agree with each
    other by construction — a comparison is only informative when the
    candidates can actually disagree. And the baseline is always in: if the
    ensembles cannot beat it, that is the most important thing the leaderboard
    can say. Unavailable models (missing optional install) are listed and
    scored but never preselected.
    """
    from .model_zoo import catalog_descriptors

    traits = dataset_traits(X_train, y_train, problem)
    catalog = catalog_descriptors(problem)
    base_id = baseline_id(problem)

    rows: list[dict] = []
    for group in catalog["groups"]:
        for m in group["models"]:
            scored = score_candidate(m["model_id"], traits)
            rows.append({
                "model_id": m["model_id"],
                "display_name": m["display_name"],
                "family": m["family"],
                "category": group["category"],
                "about": m["reason"],
                "available": bool(m["available"]),
                "requires": m["requires"],
                "score": scored["score"],
                "base": scored["base"],
                "factors": scored["factors"],
                "est_cost": estimate_cost(m["model_id"], traits),
                "is_baseline": m["model_id"] == base_id,
            })

    rows.sort(key=lambda r: (-r["score"], r["model_id"]))
    available = [r for r in rows if r["available"]]
    recommended = available[0]["model_id"] if available else None

    # One representative per family: the ranked walk keeps the first (highest)
    # scorer of each family until three distinct families are covered.
    family_picks: dict[str, str] = {}
    for r in available:
        if r["family"] not in family_picks:
            family_picks[r["family"]] = r["model_id"]
        if len(family_picks) == 3:
            break
    picked = set(family_picks.values())

    for r in rows:
        r["recommended"] = r["model_id"] == recommended
        r["preselected"] = r["available"] and (r["model_id"] in picked or r["is_baseline"])

    return {
        "traits": traits,
        "baseline_id": base_id,
        "recommended_id": recommended,
        "candidates": rows,
        "preselection_rule": (
            "The best scorer from each of the top 3 families is checked — one per "
            "family, because three flavours of boosting agree by construction — "
            "plus the regularised linear baseline, always: if nothing beats it, "
            "that is worth knowing more than any ensemble's score."
        ),
    }
