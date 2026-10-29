"""Phase 1 of training: partition the rows, before anything is fit.

The split is the first thing that happens and the one decision every later
number depends on, so it lives in its own module and is computed exactly once.
`plan_split()` (the preview the UI renders) and `train()` call the SAME
functions with the same spec and the same seed, which is what makes the preview
a promise rather than an estimate: what you approve is what runs.

Three strategies, each matching a way data is generated:

  random  - stratified shuffle. Correct only when rows are independent.
  time    - sort by a time column and hold out the LAST fraction, so no future
            row is ever used to predict a past one.
  group   - keep every group (a customer, a store, a patient) wholly on one
            side, so the model cannot memorise an entity in train and be
            rewarded for recognising it in test.

Getting this wrong is the most expensive mistake in the whole pipeline: a
random split on temporal data reports a score the model will never reproduce in
production, and nothing downstream can detect it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from .types import ProblemType, TrainSpec


# --------------------------------------------------------------------------- #
# the primitives — shared verbatim with trainer.train()
# --------------------------------------------------------------------------- #
def choose_strategy(spec: TrainSpec) -> str:
    """Time beats group beats random: an explicit time column is the strongest
    statement about how rows are ordered, so it wins."""
    if spec.time_column:
        return "time"
    if spec.group_column:
        return "group"
    return "random"


def cv_splitter(strategy, problem, y_train, groups_train, cv_folds, rs, gap=0):
    """The cross-validation splitter that matches how rows are generated.

    `gap` (forecast runs): rows excluded between each fold's train and its
    validation window — a training row's label lives `horizon` steps in its
    future, so without the gap the last rows of every fold's train carry
    labels from inside the very window that scores them."""
    if strategy == "time":
        return TimeSeriesSplit(n_splits=max(2, min(cv_folds, len(y_train) - 1)),
                               gap=int(gap or 0))
    if strategy == "group":
        n_groups = int(pd.Series(groups_train).nunique())
        n = max(2, min(cv_folds, n_groups))
        if problem is ProblemType.REGRESSION:
            return GroupKFold(n_splits=n)
        # Classification: keep groups whole AND preserve class proportions per
        # fold. Plain GroupKFold can hand a fold almost none of a rare class,
        # making that fold's score noise for imbalanced targets.
        return StratifiedGroupKFold(n_splits=n)
    if problem is ProblemType.REGRESSION:
        return KFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    min_class = int(y_train.value_counts().min())
    return StratifiedKFold(n_splits=max(2, min(cv_folds, min_class)), shuffle=True, random_state=rs)


def time_sort_order(data, spec):
    """The chronological row order of a time-strategy run — ONE implementation,
    used by the holdout split and by anyone needing the matching timestamps
    (e.g. the evaluation's actual-vs-predicted-over-time series)."""
    tcol = data[spec.time_column]
    key = pd.to_datetime(tcol, errors="coerce", format="mixed")
    if key.isna().all():
        key = pd.to_numeric(tcol, errors="coerce")
    ranks = key.rank(method="first", na_option="bottom").to_numpy()
    return np.argsort(ranks, kind="stable")


def holdout_split(X, y, groups_all, data, spec, problem, strategy):
    """Carve out the test set. Returns (X_train, X_test, y_train, y_test, groups_train).

    * time  -> sort by the time column, hold out the LAST test_size fraction
               (no future row ever lands in train).
    * group -> GroupShuffleSplit so no entity (customer/store) straddles the split.
    * random-> stratified random split.
    """
    rs = spec.random_state
    if strategy == "time":
        order = time_sort_order(data, spec)
        Xo, yo = X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)
        n_test = max(1, int(round(len(Xo) * spec.test_size)))
        cut = max(1, len(Xo) - n_test)
        # Forecast purge: the last `horizon` train rows carry labels from
        # INSIDE the test window (a row's label lives horizon steps in its
        # future) — they are dropped from train, and belong to neither side.
        gap = int(getattr(spec, "forecast_horizon", None) or 0)
        train_end = max(1, cut - gap)
        return (Xo.iloc[:train_end].reset_index(drop=True), Xo.iloc[cut:].reset_index(drop=True),
                yo.iloc[:train_end].reset_index(drop=True), yo.iloc[cut:].reset_index(drop=True), None)
    if strategy == "group":
        gss = GroupShuffleSplit(n_splits=1, test_size=spec.test_size, random_state=rs)
        tr, te = next(gss.split(X, y, groups_all))
        return (X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True),
                y.iloc[tr].reset_index(drop=True), y.iloc[te].reset_index(drop=True),
                groups_all.iloc[tr].reset_index(drop=True))
    stratify = y if problem is not ProblemType.REGRESSION and int(y.value_counts().min()) >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=spec.test_size,
                                          random_state=rs, stratify=stratify)
    return (Xtr.reset_index(drop=True), Xte.reset_index(drop=True),
            ytr.reset_index(drop=True), yte.reset_index(drop=True), None)


# --------------------------------------------------------------------------- #
# resolution shared by the preview and the run
# --------------------------------------------------------------------------- #
def resolve_frame(df: pd.DataFrame, spec: TrainSpec):
    """
    Work out what is being modelled, before any split.

    Returns (data, X, y, groups_all, features, split_keys). Split keys are NOT
    features — they only decide how rows are partitioned; letting a timestamp or
    a customer id into the matrix is a classic own-goal.
    """
    if spec.target not in df.columns:
        raise ValueError(f"Target column '{spec.target}' not found in data.")
    split_keys = [c for c in (spec.time_column, spec.group_column) if c]
    for k in split_keys:
        if k not in df.columns:
            raise ValueError(f"Split column '{k}' not found in data.")
    exclude = {spec.target, *split_keys}
    features = spec.feature_columns or [c for c in df.columns if c not in exclude]
    features = [c for c in features if c not in exclude]

    keep = list(dict.fromkeys(features + [spec.target] + split_keys))
    data = df[keep].dropna(subset=[spec.target]).reset_index(drop=True)
    X, y = data[features], data[spec.target]
    groups_all = None
    if spec.group_column:
        # sklearn rejects null group keys (and mixed string/number labels).
        # Stable finite IDs keep each entity intact; every missing key belongs
        # to one separate bucket. The source column is left untouched.
        keys = data[spec.group_column]
        needs_codes = keys.isna().any() or pd.api.types.infer_dtype(keys, skipna=True) in (
            "mixed", "mixed-integer",
        )
        if not needs_codes and pd.api.types.is_numeric_dtype(keys):
            needs_codes = not np.isfinite(keys.to_numpy(dtype=float)).all()
        if needs_codes:
            codes, _ = pd.factorize(keys, sort=True, use_na_sentinel=False)
            groups_all = pd.Series(codes, index=data.index, name=spec.group_column)
        else:
            groups_all = keys
    return data, X, y, groups_all, features, split_keys


# --------------------------------------------------------------------------- #
# the preview payload
# --------------------------------------------------------------------------- #
# Rows used for the preview's target-alignment checks. Large enough that a
# near-copy of the target is unmistakable, small enough to stay interactive.
_LEAK_SCAN_SAMPLE = 20_000


_STRATEGY_WHY = {
    "time": ("Rows are ordered by '{key}'. The most recent {test_pct:.0f}% is held out, so the "
             "model is only ever asked to predict forward — a random split here would let it "
             "learn from the future."),
    "group": ("Rows are grouped by '{key}'. Every group stays wholly on one side, so the model "
              "cannot memorise a group in training and be rewarded for recognising it in the "
              "test set."),
    "random": ("Rows are treated as independent, so the test set is a stratified random sample. "
               "If your rows are ordered in time or repeat an entity, pick that column instead — "
               "a random split would overstate the score."),
}


def _target_summary(y: pd.Series, problem: ProblemType) -> dict:
    """What the target looks like on one side of the split."""
    if problem is ProblemType.REGRESSION:
        v = pd.to_numeric(y, errors="coerce").dropna()
        if v.empty:
            return {"kind": "regression", "n": int(len(y))}
        return {
            "kind": "regression", "n": int(len(y)),
            "mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "median": round(float(v.median()), 4),
        }
    counts = y.value_counts()
    total = int(counts.sum()) or 1
    return {
        "kind": "classification", "n": int(len(y)),
        "classes": [
            {"label": str(k), "count": int(v), "pct": round(100.0 * v / total, 2)}
            for k, v in counts.items()
        ],
    }


def _fold_sizes(splitter, X_train, y_train, groups_train) -> list[dict]:
    """The actual train/validation sizes of each CV fold — computed, not assumed."""
    try:
        kw = {"groups": groups_train} if groups_train is not None else {}
        return [
            {"fold": i + 1, "train": int(len(tr)), "validate": int(len(va))}
            for i, (tr, va) in enumerate(splitter.split(X_train, y_train, **kw))
        ]
    except Exception:  # noqa: BLE001 - the preview must never be the thing that breaks
        return []


def plan_split(
    df: pd.DataFrame,
    spec: TrainSpec,
    *,
    strict_features: Optional[list[str]] = None,
    trusted_features: Optional[list[str]] = None,
) -> dict:
    """
    Compute the split the run WILL use, and everything a person needs to judge
    it — without fitting anything.

    Raises ValueError for a configuration that cannot produce a valid split; the
    caller turns that into a 422 with the message.
    """
    from .problem import class_balance, detect_problem_type, select_primary_metric
    from .leakage import scan_for_leakage
    from .types import LeakageGuarantee
    from .forecast import apply_forecast_spec

    warnings: list[str] = []

    # Forecast runs: the SAME transform the trainer applies (shared function —
    # the preview and the run cannot disagree about the label or the purge).
    df, spec, forecast_info = apply_forecast_spec(df, spec)

    data, X, y, groups_all, features, split_keys = resolve_frame(df, spec)

    n_total = int(len(data))
    dropped_null_target = int(len(df) - n_total)
    if dropped_null_target:
        warnings.append(
            f"{dropped_null_target:,} row(s) have no value for '{spec.target}' and are "
            f"excluded from training entirely."
        )
    if n_total == 0:
        raise ValueError(
            f"Every row has a missing '{spec.target}'. There is nothing to train on."
        )
    if not features:
        raise ValueError(
            "No feature columns remain after excluding the target and split keys."
        )

    problem = detect_problem_type(y, spec.problem_type)
    primary, metric_reason = select_primary_metric(
        problem, y, spec.business_goal, spec.primary_metric
    )
    strategy = choose_strategy(spec)

    # ---- guard the split BEFORE attempting it, so failures explain themselves ----
    n_test_planned = int(round(n_total * spec.test_size))
    if n_test_planned < 1:
        raise ValueError(
            f"A {spec.test_size:.0%} test split of {n_total:,} rows rounds to zero rows. "
            f"Raise the test size, or use more data."
        )
    if n_total - n_test_planned < spec.cv_folds:
        raise ValueError(
            f"{n_total:,} rows with a {spec.test_size:.0%} test split leaves "
            f"{n_total - n_test_planned:,} for training — fewer than the {spec.cv_folds} "
            f"cross-validation folds. Reduce the folds or the test size."
        )

    if strategy == "time":
        key = pd.to_datetime(data[spec.time_column], errors="coerce", format="mixed")
        if key.isna().all():
            key = pd.to_numeric(data[spec.time_column], errors="coerce")
            if key.isna().all():
                raise ValueError(
                    f"'{spec.time_column}' could not be read as dates or numbers, so rows "
                    f"cannot be ordered by it. Cast it to a datetime first, or pick another column."
                )
            warnings.append(
                f"'{spec.time_column}' is not a datetime; rows are ordered by its numeric value."
            )
        elif key.isna().any():
            warnings.append(
                f"{int(key.isna().sum()):,} row(s) have an unreadable '{spec.time_column}' "
                f"and are ordered last, landing in the test set."
            )
    if strategy == "group":
        n_groups = int(groups_all.nunique())
        missing_groups = int(data[spec.group_column].isna().sum())
        if missing_groups:
            warnings.append(
                f"{missing_groups:,} row(s) have a missing '{spec.group_column}' group key. "
                "They are kept together as one separate group in the train/test split "
                "and cross-validation. These rows are retained; the source column is unchanged."
            )
        if n_groups < 2:
            raise ValueError(
                f"'{spec.group_column}' has only {n_groups} distinct value(s), so rows cannot be "
                f"split into separate train and test groups."
            )
        if n_groups < spec.cv_folds:
            warnings.append(
                f"'{spec.group_column}' has {n_groups} groups but {spec.cv_folds} folds were "
                f"requested; cross-validation will use {n_groups} folds instead."
            )

    if problem is not ProblemType.REGRESSION:
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError(
                f"'{spec.target}' has only one distinct value, so there is nothing to classify."
            )
        smallest = int(counts.min())
        if smallest < 2:
            warnings.append(
                f"The rarest class of '{spec.target}' has {smallest} row(s), too few to keep its "
                f"proportion in both splits — the split will not be stratified."
            )
        elif smallest < spec.cv_folds:
            warnings.append(
                f"The rarest class has {smallest} row(s), fewer than the {spec.cv_folds} folds "
                f"requested; cross-validation will use {smallest} folds instead."
            )

    # ---- the real split, from the same code the run uses ----
    X_train, X_test, y_train, y_test, groups_train = holdout_split(
        X, y, groups_all, data, spec, problem, strategy
    )

    gap = int(getattr(spec, "forecast_horizon", None) or 0)
    splitter = cv_splitter(strategy, problem, y_train, groups_train,
                           spec.cv_folds, spec.random_state, gap=gap)
    folds = _fold_sizes(splitter, X_train, y_train, groups_train)
    if forecast_info:
        purged = n_total - len(X_train) - len(X_test)
        forecast_info = {**forecast_info, "n_purged_at_boundary": int(purged)}
        warnings.append(
            f"Forecast run: label = '{forecast_info['source_target']}' "
            f"{forecast_info['horizon_steps']} step(s) ahead; "
            f"{forecast_info['n_dropped_tail']} unlabelable tail row(s) "
            f"dropped, {purged} row(s) purged between train and test, and "
            f"every walk-forward fold keeps a {gap}-row gap — no training "
            f"label may come from inside the rows that judge it."
        )

    # The preview is interactive, so bound the alignment checks. Training
    # scans every row.
    leak = scan_for_leakage(X, y, problem, LeakageGuarantee.TRUSTED_INPUT,
                            sample_rows=_LEAK_SCAN_SAMPLE)

    strategy_key = spec.time_column or spec.group_column or ""
    why = _STRATEGY_WHY[strategy].format(
        key=strategy_key, test_pct=100 * len(X_test) / max(n_total, 1)
    )

    # ---- what each training mode can actually see ----
    feature_modes = None
    if strict_features is not None and trusted_features is not None:
        excluded = {spec.target, *split_keys}
        strict_set = [c for c in strict_features if c not in excluded]
        trusted_set = [c for c in trusted_features if c not in excluded]
        lost = [c for c in trusted_set if c not in set(strict_set)]
        feature_modes = {
            "strict": sorted(strict_set),
            "trusted": sorted(trusted_set),
            "lost_in_strict": sorted(lost),
        }

    group_stats = None
    if strategy == "group":
        train_groups = set(pd.Series(groups_train).unique()) if groups_train is not None else set()
        all_groups = set(groups_all.unique())
        group_stats = {
            "column": spec.group_column,
            "total": len(all_groups),
            "train": len(train_groups),
            "test": len(all_groups - train_groups),
            "overlap": len(train_groups & (all_groups - train_groups)),
            "missing_key_rows": int(data[spec.group_column].isna().sum()),
            "missing_key_policy": "one_separate_group",
        }

    time_stats = None
    if strategy == "time":
        key = pd.to_datetime(data[spec.time_column], errors="coerce", format="mixed")
        if key.isna().all():
            key = pd.to_numeric(data[spec.time_column], errors="coerce")
        ordered = key.sort_values()
        cut = len(ordered) - len(X_test)
        boundary = ordered.iloc[cut] if 0 <= cut < len(ordered) else None
        time_stats = {
            "column": spec.time_column,
            "train_from": str(ordered.iloc[0]) if len(ordered) else None,
            "train_to": str(ordered.iloc[max(cut - 1, 0)]) if len(ordered) else None,
            "test_from": str(boundary) if boundary is not None else None,
            "test_to": str(ordered.iloc[-1]) if len(ordered) else None,
        }

    return {
        "target": spec.target,
        "problem_type": problem.value,
        "primary_metric": primary,
        "metric_reason": metric_reason,
        "strategy": strategy,
        "strategy_reason": why,
        "test_size": spec.test_size,
        "cv_folds": spec.cv_folds,
        "random_state": spec.random_state,
        "rows": {
            "total_in_dataset": int(len(df)),
            "usable": n_total,
            "dropped_missing_target": dropped_null_target,
            "train": int(len(X_train)),
            "test": int(len(X_test)),
            "train_pct": round(100.0 * len(X_train) / n_total, 1),
            "test_pct": round(100.0 * len(X_test) / n_total, 1),
        },
        "target_summary": {
            "overall": _target_summary(y, problem),
            "train": _target_summary(y_train, problem),
            "test": _target_summary(y_test, problem),
        },
        "class_balance": class_balance(y) if problem is not ProblemType.REGRESSION else None,
        "cross_validation": {
            "splitter": type(splitter).__name__,
            "requested_folds": spec.cv_folds,
            "actual_folds": len(folds) or getattr(splitter, "n_splits", spec.cv_folds),
            "folds": folds,
        },
        "features": {
            "count": len(features),
            "columns": features,
            "excluded_target": spec.target,
            "excluded_split_keys": split_keys,
            "modes": feature_modes,
        },
        "group_stats": group_stats,
        "time_stats": time_stats,
        "forecast": forecast_info,
        "leakage": {
            "guarantee": leak.guarantee.value,
            "explanation": leak.explanation,
            "warnings": list(leak.warnings),
            "suspicious_features": list(leak.suspicious_features),
        },
        "warnings": warnings,
        "ready": True,
    }
