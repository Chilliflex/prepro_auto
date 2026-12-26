"""C2: the training-script export.

Emit a standalone Python script that RE-RUNS a finished training outside the
app — same pinned columns, same split and seed, same preprocessing, the same
champion configuration with its tuned parameters — and then compares every
reproduced number (the champion's CV mean/std, the holdout metrics, the tuned
decision threshold) against the values recorded in the run. Exit code 0 means
the report is reproducible; a mismatch names the numbers that moved.

Two honesty rules shape the emission:

  * TRUSTED runs are fully standalone — pandas + scikit-learn only, with the
    app's target-free finisher spelled out line by line, so a reviewer can
    read every step that touches the data.
  * STRICT runs embed the EXACT recipe the run trained with (captured on the
    artifact at training time, not recompiled later) and rebuild it via
    `prepro_auto`, which the script's header declares as a requirement.

The champion is emitted from `clone(shipped_pipeline.model_step)` — the
configuration that actually shipped, tuned parameters baked in — rendered as
executable scikit-learn constructor code. When the run was calibrated, the
script carries BOTH configurations: the uncalibrated candidate (what CV
compared) and the calibrated champion (what the test read evaluated), because
they are different models and reproducing the report needs each in its place.
"""
from __future__ import annotations

from pathlib import Path

import sklearn

from .trainer import TrainArtifacts


def _public_module(cls) -> str:
    """sklearn classes live in private submodules ('sklearn.linear_model._logistic');
    import them from the public parent so the emitted code reads normally."""
    mod = cls.__module__
    if "._" in mod:
        mod = mod[: mod.index("._")]
    return mod


def _estimator_imports(*estimators) -> list[str]:
    """Import lines for every estimator class in the given configs — nested
    pipeline steps and wrappers included — so their reprs execute as code."""
    from sklearn.base import BaseEstimator

    mods: dict[str, set] = {}

    def add(obj):
        cls = type(obj)
        mods.setdefault(_public_module(cls), set()).add(cls.__name__)
        if isinstance(obj, BaseEstimator):
            for v in obj.get_params(deep=True).values():
                if isinstance(v, BaseEstimator):
                    add(v)

    for est in estimators:
        add(est)
    return [f"from {m} import {', '.join(sorted(names))}"
            for m, names in sorted(mods.items())]


def _typed_positive(report, classes):
    """The positive class with its ORIGINAL type: the report stores str() for
    JSON, but the emitted script must compare against the real labels."""
    import numpy as np
    if report.positive_class is None:
        return None
    for c in classes or []:
        if str(c) == report.positive_class:
            return c.item() if isinstance(c, np.generic) else c
    return report.positive_class


def emit_train_script(art: TrainArtifacts, path: str | Path) -> Path:
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV

    rep = art.report
    spec = rep.spec
    problem = rep.problem_type.value
    is_reg = problem == "regression"
    is_bin = problem == "binary_classification"
    strategy = rep.split_strategy
    strict = art.recipe is not None
    best = rep.best

    # ── the champion config, exactly as shipped (clone strips the fit) ──
    model_step = clone(art.pipeline.named_steps["model"])
    candidate = model_step
    if isinstance(model_step, CalibratedClassifierCV):
        candidate = clone(model_step.estimator)   # CV compared the UNCALIBRATED candidate
    champ_repr = model_step.__repr__(N_CHAR_MAX=1_000_000)
    cand_repr = candidate.__repr__(N_CHAR_MAX=1_000_000)

    imports = _estimator_imports(model_step, candidate)
    if "nan" in champ_repr or "nan" in cand_repr:
        imports.append("from numpy import nan")

    # Forecast runs ship a ClipRegressor wrapper. The script must stay
    # standalone, so the small class is INLINED and its app import dropped.
    forecast = rep.forecast
    needs_clip = any("ClipRegressor" in r for r in (champ_repr, cand_repr))
    if needs_clip:
        imports = [i for i in imports if "app.ml.forecast" not in i]

    positive = _typed_positive(rep, art.classes)
    features = list(art.feature_schema.keys())
    split_keys = [c for c in (spec.time_column, spec.group_column) if c]
    cv_fold = best.cv.get(rep.primary_metric)
    expected = {
        "cv_mean": round(float(cv_fold.mean), 10) if cv_fold else None,
        "cv_std": round(float(cv_fold.std), 10) if cv_fold else None,
        "holdout": {k: (None if v is None else round(float(v), 10))
                    for k, v in best.holdout.items()},
        "decision_threshold": rep.decision_threshold,
    }
    if rep.baselines:
        expected["baselines"] = {
            name: {"column": b["column"],
                   **{m: round(float(b["holdout"][m]), 10)
                      for m in ("rmse", "mae") if b.get("holdout")}}
            for name, b in rep.baselines.items()}

    data_note = (
        "the RAW upload this run trained from (strict mode replays the\n"
        "cleaning recipe embedded below, re-fit inside every fold)" if strict else
        "the PREPARED dataset this run trained on - export it from the\n"
        "workbench's Export step (clean CSV), or session.current().to_csv(...)"
    )
    extra_req = " and prepro-auto (pip install prepro-auto)" if strict else ""
    has_threshold = bool(spec.tune_threshold and is_bin)

    # Built outside the header: nesting same-quote f-strings needs Python 3.12.
    forecast_note = ""
    if forecast:
        steps = forecast["horizon_steps"]
        forecast_note = (
            f"\nForecast : {forecast['source_target']} {steps} step(s) ahead - label built\n"
            f"           in-script (shift, tail drop), {steps}-row purge between train\n"
            f"           and test, gap={steps} in every walk-forward fold")

    clip_class = '''

class ClipRegressor(BaseEstimator):
    """Clips predictions to physical bounds INSIDE the shipped pipeline —
    inlined from the app so this script stays standalone."""

    def __init__(self, estimator=None, clip_min=None, clip_max=None):
        self.estimator = estimator
        self.clip_min = clip_min
        self.clip_max = clip_max

    def fit(self, X, y=None, **kw):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, **kw)
        return self

    def predict(self, X):
        pred = self.estimator_.predict(X)
        lo = self.clip_min if self.clip_min is not None else -np.inf
        hi = self.clip_max if self.clip_max is not None else np.inf
        return np.clip(pred, lo, hi)
''' if needs_clip else ""

    L: list[str] = []

    # ── header + recorded facts ────────────────────────────
    L.append(f'''#!/usr/bin/env python
"""Reproduce PrePro Auto training run {rep.run_id} outside the app.

Champion : {best.display_name} ({rep.best_model_id}), selected by {rep.selected_by}
Problem  : {problem} - primary metric: {rep.primary_metric}
Mode     : {"strict (recipe re-fit per fold, from raw)" if strict else "trusted (prepared frame)"}
Split    : {strategy} - test {spec.test_size} - {spec.cv_folds} folds - seed {spec.random_state}{forecast_note}

Usage:
    python {Path(path).name} --data <dataset file>  [--tol 1e-6]

The data file must be {data_note}.

The script re-runs the SAME sequence the app ran - pin the columns, split,
cross-validate the candidate on the training partition, fit the champion in
its shipping configuration, read the test partition ONCE - then compares every
reproduced number against the values recorded in the run. Exit code 0 means
every number matched within tolerance.

Requires: pandas, scikit-learn{extra_req}.
Recorded under scikit-learn {sklearn.__version__}; a different version can move
metrics at the last decimal - loosen --tol if that is the only difference.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     StratifiedGroupKFold, StratifiedKFold,
                                     TimeSeriesSplit, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
{chr(10).join(imports)}

# =========================== the recorded run ===========================
RUN_ID = {rep.run_id!r}
PROBLEM = {problem!r}
PRIMARY = {rep.primary_metric!r}
TARGET = {spec.target!r}
FEATURES = {features!r}
SPLIT_KEYS = {split_keys!r}          # ordering/grouping only - never features
TIME_COLUMN = {spec.time_column!r}
GROUP_COLUMN = {spec.group_column!r}
TEST_SIZE = {spec.test_size!r}
CV_FOLDS = {spec.cv_folds!r}
RANDOM_STATE = {spec.random_state!r}
POSITIVE = {positive!r}              # binary: the recorded event class
FORECAST_HORIZON = {forecast["horizon_steps"] if forecast else None!r}
SOURCE_TARGET = {forecast["source_target"] if forecast else None!r}
EXPECTED = {expected!r}
{clip_class}

def candidate_model():
    """The candidate the app cross-validated (tuned parameters baked in)."""
    return {cand_repr}


def champion_model():
    """The configuration that was evaluated once and shipped{" (calibrated)" if rep.calibrated else ""}."""
    return {champ_repr}
''')

    # ── forecast label: the SAME transform the app applied, standalone ─────
    if forecast:
        L.append('''

# ==================== forecast label (built in-script) ====================
# The label is SOURCE_TARGET shifted FORECAST_HORIZON steps into the future,
# on chronologically-ordered rows; the last FORECAST_HORIZON rows have no
# future to point at and are dropped — exactly what the app recorded.
def build_forecast_target(df):
    key = pd.to_datetime(df[TIME_COLUMN], errors="coerce", format="mixed")
    if key.isna().all():
        key = pd.to_numeric(df[TIME_COLUMN], errors="coerce")
    order = np.argsort(key.rank(method="first", na_option="bottom").to_numpy(),
                       kind="stable")
    df = df.iloc[order].reset_index(drop=True).copy()
    df[TARGET] = pd.to_numeric(df[SOURCE_TARGET], errors="coerce").shift(-FORECAST_HORIZON)
    return df.iloc[: len(df) - FORECAST_HORIZON].reset_index(drop=True)
''')

    # ── preprocessing ──────────────────────────────────────
    if strict:
        steps_lit = ",\n           ".join(
            f"RecipeStep(column={s.column!r}, action={s.action!r}, params={s.params!r})"
            for s in art.recipe.steps)
        L.append(f'''

# ====================== preprocessing (strict mode) ======================
# The EXACT cleaning recipe this run trained with, captured on the artifact at
# training time. It is re-fit inside every fold - the leakage-free-by-
# construction guarantee - which is why reproducing it needs the same code.
try:
    from app.ml.recipe import PreproRecipe, RecipeStep
except ImportError:
    sys.exit("Strict-mode reproduction rebuilds the cleaning recipe via "
             "prepro-auto. Install it first:  pip install prepro-auto")

RECIPE = PreproRecipe(
    steps=[{steps_lit}],
    dropped_columns={art.recipe.dropped_columns!r},
    target={art.recipe.target!r},
)


def make_preprocessor(X, X_train):
    return RECIPE.build_preprocessor(frame=X)
''')
    else:
        # Preserve the fitted run's routing, including historical frequency-only
        # finishers. Re-inferring from today's defaults would break reproduction.
        prep = art.pipeline.named_steps["prep"]
        routing = {}
        ohe_options = {}
        for name, transformer, columns in prep.transformers_:
            if name == "remainder":
                continue
            routing[name] = list(columns)
            if hasattr(transformer, "named_steps") and "ohe" in transformer.named_steps:
                encoder = transformer.named_steps["ohe"]
                ohe_options[name] = {"handle_unknown": encoder.handle_unknown,
                                     "max_categories": encoder.max_categories}
        L.append(f"\nTRUSTED_LAYOUT = {routing!r}\nOHE_OPTIONS = {ohe_options!r}\n")
        L.append('''

# ===================== preprocessing (trusted mode) =====================
# The app's target-free finisher, spelled out: numeric -> median-impute +
# standardise; numeric text -> parse + numeric pipeline; repeated categories ->
# bounded one-hot; near-unique text -> frequency encoding. Routing and encoder
# options above are pinned from this saved run (including historical runs).
# Fitting happens inside each CV fold via the Pipeline.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its relative frequency in the FIT data.
    Unseen categories map to 0.0 (zero frequency in training)."""

    def __init__(self, normalize=True):
        self.normalize = normalize

    def fit(self, X, y=None):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        self.feature_names_in_ = list(X.columns)
        self.freqs_ = {}
        for col in X.columns:
            vc = X[col].astype("object").value_counts(normalize=self.normalize)
            self.freqs_[col] = vc.to_dict()
        return self

    def transform(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        out = pd.DataFrame(index=X.index)
        for col in self.feature_names_in_:
            out[col] = X[col].astype("object").map(self.freqs_[col]).astype(float).fillna(0.0)
        return out.to_numpy()


class NumericStringEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.feature_names_in_)
        return frame.apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan).to_numpy(dtype=float)


def make_preprocessor(X, X_train):
    numeric = TRUSTED_LAYOUT.get("num", [])
    low_card = TRUSTED_LAYOUT.get("cat", [])
    hi_card = TRUSTED_LAYOUT.get("freq", [])
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if low_card:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(sparse_output=False, **OHE_OPTIONS["cat"])),
        ]), low_card))
    if TRUSTED_LAYOUT.get("parsed_num"):
        transformers.append(("parsed_num", Pipeline([
            ("parse", NumericStringEncoder()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), TRUSTED_LAYOUT["parsed_num"]))
    if TRUSTED_LAYOUT.get("bounded_cat"):
        transformers.append(("bounded_cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(sparse_output=False, **OHE_OPTIONS["bounded_cat"])),
        ]), TRUSTED_LAYOUT["bounded_cat"]))
    if hi_card:
        transformers.append(("freq", FrequencyEncoder(), hi_card))
    return ColumnTransformer(transformers=transformers, remainder="drop",
                             verbose_feature_names_out=False)
''')

    # ── data loading ───────────────────────────────────────
    # Forecast runs: the shifted label does NOT exist in the file — the script
    # builds it — so the requirement is the SOURCE target, and the label-NaN
    # drop happens after the build (in main).
    req = ("FEATURES + [SOURCE_TARGET] + SPLIT_KEYS" if forecast
           else "FEATURES + [TARGET] + SPLIT_KEYS")
    tail = ("return df[keep].reset_index(drop=True)" if forecast
            else "return df[keep].dropna(subset=[TARGET]).reset_index(drop=True)")
    L.append(f'''

# ================================ data ================================
def load_frame(path):
    p = str(path).lower()
    if p.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
    elif p.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in {req} if c not in df.columns]
    if missing:
        sys.exit(f"Data file is missing required columns: {{missing}}. "
                 f"Point --data at the dataset described in the header.")
    keep = list(dict.fromkeys({req}))
    {tail}
''')

    # ── the split: only this run's strategy is emitted ─────
    if strategy == "time":
        gap_lines = ('''
    # Forecast purge: a training row's label lives FORECAST_HORIZON steps in
    # its future, so that many rows are dropped between train and test, and
    # every walk-forward fold keeps the same gap.
    train_end = max(1, cut - FORECAST_HORIZON)''' if forecast else '''
    train_end = cut''')
        gap_arg = ", gap=FORECAST_HORIZON" if forecast else ""
        L.append(f'''

# ====================== split (this run: BY TIME) ======================
def split(data, X, y):
    tcol = data[TIME_COLUMN]
    key = pd.to_datetime(tcol, errors="coerce", format="mixed")
    if key.isna().all():
        key = pd.to_numeric(tcol, errors="coerce")
    ranks = key.rank(method="first", na_option="bottom").to_numpy()
    order = np.argsort(ranks, kind="stable")
    Xo = X.iloc[order].reset_index(drop=True)
    yo = y.iloc[order].reset_index(drop=True)
    n_test = max(1, int(round(len(Xo) * TEST_SIZE)))
    cut = max(1, len(Xo) - n_test){gap_lines}
    X_tr, X_te = Xo.iloc[:train_end].reset_index(drop=True), Xo.iloc[cut:].reset_index(drop=True)
    y_tr, y_te = yo.iloc[:train_end].reset_index(drop=True), yo.iloc[cut:].reset_index(drop=True)
    cv = TimeSeriesSplit(n_splits=max(2, min(CV_FOLDS, len(y_tr) - 1)){gap_arg})
    return X_tr, X_te, y_tr, y_te, None, cv
''')
    elif strategy == "group":
        cv_cls = "GroupKFold" if is_reg else "StratifiedGroupKFold"
        L.append(f'''

# ====================== split (this run: BY GROUP) ======================
def split(data, X, y):
    # Match the engine: finite IDs, with all missing keys in one separate group.
    codes, _ = pd.factorize(data[GROUP_COLUMN], sort=True, use_na_sentinel=False)
    groups_all = pd.Series(codes, index=data.index, name=GROUP_COLUMN)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr, te = next(gss.split(X, y, groups_all))
    X_tr, X_te = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    y_tr, y_te = y.iloc[tr].reset_index(drop=True), y.iloc[te].reset_index(drop=True)
    groups_tr = groups_all.iloc[tr].reset_index(drop=True)
    n = max(2, min(CV_FOLDS, int(pd.Series(groups_tr).nunique())))
    cv = {cv_cls}(n_splits=n)
    return X_tr, X_te, y_tr, y_te, groups_tr, cv
''')
    else:
        strat_line = ("stratify = None" if is_reg else
                      "stratify = y if int(y.value_counts().min()) >= 2 else None")
        cv_lines = ("cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)"
                    if is_reg else
                    "min_class = int(y_tr.value_counts().min())\n"
                    "    cv = StratifiedKFold(n_splits=max(2, min(CV_FOLDS, min_class)),\n"
                    "                         shuffle=True, random_state=RANDOM_STATE)")
        L.append(f'''

# ====================== split (this run: RANDOM) ======================
def split(data, X, y):
    {strat_line}
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE,
                                              random_state=RANDOM_STATE,
                                              stratify=stratify)
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    y_tr, y_te = y_tr.reset_index(drop=True), y_te.reset_index(drop=True)
    {cv_lines}
    return X_tr, X_te, y_tr, y_te, None, cv
''')

    # ── the primary scorer (mirrors the app's scorer_dict) ─
    if is_bin and rep.primary_metric in ("roc_auc", "average_precision") and positive is not None:
        fn = "roc_auc_score" if rep.primary_metric == "roc_auc" else "average_precision_score"
        L.append(f'''

# ============= the primary scorer (event class = POSITIVE) =============
def primary_scorer():
    def score(est, Xv, yv):
        yt = (np.asarray(yv) == POSITIVE).astype(int)
        classes = list(est.classes_)
        if POSITIVE not in classes:
            return float("nan")
        try:
            p = est.predict_proba(Xv)[:, classes.index(POSITIVE)]
        except (AttributeError, NotImplementedError):
            d = np.asarray(est.decision_function(Xv))
            p = d if classes.index(POSITIVE) == 1 else -d
        return float({fn}(yt, p))
    return score
''')
    else:
        sk = {"accuracy": "accuracy", "f1_macro": "f1_macro",
              "roc_auc": "roc_auc", "roc_auc_ovr": "roc_auc_ovr",
              "average_precision": "average_precision",
              "neg_rmse": "neg_root_mean_squared_error", "r2": "r2",
              }.get(rep.primary_metric, rep.primary_metric)
        L.append(f'''

# ======================== the primary scorer ========================
def primary_scorer():
    return {sk!r}
''')

    # ── holdout metrics (mirrors the app's holdout_metrics) ─
    if is_reg:
        L.append('''

# ================== holdout metrics (single test read) ==================
def holdout_metrics(pipe, X_te, y_te):
    pred = pipe.predict(X_te)
    out = {}
    out["rmse"] = float(np.sqrt(mean_squared_error(y_te, pred)))
    out["mae"] = float(mean_absolute_error(y_te, pred))
    out["r2"] = float(r2_score(y_te, pred))
    yt = np.asarray(y_te, dtype=float)
    yp = np.asarray(pred, dtype=float)
    mask = yt != 0
    out["mape"] = (float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100)
                   if mask.any() else float("nan"))
    return out
''')
    else:
        L.append('''

# ================== holdout metrics (single test read) ==================
def holdout_metrics(pipe, X_te, y_te):
    pred = pipe.predict(X_te)
    out = {}
    out["accuracy"] = float(accuracy_score(y_te, pred))
    out["f1_macro"] = float(f1_score(y_te, pred, average="macro", zero_division=0))
    out["precision_macro"] = float(precision_score(y_te, pred, average="macro", zero_division=0))
    out["recall_macro"] = float(recall_score(y_te, pred, average="macro", zero_division=0))
    try:
        proba = pipe.predict_proba(X_te)
        classes = list(pipe.named_steps["model"].classes_)
        if PROBLEM == "binary_classification":
            pos = POSITIVE if POSITIVE in classes else classes[-1]
            p = proba[:, classes.index(pos)]
            yt = (np.asarray(y_te) == pos).astype(int)
            out["roc_auc"] = float(roc_auc_score(yt, p))
            out["average_precision"] = float(average_precision_score(yt, p))
        else:
            out["roc_auc_ovr"] = float(roc_auc_score(y_te, proba, multi_class="ovr",
                                                     labels=classes))
    except Exception:
        pass
    return out
''')

    # ── the OOF threshold (only when the run tuned one) ────
    if has_threshold:
        groups_arg = '{"groups": groups_tr}' if strategy == "group" else "{}"
        L.append(f'''

# ======== decision threshold: OUT-OF-FOLD on train (as recorded) ========
def best_threshold_oof(est, X_tr, y_tr, cv, groups_tr):
    y_ser = pd.Series(y_tr).reset_index(drop=True)
    Xr = X_tr.reset_index(drop=True)
    cv_kw = {groups_arg}
    oof_p, oof_y = [], []
    try:
        for tr, va in cv.split(Xr, y_ser, **cv_kw):
            if y_ser.iloc[tr].nunique() < 2:
                continue
            m = clone(est)
            m.fit(Xr.iloc[tr], y_ser.iloc[tr])
            classes = list(getattr(m, "classes_", []))
            if len(classes) != 2:
                continue
            pos = POSITIVE if POSITIVE in classes else classes[-1]
            p = m.predict_proba(Xr.iloc[va])[:, classes.index(pos)]
            oof_p.append(np.asarray(p))
            oof_y.append((np.asarray(y_ser.iloc[va]) == pos).astype(int))
    except Exception:
        return 0.5
    if not oof_p:
        return 0.5
    p = np.concatenate(oof_p)
    yt = np.concatenate(oof_y)
    if yt.min() == yt.max():
        return 0.5
    scored = [(f1_score(yt, (p >= t).astype(int), zero_division=0), float(t))
              for t in np.linspace(0.05, 0.95, 19)]
    return round(max(scored)[1], 3)
''')

    # ── main: run, compare, verdict ────────────────────────
    thr_call = ('\n    thr = best_threshold_oof(champ_pipe, X_tr, y_tr, cv, groups_tr)'
                '\n    add("decision_threshold", thr, EXPECTED["decision_threshold"])'
                if has_threshold else "")
    L.append(f'''

# ================================ main ================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to the dataset file")
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="absolute tolerance per metric (default 1e-6)")
    args = ap.parse_args()

    data = load_frame(args.data){"""
    data = build_forecast_target(data)
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)""" if forecast else ""}
    X, y = data[FEATURES], data[TARGET]
    X_tr, X_te, y_tr, y_te, groups_tr, cv = split(data, X, y)
    print(f"run {{RUN_ID}}: {{len(X_tr):,}} train / {{len(X_te):,}} test rows, "
          f"{{len(FEATURES)}} features")

    prep = make_preprocessor(X, X_tr)

    # the comparison number: the candidate, cross-validated on TRAIN only
    cand_pipe = Pipeline([("prep", prep), ("model", candidate_model())])
    kw = {{"groups": groups_tr}} if groups_tr is not None else {{}}
    scores = cross_val_score(cand_pipe, X_tr, y_tr, scoring=primary_scorer(),
                             cv=cv, **kw)

    # the shipped configuration, fit on train; then the SINGLE test read
    champ_pipe = Pipeline([("prep", prep), ("model", champion_model())])
    champ_pipe.fit(X_tr, y_tr)
    hold = holdout_metrics(champ_pipe, X_te, y_te)

    rows, failed = [], []

    def add(name, got, want):
        if want is None:
            return
        both_nan = (got is not None and isinstance(got, float)
                    and np.isnan(got) and isinstance(want, float) and np.isnan(want))
        ok = both_nan or (got is not None
                          and abs(float(got) - float(want)) <= args.tol)
        rows.append((name, want, got, ok))
        if not ok:
            failed.append(name)

    add(f"cv {{PRIMARY}} mean", float(np.mean(scores)), EXPECTED["cv_mean"])
    add(f"cv {{PRIMARY}} std", float(np.std(scores)), EXPECTED["cv_std"])
    for k, want in EXPECTED["holdout"].items():
        add(f"test {{k}}", hold.get(k), want){thr_call}

    # Forecast baselines: the SAME test rows, straight from the columns the
    # app scored — persistence (and the physics estimate) must reproduce too.
    for bname, b in (EXPECTED.get("baselines") or {{}}).items():
        bp = pd.to_numeric(X_te[b["column"]], errors="coerce")
        ok_m = bp.notna() & pd.Series(y_te).notna().to_numpy()
        err = (np.asarray(y_te, dtype=float)[ok_m]
               - bp.to_numpy(dtype=float)[ok_m])
        if b.get("rmse") is not None:
            add(f"baseline {{bname}} rmse",
                round(float(np.sqrt(np.mean(err ** 2))), 6), b["rmse"])
        if b.get("mae") is not None:
            add(f"baseline {{bname}} mae",
                round(float(np.mean(np.abs(err))), 6), b["mae"])

    width = max(len(r[0]) for r in rows) + 2
    print()
    for name, want, got, ok in rows:
        shown = float(got) if got is not None else float("nan")
        print(f"  [{{'OK' if ok else 'FAIL'}}] {{name.ljust(width)}} "
              f"recorded={{want:.10f}}  reproduced={{shown:.10f}}")
    print()
    if failed:
        print(f"MISMATCH: {{len(failed)}} of {{len(rows)}} numbers differ beyond "
              f"tol={{args.tol}}: {{', '.join(failed)}}")
        print("Check that --data is the exact dataset named in the header and")
        print("that library versions match the ones recorded there.")
        sys.exit(1)
    print(f"ALL REPRODUCED: {{len(rows)}} recorded numbers matched within "
          f"tol={{args.tol}}.")
    sys.exit(0)


if __name__ == "__main__":
    main()
''')

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(L), encoding="utf-8")
    return out
