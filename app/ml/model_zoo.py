"""The candidate model set.

For tabular data, gradient-boosted trees win the large majority of the time and
linear/forest baselines anchor the comparison. A neural-network (MLP) option is
included because it is frequently requested, but it is NOT the default
recommendation — on tabular data it rarely beats boosting and needs the most
tuning. Each candidate ships a one-line `reason` and a hyperparameter grid
(`param_dist`) used when tuning is enabled.

Boosters (lightgbm / xgboost / catboost) are optional; if none is installed we
fall back to sklearn's HistGradientBoosting, which is always present. The GBM
grid uses only `learning_rate` + `max_depth`, which every backend understands.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable, Optional

from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .types import ProblemType


def _have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


@dataclass(frozen=True)
class Candidate:
    model_id: str
    display_name: str
    reason: str
    builder: Callable[[int], object]        # (random_state) -> fresh estimator
    family: str = "ml"                      # "linear" | "ensemble" | "boosting" | "neural"
    param_dist: dict = field(default_factory=dict)   # keys are estimator-relative (no 'model__')


def _hgb_or_booster(problem: ProblemType, random_state: int):
    is_clf = problem in (ProblemType.BINARY, ProblemType.MULTICLASS)
    if _have("lightgbm"):
        import lightgbm as lgb
        return (lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor)(
            random_state=random_state, n_estimators=400, verbosity=-1)
    if _have("xgboost"):
        import xgboost as xgb
        common = dict(random_state=random_state, n_estimators=400, tree_method="hist")
        return xgb.XGBClassifier(eval_metric="logloss", **common) if is_clf else xgb.XGBRegressor(**common)
    if _have("catboost"):
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostClassifier if is_clf else CatBoostRegressor)(
            random_state=random_state, verbose=False, n_estimators=400)
    return (HistGradientBoostingClassifier if is_clf else HistGradientBoostingRegressor)(
        random_state=random_state)


def _booster_name() -> str:
    for lib, name in (("lightgbm", "LightGBM"), ("xgboost", "XGBoost"), ("catboost", "CatBoost")):
        if _have(lib):
            return name
    return "HistGradientBoosting"


def _mlp(problem: ProblemType, rs: int):
    # MLPs need scaled inputs; some encoded columns (frequency) aren't scaled by
    # the recipe, so we standardise inside the estimator step.
    net = (MLPClassifier if problem in (ProblemType.BINARY, ProblemType.MULTICLASS) else MLPRegressor)(
        hidden_layer_sizes=(64,), alpha=1e-3, max_iter=400, early_stopping=True, random_state=rs)
    return Pipeline([("scale", StandardScaler(with_mean=True)), ("net", net)])


# grids (lists, so they work for both grid and randomized search)
_RF_GRID = {"n_estimators": [200, 400], "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5, 1.0]}
_GBM_GRID = {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [3, 6, None]}   # common to all backends
_MLP_GRID = {"net__hidden_layer_sizes": [(64,), (128, 64), (64, 32)],
             "net__alpha": [1e-4, 1e-3, 1e-2], "net__learning_rate_init": [1e-3, 5e-3]}


def _curated(problem: ProblemType) -> list[Candidate]:
    """The short, opinionated default set — a strong baseline + the usual winners.
    Each has a tuned builder (balanced class weights, booster auto-detect, scaled
    MLP) and a hyperparameter grid. This is what `suggest` recommends from."""
    booster = _booster_name()
    if problem is ProblemType.REGRESSION:
        return [
            Candidate("gradient_boosting", f"Gradient Boosting ({booster})",
                      "Usually the strongest tabular model; learns subtle interactions via boosted trees.",
                      lambda rs: _hgb_or_booster(problem, rs), "boosting", _GBM_GRID),
            Candidate("random_forest", "Random Forest",
                      "Captures non-linear interactions with little tuning and resists overfitting.",
                      lambda rs: RandomForestRegressor(n_estimators=300, random_state=rs, n_jobs=-1),
                      "ensemble", _RF_GRID),
            Candidate("linear", "Ridge (linear baseline)",
                      "Fast, fully interpretable reference point — if it already does well, prefer it.",
                      lambda rs: Ridge(), "linear", {"alpha": [0.1, 1.0, 10.0, 100.0]}),
            Candidate("neural_net", "Neural Network (MLP)",
                      "A small multilayer perceptron. Included on request; on tabular data it seldom "
                      "beats boosting and needs the most tuning.",
                      lambda rs: _mlp(problem, rs), "neural", _MLP_GRID),
        ]
    return [
        Candidate("gradient_boosting", f"Gradient Boosting ({booster})",
                  "Typically the top tabular performer; strong on imbalanced and interaction-heavy data.",
                  lambda rs: _hgb_or_booster(problem, rs), "boosting", _GBM_GRID),
        Candidate("random_forest", "Random Forest",
                  "Handles non-linear boundaries and mixed feature types with minimal tuning.",
                  lambda rs: RandomForestClassifier(n_estimators=300, random_state=rs,
                                                    n_jobs=-1, class_weight="balanced_subsample"),
                  "ensemble", _RF_GRID),
        Candidate("logistic", "Logistic Regression (baseline)",
                  "Interpretable, well-calibrated reference; coefficients are explainable to stakeholders.",
                  lambda rs: LogisticRegression(max_iter=2000, class_weight="balanced"),
                  "linear", {"C": [0.01, 0.1, 1.0, 10.0]}),
        Candidate("neural_net", "Neural Network (MLP)",
                  "A small multilayer perceptron. Included on request; on tabular data it seldom "
                  "beats boosting and needs the most tuning.",
                  lambda rs: _mlp(problem, rs), "neural", _MLP_GRID),
    ]


def candidates_for(problem: ProblemType, requested: list[str] | None = None) -> list[Candidate]:
    """Resolve the candidate set. `requested=None` -> the curated defaults (what
    `suggest` shows). A non-empty id list is resolved against the FULL catalog, so
    the UI can let users pick any model by id. An empty list -> no candidates."""
    curated = _curated(problem)
    if requested is None:
        return curated
    keep = {r.lower() for r in requested}
    return [c for c in full_catalog(problem) if c.model_id in keep]


# --------------------------------------------------------------------------- #
# The FULL catalog — every selectable model, grouped by category, for the UI's
# searchable picker. The curated set is the strong default; everything else is
# here so a user can train "anything from scikit-learn" (and the optional
# boosters) without leaving the workbench.
# --------------------------------------------------------------------------- #
ML_EXTRA_HINT = 'pip install "prepro-auto[ml]"'


def _scaled(est) -> Pipeline:
    """Distance-/kernel-based models need standardised inputs; wrap them so they
    behave well even on frequency-encoded columns the recipe didn't scale. The
    preprocessing emits a dense matrix, so full standardisation is safe."""
    return Pipeline([("scale", StandardScaler()), ("est", est)])


def _booster_builder(lib: str, problem: ProblemType) -> Callable[[int], object]:
    """A builder for a specific boosting library. If the library isn't installed
    it raises a clear install hint (surfaces as one failed leaderboard row)."""
    is_clf = problem in (ProblemType.BINARY, ProblemType.MULTICLASS)

    def _build(rs: int):
        if not _have(lib):
            raise ValueError(f"{lib} is not installed. Install the optional ML extra: {ML_EXTRA_HINT}")
        if lib == "xgboost":
            import xgboost as xgb
            common = dict(random_state=rs, n_estimators=400, tree_method="hist")
            return xgb.XGBClassifier(eval_metric="logloss", **common) if is_clf else xgb.XGBRegressor(**common)
        if lib == "lightgbm":
            import lightgbm as lgb
            return (lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor)(
                random_state=rs, n_estimators=400, verbosity=-1)
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostClassifier if is_clf else CatBoostRegressor)(
            random_state=rs, verbose=False, n_estimators=400)

    return _build


# category, Candidate, requires(optional pip lib)
_CatRow = tuple[str, Candidate, Optional[str]]


def _extended_for(problem: ProblemType) -> list[_CatRow]:
    """Catalog entries beyond the curated four. Grouped by human category."""
    rows: list[_CatRow] = []

    def add(cat, mid, name, reason, builder, *, requires=None, grid=None, family="ml"):
        rows.append((cat, Candidate(mid, name, reason, builder, family, grid or {}), requires))

    _KNN_GRID = {"est__n_neighbors": [3, 5, 11, 21]}
    _SVK_GRID = {"est__C": [0.1, 1.0, 10.0], "est__gamma": ["scale", "auto"]}
    _DT_GRID = {"max_depth": [None, 5, 10, 20], "min_samples_leaf": [1, 2, 5]}

    if problem is ProblemType.REGRESSION:
        add("Linear models", "linear_regression", "Linear Regression (OLS)",
            "Plain least-squares baseline — the simplest possible reference.",
            lambda rs: LinearRegression(), family="linear")
        add("Linear models", "lasso", "Lasso (L1)",
            "L1-regularised linear model that zeros out weak features (built-in selection).",
            lambda rs: Lasso(alpha=0.01, max_iter=5000), grid={"alpha": [0.001, 0.01, 0.1, 1.0]}, family="linear")
        add("Linear models", "elasticnet", "ElasticNet (L1+L2)",
            "Blends Lasso and Ridge — good when features are correlated.",
            lambda rs: ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
            grid={"alpha": [0.001, 0.01, 0.1], "l1_ratio": [0.2, 0.5, 0.8]}, family="linear")
        add("Tree & ensemble", "decision_tree", "Decision Tree",
            "A single interpretable tree — the building block of the ensembles.",
            lambda rs: DecisionTreeRegressor(random_state=rs), grid=_DT_GRID, family="ensemble")
        add("Tree & ensemble", "extra_trees", "Extra Trees",
            "Extremely randomised forest — fast and often competitive with Random Forest.",
            lambda rs: ExtraTreesRegressor(n_estimators=300, random_state=rs, n_jobs=-1),
            grid=_RF_GRID, family="ensemble")
        add("Tree & ensemble", "hist_gradient_boosting", "HistGradientBoosting (sklearn)",
            "scikit-learn's native histogram boosting — always available, no extra install.",
            lambda rs: HistGradientBoostingRegressor(random_state=rs), grid=_GBM_GRID, family="boosting")
        add("Tree & ensemble", "adaboost", "AdaBoost",
            "Boosts shallow trees by re-weighting hard cases.",
            lambda rs: AdaBoostRegressor(random_state=rs), family="boosting")
        add("Tree & ensemble", "bagging", "Bagging",
            "Bootstrap-aggregated trees — variance reduction by averaging.",
            lambda rs: BaggingRegressor(random_state=rs, n_jobs=-1), family="ensemble")
        add("Neighbors", "knn", "K-Nearest Neighbors",
            "Predicts from the closest rows; inputs are standardised automatically.",
            lambda rs: _scaled(KNeighborsRegressor()), grid=_KNN_GRID, family="neighbors")
        add("Support vector machines", "svr", "SVR (RBF kernel)",
            "Kernel SVM regressor — powerful on small/medium data, slower to fit.",
            lambda rs: _scaled(SVR()), grid=_SVK_GRID, family="svm")
        add("Support vector machines", "linear_svr", "Linear SVR",
            "Linear support-vector regression — scales to more rows than kernel SVR.",
            lambda rs: _scaled(LinearSVR(max_iter=5000)), family="svm")
    else:
        add("Linear models", "ridge_classifier", "Ridge Classifier",
            "Regularised linear classifier — fast, stable baseline.",
            lambda rs: RidgeClassifier(class_weight="balanced"),
            grid={"alpha": [0.1, 1.0, 10.0]}, family="linear")
        add("Linear models", "sgd_classifier", "SGD Classifier (log-loss)",
            "Linear classifier trained by stochastic gradient descent — scales to many rows.",
            lambda rs: SGDClassifier(loss="log_loss", class_weight="balanced", random_state=rs, max_iter=2000),
            grid={"alpha": [1e-4, 1e-3, 1e-2]}, family="linear")
        add("Tree & ensemble", "decision_tree", "Decision Tree",
            "A single interpretable tree — the building block of the ensembles.",
            lambda rs: DecisionTreeClassifier(random_state=rs, class_weight="balanced"),
            grid=_DT_GRID, family="ensemble")
        add("Tree & ensemble", "extra_trees", "Extra Trees",
            "Extremely randomised forest — fast and often competitive with Random Forest.",
            lambda rs: ExtraTreesClassifier(n_estimators=300, random_state=rs, n_jobs=-1,
                                            class_weight="balanced"),
            grid=_RF_GRID, family="ensemble")
        add("Tree & ensemble", "hist_gradient_boosting", "HistGradientBoosting (sklearn)",
            "scikit-learn's native histogram boosting — always available, no extra install.",
            lambda rs: HistGradientBoostingClassifier(random_state=rs), grid=_GBM_GRID, family="boosting")
        add("Tree & ensemble", "adaboost", "AdaBoost",
            "Boosts shallow trees by re-weighting misclassified rows.",
            lambda rs: AdaBoostClassifier(random_state=rs), family="boosting")
        add("Tree & ensemble", "bagging", "Bagging",
            "Bootstrap-aggregated trees — variance reduction by voting.",
            lambda rs: BaggingClassifier(random_state=rs, n_jobs=-1), family="ensemble")
        add("Neighbors", "knn", "K-Nearest Neighbors",
            "Predicts from the closest rows; inputs are standardised automatically.",
            lambda rs: _scaled(KNeighborsClassifier()), grid=_KNN_GRID, family="neighbors")
        add("Support vector machines", "svc", "SVC (RBF kernel)",
            "Kernel SVM classifier with probabilities — strong on small/medium data.",
            lambda rs: _scaled(SVC(probability=True, class_weight="balanced", random_state=rs)),
            grid=_SVK_GRID, family="svm")
        add("Support vector machines", "linear_svc", "Linear SVC",
            "Linear support-vector classifier — fast; note it has no probability output.",
            lambda rs: _scaled(LinearSVC(class_weight="balanced", max_iter=5000)), family="svm")
        add("Naive Bayes", "gaussian_nb", "Gaussian Naive Bayes",
            "Probabilistic baseline assuming Gaussian features — extremely fast.",
            lambda rs: GaussianNB(), family="bayes")
        add("Naive Bayes", "bernoulli_nb", "Bernoulli Naive Bayes",
            "Naive Bayes for binary/indicator features.",
            lambda rs: BernoulliNB(), family="bayes")

    add("Gradient boosting (needs [ml])", "xgboost", "XGBoost",
        f"Industry-standard boosted trees. Needs the optional extra: {ML_EXTRA_HINT}",
        _booster_builder("xgboost", problem), requires="xgboost", grid=_GBM_GRID, family="boosting")
    add("Gradient boosting (needs [ml])", "lightgbm", "LightGBM",
        f"Fast leaf-wise boosting — a great default for large tabular data. Needs: {ML_EXTRA_HINT}",
        _booster_builder("lightgbm", problem), requires="lightgbm", grid=_GBM_GRID, family="boosting")
    add("Gradient boosting (needs [ml])", "catboost", "CatBoost",
        f"Boosting with strong categorical handling. Needs: {ML_EXTRA_HINT}",
        _booster_builder("catboost", problem), requires="catboost", grid=_GBM_GRID, family="boosting")
    return rows


def full_catalog(problem: ProblemType) -> list[Candidate]:
    """Curated defaults first, then every other catalog model (de-duplicated)."""
    curated = _curated(problem)
    seen = {c.model_id for c in curated}
    return curated + [c for (_cat, c, _req) in _extended_for(problem) if c.model_id not in seen]


def catalog_descriptors(problem: ProblemType) -> dict:
    """UI metadata for the searchable model picker: every model grouped by
    category, each tagged with whether it's a recommended default, whether it
    needs an extra install, and whether that install is currently present."""
    curated = _curated(problem)
    curated_ids = {c.model_id for c in curated}
    groups: dict[str, list] = {}
    order: list[str] = []

    def push(cat, c: Candidate, requires, builtin):
        if cat not in groups:
            groups[cat] = []
            order.append(cat)
        groups[cat].append({
            "model_id": c.model_id, "display_name": c.display_name, "reason": c.reason,
            "family": c.family, "requires": requires,
            "available": True if not requires else _have(requires),
            "builtin": builtin,
        })

    for c in curated:
        push("Recommended defaults", c, None, True)
    for cat, c, req in _extended_for(problem):
        if c.model_id in curated_ids:
            continue
        push(cat, c, req, False)
    return {
        "problem_type": problem.value,
        "groups": [{"category": cat, "models": groups[cat]} for cat in order],
    }


def recommend(problem: ProblemType, n_rows: int, n_features: int,
              minority_fraction: float | None = None) -> str:
    """A defensible data-aware recommendation for which model to try first.

    Small data and wide data (few rows per feature) favour the regularised
    linear baseline — boosting's edge needs data and it overfits both regimes.
    Otherwise gradient boosting is the safe default for tabular data.
    """
    baseline = "linear" if problem is ProblemType.REGRESSION else "logistic"
    rows_per_feature = n_rows / max(n_features, 1)
    if n_rows < 500 or rows_per_feature < 10:
        return baseline
    return "gradient_boosting"


def recommendation_reason(problem: ProblemType, n_rows: int, n_features: int,
                          minority_fraction: float | None = None) -> str:
    """WHY the recommended model is recommended, computed from this dataset's
    actual traits — not a canned line."""
    rec = recommend(problem, n_rows, n_features, minority_fraction)
    rows_per_feature = n_rows / max(n_features, 1)
    if rec in ("linear", "logistic"):
        if n_rows < 500:
            return (f"Only {n_rows:,} rows: the regularised "
                    f"{'linear' if rec == 'linear' else 'logistic'} baseline is the "
                    "safest start — boosting's advantage needs more data and it "
                    "overfits small samples.")
        return (f"{n_features} features for {n_rows:,} rows "
                f"(~{rows_per_feature:.0f} rows per feature): wide data favours a "
                "regularised linear model; trees fragment on this shape.")
    note = (f"{n_rows:,} rows × {n_features} features is comfortable territory for "
            "gradient boosting — the strongest tabular default.")
    if minority_fraction is not None and minority_fraction < 0.10:
        note += (f" The minority class is only {minority_fraction:.0%} of the data, "
                 "which boosting plus the imbalance-aware metric handles best.")
    return note


def fit_note(model_id: str, problem: ProblemType, n_rows: int, n_features: int,
             minority_fraction: float | None = None) -> str | None:
    """A dataset-specific caveat or endorsement for one candidate — the part of
    'is this model right for MY data?' a static description cannot answer."""
    rows_per_feature = n_rows / max(n_features, 1)
    imbalanced = minority_fraction is not None and minority_fraction < 0.20
    if model_id == "gradient_boosting":
        if n_rows < 500:
            return (f"Caution at {n_rows:,} rows: boosting can memorise small "
                    "samples — compare against the linear baseline before trusting it.")
        return None
    if model_id == "random_forest":
        if n_features > n_rows:
            return (f"More features ({n_features}) than rows ({n_rows:,}): trees "
                    "fragment on wide data — prefer the regularised linear model.")
        if imbalanced:
            return "Uses balanced_subsample class weights, so the rare class is not ignored."
        return None
    if model_id in ("linear", "logistic"):
        if n_rows < 500 or rows_per_feature < 10:
            return (f"Best fit for this shape ({n_rows:,} rows × {n_features} "
                    "features): regularisation controls variance where flexible "
                    "models overfit.")
        if model_id == "logistic" and imbalanced:
            return "class_weight='balanced' is applied, so the rare class still gets weight."
        return "Keep as the reference: if it matches the ensembles, ship the simpler model."
    if model_id == "neural_net":
        if n_rows < 2000:
            return (f"Needs more data than this ({n_rows:,} rows): on tabular data "
                    "an MLP rarely beats boosting even at scale, and never this small.")
        if n_rows > 100_000:
            return f"Will be slow at {n_rows:,} rows; expect boosting to match or beat it far cheaper."
        return None
    return None


def ranked_candidates(problem: ProblemType, n_rows: int, n_features: int,
                      requested: list[str] | None = None,
                      minority_fraction: float | None = None) -> tuple[list[Candidate], str]:
    """Candidates ordered most-relevant-first, plus the recommended model_id."""
    rec = recommend(problem, n_rows, n_features, minority_fraction)
    pool = candidates_for(problem, requested)
    pool = sorted(pool, key=lambda c: (c.model_id != rec, c.family == "neural"))
    return pool, rec


# --------------------------------------------------------------------------- #
# developer escape hatch: bring your own sklearn-compatible estimator
# --------------------------------------------------------------------------- #
import importlib

# Only estimators from these trusted libraries can be loaded by import path.
# This is the security boundary: we import a *class* from an allowlisted package
# and check it implements fit/predict — we never exec arbitrary code.
_ALLOWED_MODEL_ROOTS = {"sklearn", "xgboost", "lightgbm", "catboost"}


def _load_estimator_class(path: str):
    if not path or "." not in path:
        raise ValueError(f"'{path}' is not a dotted import path (e.g. sklearn.svm.SVR).")
    root = path.split(".", 1)[0]
    if root not in _ALLOWED_MODEL_ROOTS:
        raise ValueError(f"Library '{root}' is not allowed. Use one of: "
                         f"{', '.join(sorted(_ALLOWED_MODEL_ROOTS))}.")
    module_path, cls_name = path.rsplit(".", 1)
    try:
        mod = importlib.import_module(module_path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Could not import '{module_path}': {e}")
    cls = getattr(mod, cls_name, None)
    if cls is None or not (hasattr(cls, "fit") and hasattr(cls, "predict")):
        raise ValueError(f"'{path}' is not a scikit-learn-compatible estimator (needs fit + predict).")
    return cls


def custom_candidates(specs: list[dict] | None, problem: ProblemType) -> list[Candidate]:
    """Turn user-supplied {estimator, params, family} specs into Candidates.

    An invalid spec becomes a candidate whose builder raises, so it surfaces as a
    single failed leaderboard row rather than sinking the whole run.
    """
    out: list[Candidate] = []
    for i, sp in enumerate(specs or []):
        path = (sp.get("estimator") or "").strip()
        if not path:
            continue
        fam = sp.get("family") or "custom"
        mid = sp.get("id") or f"custom_{i + 1}"
        try:
            cls = _load_estimator_class(path)
            params = dict(sp.get("params") or {})
            from .estimator_catalog import validate_custom_estimator
            validate_custom_estimator(path, params,
                "regression" if problem is ProblemType.REGRESSION else "classification")
            name = sp.get("display_name") or f"{cls.__name__} (custom)"

            def _build(rs, cls=cls, params=params):
                est = cls(**params)
                try:
                    if "random_state" in est.get_params():
                        est.set_params(random_state=rs)
                except Exception:  # noqa: BLE001
                    pass
                return est

            out.append(Candidate(mid, name, f"Custom {fam} model: {path}.", _build, fam, {}))
        except Exception as e:  # noqa: BLE001
            msg = str(e)

            def _bad(rs, msg=msg):
                raise ValueError(msg)

            out.append(Candidate(mid, sp.get("display_name") or f"{path} (custom)",
                                 f"Custom {fam} model: {path}.", _bad, fam, {}))
    return out
