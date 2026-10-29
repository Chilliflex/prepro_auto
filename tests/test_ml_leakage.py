"""The test that justifies the whole architecture.

With a high-cardinality categorical and a PURE-NOISE target, raw target encoding
fit on all rows memorises per-category means that include the held-out rows'
labels. A model then scores well above chance in cross-validation — that score
is entirely leakage. Re-fitting the same encoder inside each fold (which a
sklearn Pipeline does, and which PrePro Auto's recipe replay does) removes the
leak and the score collapses to chance.

If this test ever fails, the leakage protection has regressed.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from app.ml.encoders import MEstimateTargetEncoder
from app.ml.leakage import scan_for_leakage
from app.ml.recipe import PreproRecipe, RecipeStep
from app.ml.trainer import train
from app.ml.types import LeakageGuarantee, ProblemType, TrainSpec


def _noise_dataset(n=900, seed=0):
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, n // 3, size=n).astype(str)   # ~3 rows/category
    y = rng.integers(0, 2, size=n)                        # target independent of cat
    return pd.DataFrame({"cat": cat}), pd.Series(y)


def test_target_encoding_leaks_when_fit_on_all_rows():
    X, y = _noise_dataset()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    enc_all = MEstimateTargetEncoder(m=0.0).fit(X, y)     # LEAKY: fit on all rows
    leaky_auc = cross_val_score(LogisticRegression(), enc_all.transform(X), y,
                                scoring="roc_auc", cv=cv).mean()

    safe = Pipeline([("enc", MEstimateTargetEncoder(m=0.0)), ("clf", LogisticRegression())])
    safe_auc = cross_val_score(safe, X, y, scoring="roc_auc", cv=cv).mean()

    assert leaky_auc > 0.65, f"expected inflated AUC from leakage, got {leaky_auc:.3f}"
    assert safe_auc < 0.58, f"expected ~chance AUC when leak removed, got {safe_auc:.3f}"
    assert leaky_auc - safe_auc > 0.10


def test_recipe_path_is_strict_and_unleaked():
    X, y = _noise_dataset()
    df = X.assign(target=y)
    recipe = PreproRecipe(steps=[RecipeStep("cat", "encode_target", {"smoothing": 0.0})])
    art = train(df, TrainSpec(target="target", cv_folds=4, primary_metric="roc_auc"), recipe=recipe)
    assert art.report.leakage.guarantee is LeakageGuarantee.STRICT
    assert art.report.best.cv["roc_auc"].mean < 0.62   # leak removed => ~chance on noise


def test_trusted_input_path_warns():
    X, y = _noise_dataset()
    df = X.assign(target=y)
    art = train(df, TrainSpec(target="target", cv_folds=4, primary_metric="roc_auc"))  # no recipe
    assert art.report.leakage.guarantee is LeakageGuarantee.TRUSTED_INPUT
    assert any("optimistic" in w or "Trusted-input" in w for w in art.report.leakage.warnings)


def test_leak_scanner_flags_target_copy():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 2, 400))
    X = pd.DataFrame({"good": rng.normal(size=400), "leak": y.to_numpy() + rng.normal(0, 1e-6, 400)})
    rep = scan_for_leakage(X, y, ProblemType.BINARY, LeakageGuarantee.TRUSTED_INPUT)
    flagged = {s["feature"] for s in rep.suspicious_features}
    assert "leak" in flagged and "good" not in flagged
