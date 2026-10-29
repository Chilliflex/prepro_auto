"""
Phase 2 of training: candidates.

The contract: every catalog model is scored against THIS dataset's TRAINING
partition — the same split Phase 1 previewed — and the score is auditable
arithmetic (base + named factors), not a hand-picked flag. The tests here pin
the two properties that make that trustworthy: the scores MOVE with the data
(opposite dataset shapes produce opposite rankings) and the arithmetic shown
is the arithmetic used.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.candidates import (
    MODEL_PROFILES,
    dataset_traits,
    estimate_cost,
    plan_candidates,
    score_candidate,
)
from app.ml.model_zoo import full_catalog
from app.ml.problem import detect_problem_type
from app.ml.split import plan_split
from app.ml.types import ProblemType, TrainSpec
from app.notebook import register_dataframe

client = TestClient(app)
API = "/api/v1"


def _traits(n=5000, width=6, minority=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(width)})
    y = pd.Series(rng.choice([0, 1], n, p=[1 - minority, minority]))
    return dataset_traits(X, y, ProblemType.BINARY)


# ── the scoring model itself ───────────────────────────────
class TestScoringArithmetic:
    def test_score_equals_base_plus_factors(self):
        t = _traits()
        for mid in MODEL_PROFILES:
            r = score_candidate(mid, t)
            expected = r["base"] + sum(f["effect"] for f in r["factors"])
            assert r["score"] == pytest.approx(max(5.0, min(95.0, expected)), abs=0.11), mid

    def test_scores_stay_in_range(self):
        shapes = [
            _traits(n=40, width=3),
            _traits(n=60, width=200),
            _traits(n=3_000_000 // 10, width=4),
            _traits(n=5000, width=6, minority=0.02),
        ]
        for t in shapes:
            for mid in MODEL_PROFILES:
                s = score_candidate(mid, t)["score"]
                assert 5.0 <= s <= 95.0, (mid, s, t)

    def test_every_factor_carries_its_numbers(self):
        t = _traits(n=150, width=90, minority=0.05)
        for mid in ("gradient_boosting", "logistic", "knn", "neural_net"):
            for f in score_candidate(mid, t)["factors"]:
                assert f["why"] and f["effect"] != 0
                # the why must cite a measured quantity, not just assert
                assert any(ch.isdigit() for ch in f["why"]), (mid, f)

    def test_unknown_model_gets_the_neutral_profile(self):
        t = _traits()
        r = score_candidate("some_custom_estimator", t)
        assert r["base"] == 50.0
        assert 5.0 <= r["score"] <= 95.0

    def test_every_catalog_model_has_a_profile(self):
        """A catalog entry without a profile would be silently scored as neutral
        — for built-ins that is a lie of omission, so it is a test failure."""
        for problem in (ProblemType.REGRESSION, ProblemType.BINARY):
            for cand in full_catalog(problem):
                assert cand.model_id in MODEL_PROFILES, cand.model_id


class TestScoresMoveWithTheData:
    """The point of the whole phase: opposite datasets, opposite rankings."""

    def test_small_wide_data_favours_regularised_linear(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({f"f{i}": rng.normal(size=180) for i in range(70)})
        y = pd.Series(rng.normal(size=180))
        out = plan_candidates(X, y, ProblemType.REGRESSION)
        scores = {r["model_id"]: r["score"] for r in out["candidates"]}
        assert scores["linear"] > scores["gradient_boosting"]
        assert scores["linear"] > scores["neural_net"]
        assert out["recommended_id"] in ("linear", "lasso", "elasticnet")

    def test_large_data_favours_boosting(self):
        rng = np.random.default_rng(1)
        n = 30_000
        X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(8)})
        y = pd.Series(rng.choice([0, 1], n))
        out = plan_candidates(X, y, ProblemType.BINARY)
        scores = {r["model_id"]: r["score"] for r in out["candidates"]}
        assert scores["gradient_boosting"] > scores["logistic"]
        assert scores["gradient_boosting"] > scores["knn"]

    def test_imbalance_penalises_knn_and_credits_weighted_models(self):
        balanced = _traits(n=8000, minority=0.5)
        skewed = _traits(n=8000, minority=0.04)
        knn_delta = (score_candidate("knn", skewed)["score"]
                     - score_candidate("knn", balanced)["score"])
        log_delta = (score_candidate("logistic", skewed)["score"]
                     - score_candidate("logistic", balanced)["score"])
        assert knn_delta < 0 < log_delta

    def test_mlp_is_penalised_on_small_data_with_the_row_count_cited(self):
        t = _traits(n=300, width=4)
        r = score_candidate("neural_net", t)
        f = next(x for x in r["factors"] if x["factor"] == "sample_size")
        assert f["effect"] < 0
        assert "300" in f["why"].replace(",", "")

    def test_kernel_svm_pays_for_scale(self):
        small, big = _traits(n=5000), _traits(n=200_000)
        assert score_candidate("svc", big)["score"] < score_candidate("svc", small)["score"]
        assert estimate_cost("svc", big) == "slow"
        assert estimate_cost("gradient_boosting", big) == "fast"

    def test_determinism(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
        y = pd.Series(rng.choice([0, 1], 500))
        a = plan_candidates(X, y, ProblemType.BINARY)
        b = plan_candidates(X, y, ProblemType.BINARY)
        assert a["candidates"] == b["candidates"]


class TestTraitsMeasureTheEncodedReality:
    def test_expanded_width_counts_onehot_columns(self):
        rng = np.random.default_rng(3)
        n = 400
        X = pd.DataFrame({
            "num": rng.normal(size=n),                                # 1
            "low_card": rng.choice(list("abcde"), n),                 # 5 (one-hot)
            "high_card": rng.choice([f"v{i}" for i in range(80)], n), # repeated -> bounded one-hot
        })
        y = pd.Series(rng.normal(size=n))
        t = dataset_traits(X, y, ProblemType.REGRESSION)
        from app.ml.trainer import build_finisher
        actual_width = build_finisher(X).fit_transform(X).shape[1]
        assert t["expanded_width"] == actual_width
        assert t["high_cardinality_features"] == 1
        assert t["rows_per_feature"] == pytest.approx(n / actual_width, abs=0.1)

    def test_minority_is_measured_not_assumed(self):
        t = _traits(n=5000, minority=0.07, seed=5)
        assert t["imbalanced"] is True
        assert 0.05 < t["minority_fraction"] < 0.09
        assert _traits(n=5000, minority=0.5)["imbalanced"] is False


class TestPreselectionPolicy:
    def _out(self):
        rng = np.random.default_rng(4)
        n = 20_000
        X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(6)})
        y = pd.Series(rng.choice([0, 1], n, p=[0.9, 0.1]))
        return plan_candidates(X, y, ProblemType.BINARY)

    def test_one_model_per_family(self):
        """Three flavours of boosting agree by construction; a useful comparison
        needs candidates that can disagree."""
        out = self._out()
        picked = [r for r in out["candidates"] if r["preselected"] and not r["is_baseline"]]
        families = [r["family"] for r in picked]
        assert len(families) == len(set(families)), families

    def test_baseline_is_always_preselected(self):
        out = self._out()
        base = next(r for r in out["candidates"] if r["model_id"] == out["baseline_id"])
        assert base["preselected"] is True

    def test_recommended_is_the_top_available_scorer(self):
        out = self._out()
        top = max((r for r in out["candidates"] if r["available"]),
                  key=lambda r: r["score"])
        assert out["recommended_id"] == top["model_id"]
        assert top["recommended"] is True

    def test_unavailable_models_are_listed_but_never_preselected(self):
        out = self._out()
        for r in out["candidates"]:
            if not r["available"]:
                assert r["preselected"] is False
                assert r["requires"]

    def test_the_rule_is_stated(self):
        assert "baseline" in self._out()["preselection_rule"]


# ── the HTTP surface ───────────────────────────────────────
def _frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.gamma(3, 50, n), 2),
        "city": rng.choice([f"c{i}" for i in range(40)], n),
        "y": rng.choice([0, 1], n, p=[0.9, 0.1]),
    })


def _job(df=None):
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


class TestCandidatesEndpoint:
    def test_returns_scored_ranked_candidates(self):
        r = client.post(f"{API}/ml/candidates/{_job()}", json={"target": "y"})
        assert r.status_code == 200, r.text
        b = r.json()
        scores = [c["score"] for c in b["candidates"]]
        assert scores == sorted(scores, reverse=True)
        assert b["recommended_id"]
        assert b["traits"]["n_train"] > 0
        assert b["primary_metric"]

    def test_scored_on_the_training_partition_of_the_phase1_split(self):
        """The seal applies to model selection too: candidate scores must come
        from the same train rows the Phase-1 preview reported — never the full
        dataset, which would let test rows influence a modelling decision."""
        job_id = _job()
        spec = {"target": "y", "test_size": 0.3, "random_state": 7}
        split = client.post(f"{API}/ml/split/{job_id}", json=spec).json()
        cands = client.post(f"{API}/ml/candidates/{job_id}", json=spec).json()
        assert cands["traits"]["n_train"] == split["rows"]["train"]
        assert cands["split"]["rows"] == split["rows"]

    def test_mode_changes_the_feature_set(self):
        job_id = _job()
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "multiply",
                       "right_value": 2, "new_name": "amount_x2"}})
        trusted = client.post(f"{API}/ml/candidates/{job_id}",
                              json={"target": "y", "training_mode": "trusted"}).json()
        strict = client.post(f"{API}/ml/candidates/{job_id}",
                             json={"target": "y", "training_mode": "strict"}).json()
        assert trusted["traits"]["n_features"] == strict["traits"]["n_features"] + 1

    def test_engineered_target_in_strict_mode_is_refused_with_a_reason(self):
        job_id = _job()
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "add",
                       "right_value": 0, "new_name": "eng_target"}})
        r = client.post(f"{API}/ml/candidates/{job_id}",
                        json={"target": "eng_target", "training_mode": "strict"})
        assert r.status_code == 422
        assert "raw upload" in r.json()["detail"]
        # trusted mode handles it fine
        ok = client.post(f"{API}/ml/candidates/{job_id}",
                         json={"target": "eng_target", "training_mode": "trusted"})
        assert ok.status_code == 200

    def test_selected_candidates_actually_train(self):
        """The Phase-2 handoff: the approved id list drives the run."""
        job_id = _job(_frame(n=400))
        cands = client.post(f"{API}/ml/candidates/{job_id}", json={"target": "y"}).json()
        base = cands["baseline_id"]
        r = client.post(f"{API}/ml/train/session/{job_id}",
                        json={"target": "y", "models": [base], "cv_folds": 3,
                              "refit_on_full": False})
        assert r.status_code == 200, r.text
        board = r.json()["leaderboard"]
        assert [m["model_id"] for m in board] == [base]

    def test_bad_configuration_propagates_as_422(self):
        r = client.post(f"{API}/ml/candidates/{_job()}", json={"target": "nope"})
        assert r.status_code == 422
        assert "not found" in r.json()["detail"]

    def test_unknown_job_is_404(self):
        r = client.post(f"{API}/ml/candidates/missing", json={"target": "y"})
        assert r.status_code == 404

    def test_fits_nothing_and_changes_nothing(self):
        job_id = _job()
        before = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        client.post(f"{API}/ml/candidates/{job_id}", json={"target": "y"})
        assert client.get(f"{API}/datasets/{job_id}/state").json()["revision"] == before
