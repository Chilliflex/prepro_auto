"""
Notebook parity for the phased training workflow.

The contract: `session.plan_split / .candidates / .plan_tuning / .compare
(+.select) / .ai_plan` call the SAME service layer the web workbench calls —
same guards, same seals. The comparison a notebook user reads is CV-only, the
champion's evaluation is the single test read, a second select is refused,
and the one-shot `train(mode=...)` now honestly does what its docstring says
(strict replays the recipe from raw; trusted trains the prepared frame).
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.notebook import Session, register_dataframe
from app.services import ml_ai_service, ml_service
from prepro_auto._ml import TrainResult
from prepro_auto._phases import AIPlan, Candidates, Comparison, SplitPlan, TuningPlan

client = TestClient(app)
API = "/api/v1"


def _frame(n=700, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.gamma(3, 50, n), 2),
        "city": rng.choice([f"c{i}" for i in range(10)], n),
        "y": rng.choice([0, 1], n, p=[0.85, 0.15]),
    })


def _session(df=None) -> Session:
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return Session(job_id, 0)


class TestPhasePreviews:
    def test_plan_split_previews_without_fitting(self):
        s = _session()
        plan = s.plan_split("y", test_size=0.3, seed=7)
        assert isinstance(plan, SplitPlan)
        assert plan.data["rows"]["train"] + plan.data["rows"]["test"] == plan.data["rows"]["usable"]
        text = repr(plan)
        assert "train" in text and "sealed" in text and "folds" in text

    def test_candidates_scored_on_the_training_partition(self):
        s = _session()
        cand = s.candidates("y", test_size=0.3, seed=7)
        assert isinstance(cand, Candidates)
        split = s.plan_split("y", test_size=0.3, seed=7)
        assert cand.data["traits"]["n_train"] == split.data["rows"]["train"]
        df = cand.df
        assert {"model", "score", "preselected", "recommended"} <= set(df.columns)
        assert df["score"].is_monotonic_decreasing
        assert "TRAINING rows" in repr(cand)

    def test_plan_tuning_prices_the_search(self):
        s = _session()
        plan = s.plan_tuning("y", models=["gradient_boosting", "logistic"], tuning="auto")
        assert isinstance(plan, TuningPlan)
        df = plan.df
        assert (df["fits"] == df["settings"] * plan.data["cv_folds"]).all()
        assert "total" in repr(plan) and "TRAINING" in plan.data["seal"]


class TestCompareAndSelect:
    def test_comparison_is_cv_only_until_selected(self):
        s = _session()
        cmp = s.compare("y", models=["logistic", "gaussian_nb"], cv_folds=3,
                        refit_on_full=False)
        assert isinstance(cmp, Comparison)
        lb = cmp.leaderboard
        assert not any(c.startswith("holdout") for c in lb.columns)
        assert "test unread" in repr(cmp)

        res = cmp.select()                       # the single test read
        assert isinstance(res, TrainResult)
        assert res.report.best_model_id == cmp.cv_winner_id
        assert res.report.best.holdout           # champion evaluated
        for m in res.report.leaderboard:
            if m.model_id != res.report.best_model_id:
                assert m.holdout == {}           # runner-ups stay sealed

    def test_second_select_is_refused(self):
        s = _session()
        cmp = s.compare("y", models=["logistic", "gaussian_nb"], cv_folds=3,
                        refit_on_full=False)
        cmp.select()
        with pytest.raises(ml_service.RunEvaluated, match="test set"):
            cmp.select("gaussian_nb")

    def test_override_records_the_user(self):
        s = _session()
        cmp = s.compare("y", models=["logistic", "gaussian_nb"], cv_folds=3,
                        refit_on_full=False)
        other = next(m["model_id"] for m in cmp._s["leaderboard"]
                     if m["model_id"] != cmp.cv_winner_id and not m["failed"])
        res = cmp.select(other)
        assert res.report.best_model_id == other
        assert res.report.selected_by == "user"

    def test_one_shot_selection_cv_returns_a_train_result(self):
        s = _session()
        res = s.compare("y", models=["logistic"], cv_folds=3,
                        refit_on_full=False, selection="cv")
        assert isinstance(res, TrainResult)
        assert res.report.best.holdout


class TestHonestModes:
    def test_session_train_mode_strict_replays_from_raw(self):
        s = _session()
        client.post(f"{API}/datasets/{s.job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "multiply",
                       "right_value": 2, "new_name": "amount_x2"}})
        import prepro_auto
        strict = prepro_auto.train(s, "y", models=["logistic"], cv=3,
                                   refit_on_full=False, mode="strict")
        trusted = prepro_auto.train(s, "y", models=["logistic"], cv=3,
                                    refit_on_full=False, mode="trusted")
        assert strict.report.leakage.guarantee.value == "strict"
        assert trusted.report.leakage.guarantee.value == "trusted_input"
        assert "amount_x2" not in strict._art.feature_schema
        assert "amount_x2" in trusted._art.feature_schema

    def test_default_mode_stays_trusted(self):
        import prepro_auto
        res = prepro_auto.train(_session(), "y", models=["logistic"], cv=3,
                                refit_on_full=False)
        assert res.report.leakage.guarantee.value == "trusted_input"


class TestAIPlanFromTheNotebook:
    def _mock(self, monkeypatch, payload):
        monkeypatch.setattr(ml_ai_service.llm, "is_enabled", lambda: True)
        monkeypatch.setattr(ml_ai_service.llm, "complete_json", lambda *a, **k: payload)

    def test_disabled_llm_reads_as_a_plain_answer(self):
        plan = _session().ai_plan("predict y")
        assert isinstance(plan, AIPlan) and not plan.ok
        assert "AI planner" in repr(plan)
        with pytest.raises(RuntimeError, match="No usable plan"):
            plan.compare()

    def test_plan_flows_into_the_phases(self, monkeypatch):
        self._mock(monkeypatch, {
            "target": "y", "business_goal": "catch the rare ones",
            "time_column": None, "group_column": None,
            "test_size": 0.2, "cv_folds": 3,
            "models": ["logistic", "gaussian_nb"],
            "tuning": "none", "tuning_iter": 25,
            "calibrate": False, "tune_threshold": False, "importance": False,
            "training_mode": "trusted",
            "reasons": {"target": "the flag", "split": "independent rows",
                        "models": "baseline + bayes", "tuning": "defaults"},
        })
        s = _session()
        plan = s.ai_plan("catch the rare ones")
        assert plan.ok
        text = repr(plan)
        assert "derived by the engine" in text and "logistic" in text
        cmp = plan.compare()
        assert isinstance(cmp, Comparison)
        res = cmp.select()
        assert res.report.best.holdout


class TestLegacySurfacesRetired:
    def test_train_page_redirects_to_the_workbench(self):
        r = client.get("/train?job=abc123", follow_redirects=False)
        assert r.status_code == 307
        assert r.headers["location"] == "/workbench?job=abc123"

    def test_suggest_endpoint_still_works_but_is_marked_deprecated(self):
        s = _session()
        r = client.post(f"{API}/ml/suggest/{s.job_id}", json={"target": "y"})
        assert r.status_code == 200
        spec = client.get("/openapi.json").json()
        assert spec["paths"]["/api/v1/ml/suggest/{job_id}"]["post"]["deprecated"] is True
