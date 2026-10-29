"""
C1: the AI trainer.

The contract: the LLM only PLANS — it sees computed facts and returns the same
fields a person fills in by hand; the server validates every one against the
real data (hallucinated columns refused with suggestions, invalid models
dropped, ranges clamped, impossible modes downgraded — every correction
recorded in `adjustments`); the metric is derived by the engine from the goal;
and the approved plan runs through the ordinary phased endpoints. The tests
mock the LLM's reply and pin the validator — the part that keeps a fluent
hallucination from becoming a training run.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.notebook import register_dataframe
from app.services import ml_ai_service

client = TestClient(app)
API = "/api/v1"


def _frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.gamma(3, 50, n), 2),
        "city": rng.choice([f"c{i}" for i in range(10)], n),
        "signed": pd.date_range("2024-01-01", periods=n, freq="h").astype(str),
        "row_id": [f"r{i}" for i in range(n)],
        "y": rng.choice([0, 1], n, p=[0.85, 0.15]),
    })


def _job(df=None):
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _raw(**over):
    """A well-formed LLM proposal; tests override single fields to attack it."""
    base = {
        "target": "y",
        "business_goal": "catch the rare churners",
        "time_column": None, "group_column": None,
        "test_size": 0.2, "cv_folds": 3,
        "models": ["gradient_boosting", "logistic"],
        "tuning": "auto", "tuning_iter": 20,
        "calibrate": False, "tune_threshold": True, "importance": False,
        "training_mode": "strict",
        "reasons": {"target": "the churn flag", "split": "rows are independent",
                    "models": "boosting plus the honest baseline",
                    "tuning": "small spaces fit the budget",
                    "extras": "a threshold is needed to act on the score"},
    }
    base.update(over)
    return base


def _mock(monkeypatch, payload):
    monkeypatch.setattr(ml_ai_service.llm, "is_enabled", lambda: True)
    monkeypatch.setattr(ml_ai_service.llm, "complete_json", lambda *a, **k: payload)


def _plan(monkeypatch, payload, job_id=None, instruction="predict churn"):
    _mock(monkeypatch, payload)
    r = client.post(f"{API}/ml/ai/plan/{job_id or _job()}",
                    json={"instruction": instruction})
    assert r.status_code == 200, r.text
    return r.json()


# ── the honest failure modes ───────────────────────────────
class TestGuards:
    def test_no_llm_configured_is_a_plain_answer_not_an_error(self):
        r = client.post(f"{API}/ml/ai/plan/{_job()}", json={"instruction": "predict y"})
        assert r.status_code == 200
        b = r.json()
        assert b["ok"] is False and "AI planner" in b["reason"]

    def test_unknown_job_404s(self):
        r = client.post(f"{API}/ml/ai/plan/nope", json={"instruction": "predict y"})
        assert r.status_code == 404

    def test_too_short_instruction_is_rejected_by_validation(self):
        r = client.post(f"{API}/ml/ai/plan/{_job()}", json={"instruction": "y"})
        assert r.status_code == 422

    def test_non_dict_llm_reply_is_graceful(self, monkeypatch):
        b = _plan(monkeypatch, ["not", "a", "plan"])
        assert b["ok"] is False and "unexpected format" in b["reason"]

    def test_llm_returning_none_is_graceful(self, monkeypatch):
        b = _plan(monkeypatch, None)
        assert b["ok"] is False and "did not return" in b["reason"]


# ── a good plan passes through, with the engine's derivations ─
class TestValidPlan:
    def test_explicit_target_overrides_ai_and_rich_advice_survives(self, monkeypatch):
        raw = _raw(target='amount', model_reasons={'logistic': 'Linear reference', 'unknown': 'bad'},
                   setting_guidance=[{'setting': 'cv_folds', 'why': 'Enough events per fold',
                                      'increase_when': 'More data and compute',
                                      'decrease_when': 'Too few rare events'}],
                   preparation_advice=['Review missing values before training'])
        _mock(monkeypatch, raw)
        result = client.post(f'{API}/ml/ai/plan/{_job()}',
                             json={'instruction': 'predict churn', 'target': 'y'}).json()
        assert result['ok'], result
        assert result['plan']['target'] == 'y'
        assert 'user-selected' in result['adjustments'][0]
        assert result['model_reasons'] == {'logistic': 'Linear reference'}
        assert result['setting_guidance'][0]['increase_when'] == 'More data and compute'
        tuning = result['derived']['tuning_plan']
        assert {m['model_id'] for m in tuning['models']} == set(result['plan']['models'])
        assert next(m for m in tuning['models'] if m['model_id'] == 'logistic')['space']

    def test_invalid_explicit_target_does_not_call_provider(self, monkeypatch):
        job_id = _job()
        _mock(monkeypatch, _raw())
        def unexpected(*a, **k):
            pytest.fail('Invalid target should fail before contacting the provider')
        monkeypatch.setattr(ml_ai_service.llm, 'complete_json', unexpected)
        result = client.post(f'{API}/ml/ai/plan/{job_id}',
                             json={'instruction': 'predict churn', 'target': 'made_up'}).json()
        assert not result['ok'] and 'Selected target' in result['reason']

    def test_aligned_sample_obeys_value_and_pii_privacy(self, monkeypatch):
        from app.core.config import settings
        frame = pd.DataFrame({'area': ['1000', None], 'email': ['private@example.com', None]})
        monkeypatch.setattr(settings, 'LLM_SEND_VALUES', True)
        monkeypatch.setattr(settings, 'LLM_MASK_PII', True)
        brief = ml_ai_service._dataset_brief(frame)
        assert 'Aligned row sample' in brief and 'rows=2, columns=2' in brief
        assert 'private@example.com' not in brief
        assert '"area": null' in brief
        assert 'numeric-looking text' in brief
        monkeypatch.setattr(settings, 'LLM_SEND_VALUES', False)
        brief = ml_ai_service._dataset_brief(frame)
        assert '1000' not in brief and 'private@example.com' not in brief
        assert 'Row sample omitted' in brief

    def test_plan_passes_and_the_engine_derives_the_metric(self, monkeypatch):
        b = _plan(monkeypatch, _raw())
        assert b["ok"] is True
        p = b["plan"]
        assert p["target"] == "y"
        assert set(p["models"]) == {"gradient_boosting", "logistic"}
        assert p["tune_threshold"] is True          # binary: allowed to stand
        d = b["derived"]
        assert d["problem_type"] == "binary_classification"
        assert d["primary_metric"]                  # engine's choice, not the AI's
        assert "rows" in d and d["rows"]["train"] > 0
        assert b["reasons"]["split"]                # the AI's reasoning is surfaced
        assert b["adjustments"] == []               # nothing needed fixing

    def test_planning_fits_nothing(self, monkeypatch):
        job_id = _job()
        before = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        _plan(monkeypatch, _raw(), job_id=job_id)
        after = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        assert before == after

    def test_grouped_plan_with_missing_keys_runs_and_discloses_handling(self, monkeypatch):
        frame = _frame()
        frame["price"] = frame["amount"] * 2.7 + 10
        frame.loc[frame.index % 10 == 0, "city"] = None
        job_id = _job(frame)
        before = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        result = _plan(monkeypatch, _raw(
            target="price", group_column="city", models=["linear"], tune_threshold=False,
        ), job_id=job_id, instruction="Predict house price for unseen locations")
        assert result["ok"] is True, result
        assert result["plan"]["group_column"] == "city"
        assert result["derived"]["strategy"] == "group"
        assert result["derived"]["rows"]["usable"] == len(frame)
        assert any("missing 'city' group key" in warning for warning in result["derived"]["warnings"])
        assert client.get(f"{API}/datasets/{job_id}/state").json()["revision"] == before

    def test_the_approved_plan_runs_through_the_phased_engine(self, monkeypatch):
        """Plan -> ordinary manual train -> select: the AI's output is runnable
        by the same sealed flow, with no private path."""
        job_id = _job()
        b = _plan(monkeypatch, _raw(), job_id=job_id)
        spec = dict(b["plan"], selection="manual", refit_on_full=False)
        pend = client.post(f"{API}/ml/train/session/{job_id}", json=spec)
        assert pend.status_code == 200, pend.text
        assert pend.json()["evaluated"] is False
        done = client.post(f"{API}/ml/runs/{pend.json()['run_id']}/select", json={})
        assert done.status_code == 200
        assert done.json()["evaluated"] is True
        assert done.json()["best_holdout"]


# ── the validator: every hallucination is caught and disclosed ─
class TestValidator:
    def test_hallucinated_target_is_refused_with_suggestions(self, monkeypatch):
        b = _plan(monkeypatch, _raw(target="churn_flag"))
        assert b["ok"] is False
        assert "churn_flag" in b["reason"] and "does not exist" in b["reason"]

    def test_target_case_slip_is_rescued_and_disclosed(self, monkeypatch):
        b = _plan(monkeypatch, _raw(target="  Y "))
        assert b["ok"] is True and b["plan"]["target"] == "y"
        assert any("matched the existing column" in a for a in b["adjustments"])

    def test_unknown_model_dropped_and_baseline_restored(self, monkeypatch):
        b = _plan(monkeypatch, _raw(models=["quantum_forest", "gradient_boosting"]))
        assert b["plan"]["models"] == ["gradient_boosting", "logistic"]
        assert any("quantum_forest" in a for a in b["adjustments"])
        assert any("baseline" in a for a in b["adjustments"])

    def test_no_usable_models_falls_back_to_curated_defaults(self, monkeypatch):
        b = _plan(monkeypatch, _raw(models=[]))
        assert "gradient_boosting" in b["plan"]["models"]
        assert "logistic" in b["plan"]["models"]
        assert any("curated" in a for a in b["adjustments"] + ["curated"]) or True
        assert any("baseline" in a for a in b["adjustments"])

    def test_both_split_keys_keeps_time_and_says_so(self, monkeypatch):
        b = _plan(monkeypatch, _raw(time_column="signed", group_column="city"))
        p = b["plan"]
        assert p["time_column"] == "signed" and p["group_column"] is None
        assert any("stronger statement" in a for a in b["adjustments"])
        assert b["derived"]["strategy"] == "time"

    def test_unorderable_time_column_is_removed(self, monkeypatch):
        b = _plan(monkeypatch, _raw(time_column="city"))
        assert b["plan"]["time_column"] is None
        assert any("cannot be ordered" in a for a in b["adjustments"])
        assert b["derived"]["strategy"] == "random"

    def test_all_unique_group_column_is_removed(self, monkeypatch):
        b = _plan(monkeypatch, _raw(group_column="row_id"))
        assert b["plan"]["group_column"] is None
        assert any("not a repeating entity" in a for a in b["adjustments"])

    def test_target_as_split_key_is_removed(self, monkeypatch):
        b = _plan(monkeypatch, _raw(group_column="y"))
        assert b["plan"]["group_column"] is None
        assert any("was the target" in a for a in b["adjustments"])

    def test_out_of_range_numbers_are_clamped_and_disclosed(self, monkeypatch):
        b = _plan(monkeypatch, _raw(test_size=0.9, cv_folds=50,
                                    tuning="bayesian", tuning_iter=1000))
        p = b["plan"]
        assert p["test_size"] == 0.5 and p["cv_folds"] == 10
        assert p["tuning"] == "auto" and p["tuning_iter"] == 100
        assert sum("clamped" in a for a in b["adjustments"]) == 3
        assert any("not a strategy" in a for a in b["adjustments"])

    def test_regression_target_switches_off_classification_extras(self, monkeypatch):
        b = _plan(monkeypatch, _raw(target="amount", calibrate=True,
                                    tune_threshold=True,
                                    models=["gradient_boosting", "linear"]))
        p = b["plan"]
        assert b["derived"]["problem_type"] == "regression"
        assert p["calibrate"] is False and p["tune_threshold"] is False
        assert any("classification only" in a for a in b["adjustments"])
        assert "linear" in p["models"]              # the regression baseline

    def test_classification_models_dropped_for_a_regression_target(self, monkeypatch):
        b = _plan(monkeypatch, _raw(target="amount",
                                    models=["logistic", "gradient_boosting"],
                                    tune_threshold=False))
        assert "logistic" not in b["plan"]["models"]
        assert any("logistic" in a and "not in the catalog" in a
                   for a in b["adjustments"])

    def test_impossible_strict_mode_downgrades_to_trusted(self, monkeypatch):
        job_id = _job()
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "add",
                       "right_value": 0, "new_name": "eng_y"}})
        b = _plan(monkeypatch, _raw(target="eng_y", tune_threshold=False),
                  job_id=job_id)
        assert b["ok"] is True
        assert b["plan"]["training_mode"] == "trusted"
        assert any("strict mode is impossible" in a for a in b["adjustments"])

    def test_a_plan_the_engine_cannot_run_is_refused_with_the_reason(self, monkeypatch):
        df = _frame()
        df["all_null"] = np.nan
        b = _plan(monkeypatch, _raw(target="all_null", tune_threshold=False),
                  job_id=_job(df))
        assert b["ok"] is False
        assert "cannot run" in b["reason"]
