"""
Phase 4 of training: selection.

The contract: the comparison a person selects from is CROSS-VALIDATION ONLY —
`train_candidates` never touches the test partition, so no number on the board
was shaped by the rows that will judge the final choice. `evaluate_champion`
then reads the test set exactly once, for the one model that ships, in the
configuration that ships (calibration included), and a second read of the same
run is refused. The strict/trusted toggle now changes the RUN, not just the
previews, and the positive class is computed from the data (the training
minority), not from label sort order.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV

from app.main import app
from app.ml import metrics as M
from app.ml.split import cv_splitter
from app.ml.trainer import (
    _positive_class,
    evaluate_champion,
    train,
    train_candidates,
)
from app.ml.types import ProblemType, TrainSpec
from app.notebook import register_dataframe

client = TestClient(app)
API = "/api/v1"


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    y = (a + 0.5 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame({"a": a, "b": b, "y": y})


SPEC = dict(target="y", models=["logistic", "gaussian_nb"], cv_folds=3,
            refit_on_full=False)


# ── the comparison never reads the test set ────────────────
class TestCandidatesAreSealed:
    def test_no_candidate_carries_holdout_numbers(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        assert all(m.holdout == {} for m in runs.results)
        assert all(m.ok for m in runs.results)
        assert len(runs.X_test) > 0                  # the partition exists, unread

    def test_results_are_ranked_by_cv_primary(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        means = [m.cv[runs.primary].mean for m in runs.results if m.ok]
        assert means == sorted(means, reverse=True)

    def test_evaluation_fills_the_champion_only(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        art = evaluate_champion(runs)
        rep = art.report
        assert rep.best_model_id == rep.cv_winner_id
        assert rep.selected_by == "cv"
        assert rep.best.holdout                      # the single read happened
        for m in rep.leaderboard:
            if m.model_id != rep.best_model_id:
                assert m.holdout == {}

    def test_user_override_is_recorded_and_evaluated_instead(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        winner = next(m.model_id for m in runs.results if m.ok)
        other = next(m.model_id for m in runs.results if m.ok and m.model_id != winner)
        art = evaluate_champion(runs, other)
        assert art.report.best_model_id == other
        assert art.report.cv_winner_id == winner
        assert art.report.selected_by == "user"
        assert art.report.best.holdout
        assert next(m for m in art.report.leaderboard
                    if m.model_id == winner).holdout == {}

    def test_choosing_a_model_not_in_the_run_is_refused(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        with pytest.raises(ValueError, match="not among"):
            evaluate_champion(runs, "xgboost")

    def test_one_shot_train_is_candidates_plus_cv_winner(self):
        art = train(_df(), TrainSpec(**SPEC))
        assert art.report.selected_by == "cv"
        assert art.report.best_model_id == art.report.cv_winner_id
        assert art.report.best.holdout


# ── the evaluated model is the model that ships (A3a) ──────
class TestChampionConfigIsWhatShips:
    def test_holdout_metrics_come_from_the_shipped_pipeline(self):
        """Identity check: recomputing the metrics from the shipped artifact on
        the run's own test partition reproduces the report exactly. Previously
        an uncalibrated CV fit was scored while a calibrated artifact shipped —
        two models, one number."""
        runs = train_candidates(_df(600, seed=1),
                                TrainSpec(target="y", models=["logistic"],
                                          cv_folds=3, refit_on_full=False,
                                          calibrate=True))
        art = evaluate_champion(runs)
        assert isinstance(art.pipeline.named_steps["model"], CalibratedClassifierCV)
        again = M.holdout_metrics(runs.problem, art.pipeline, runs.X_test, runs.y_test,
                                  positive=runs.y_train.value_counts().idxmin())
        assert again == art.report.best.holdout

    def test_uncalibrated_champion_reuses_the_cv_fit(self):
        runs = train_candidates(_df(), TrainSpec(**SPEC))
        art = evaluate_champion(runs)
        assert art.pipeline is runs.fitted[art.report.best_model_id]


# ── the positive class is computed, not alphabetical (A3c) ─
class TestPositiveClass:
    def test_minority_wins_over_sort_order(self):
        # 'bad' is rare; sort order would have picked 'ok' (last alphabetically)
        y = pd.Series(["ok"] * 95 + ["bad"] * 5)
        pos, why = _positive_class(y)
        assert pos == "bad"
        assert "minority" in why and "5" in why

    def test_balanced_classes_fall_back_to_sort_order_and_say_so(self):
        y = pd.Series(["no"] * 50 + ["yes"] * 50)
        pos, why = _positive_class(y)
        assert pos == "yes"
        assert "balanced" in why

    def test_report_states_the_positive_class_with_its_arithmetic(self):
        rng = np.random.default_rng(2)
        n = 400
        a = rng.normal(size=n)
        lab = np.where(a + 0.3 * rng.normal(size=n) > 1.1, "bad", "ok")  # 'bad' rare
        df = pd.DataFrame({"a": a, "b": rng.normal(size=n), "y": lab})
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        assert art.report.positive_class == "bad"
        assert any(ch.isdigit() for ch in art.report.positive_class_reason)

    def test_metrics_score_the_stated_positive_class(self):
        """average_precision must move with the declared event class: scored
        against the minority it is far above the minority base rate for a good
        model; against sort order it would silently describe the majority."""
        rng = np.random.default_rng(3)
        n = 2000
        a = rng.normal(size=n)
        lab = np.where(a > 1.28, "event", "zzz_common")   # ~10% minority, sorts FIRST
        df = pd.DataFrame({"a": a, "b": rng.normal(size=n), "y": lab})
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        assert art.report.positive_class == "event"
        ap = art.report.best.holdout["average_precision"]
        assert ap > 0.5                                   # near-separable event class


# ── grouped classification stratifies its folds (A3b) ──────
class TestGroupedCV:
    def test_classification_uses_stratified_group_kfold(self):
        y = pd.Series([0] * 90 + [1] * 10)
        cv = cv_splitter("group", ProblemType.BINARY, y,
                         pd.Series(list(range(20)) * 5), 5, 42)
        assert type(cv).__name__ == "StratifiedGroupKFold"

    def test_regression_keeps_plain_group_kfold(self):
        y = pd.Series(np.linspace(0, 1, 100))
        cv = cv_splitter("group", ProblemType.REGRESSION, y,
                         pd.Series(list(range(20)) * 5), 5, 42)
        assert type(cv).__name__ == "GroupKFold"


# ── the HTTP surface ───────────────────────────────────────
def _frame(n=900, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.gamma(3, 50, n), 2),
        "city": rng.choice([f"c{i}" for i in range(10)], n),
        "y": rng.choice([0, 1], n, p=[0.85, 0.15]),
    })


def _job(df=None):
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


MANUAL = {"target": "y", "models": ["logistic", "gaussian_nb"], "cv_folds": 3,
          "selection": "manual", "refit_on_full": False}


class TestSelectionEndpoint:
    def test_manual_training_returns_a_cv_only_board(self):
        r = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL)
        assert r.status_code == 200, r.text
        b = r.json()
        assert b["evaluated"] is False
        assert b["cv_winner_id"]
        assert "test" in b["seal"] and "unread" in b["seal"]
        for m in b["leaderboard"]:
            assert "holdout" not in m                # no test number exists to leak
            assert m["cv"]                           # mean ± std per metric
        assert "best_holdout" not in b

    def test_select_confirms_the_winner_and_reveals_it_alone(self):
        job_id = _job()
        pend = client.post(f"{API}/ml/train/session/{job_id}", json=MANUAL).json()
        r = client.post(f"{API}/ml/runs/{pend['run_id']}/select", json={})
        assert r.status_code == 200, r.text
        b = r.json()
        assert b["evaluated"] is True
        assert b["selected_by"] == "cv"
        assert b["best_model_id"] == pend["cv_winner_id"]
        assert b["best_holdout"]
        for m in b["leaderboard"]:
            if m["model_id"] != b["best_model_id"]:
                assert m["holdout"] == {} and m["evaluated"] is False

    def test_select_with_an_override_records_the_user(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        other = next(m["model_id"] for m in pend["leaderboard"]
                     if m["model_id"] != pend["cv_winner_id"] and not m["failed"])
        b = client.post(f"{API}/ml/runs/{pend['run_id']}/select",
                        json={"model_id": other}).json()
        assert b["best_model_id"] == other
        assert b["selected_by"] == "user"
        assert b["cv_winner_id"] == pend["cv_winner_id"]

    def test_a_second_selection_is_refused(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        rid = pend["run_id"]
        assert client.post(f"{API}/ml/runs/{rid}/select", json={}).status_code == 200
        r = client.post(f"{API}/ml/runs/{rid}/select",
                        json={"model_id": "gaussian_nb"})
        assert r.status_code == 409
        assert "test set has been read" in r.json()["detail"]

    def test_acting_on_a_pending_run_is_refused_not_404(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        rid = pend["run_id"]
        for req in (lambda: client.get(f"{API}/ml/runs/{rid}"),
                    lambda: client.post(f"{API}/ml/runs/{rid}/predict",
                                        json={"records": [{"amount": 1, "city": "c1"}]}),
                    lambda: client.get(f"{API}/ml/runs/{rid}/export?fmt=joblib")):
            r = req()
            assert r.status_code == 409, r.text
            assert "Select a champion" in r.json()["detail"]

    def test_selecting_an_unknown_run_404s(self):
        assert client.post(f"{API}/ml/runs/nope/select", json={}).status_code == 404

    def test_selecting_a_model_outside_the_run_422s(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        r = client.post(f"{API}/ml/runs/{pend['run_id']}/select",
                        json={"model_id": "xgboost"})
        assert r.status_code == 422

    def test_default_one_shot_stays_one_shot(self):
        """The notebook/upload contract: no selection field -> train, auto-pick
        the CV winner, evaluate once, full summary."""
        spec = {k: v for k, v in MANUAL.items() if k != "selection"}
        b = client.post(f"{API}/ml/train/session/{_job()}", json=spec).json()
        assert b["evaluated"] is True and b["best_holdout"]

    def test_predict_works_after_selection(self):
        pend = client.post(f"{API}/ml/train/session/{_job()}", json=MANUAL).json()
        b = client.post(f"{API}/ml/runs/{pend['run_id']}/select", json={}).json()
        r = client.post(f"{API}/ml/runs/{b['run_id']}/predict",
                        json={"records": [{"amount": 120.0, "city": "c1"}]})
        assert r.status_code == 200, r.text
        assert len(r.json()["predictions"]) == 1


class TestStrictModeTrainsStrict:
    """A2: the toggle changes the run, not just the previews."""

    def test_strict_replays_from_raw_and_says_so(self):
        job_id = _job()
        # engineer a column the raw upload does not have
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "multiply",
                       "right_value": 2, "new_name": "amount_x2"}})
        spec = dict(MANUAL, selection="cv")
        strict = client.post(f"{API}/ml/train/session/{job_id}",
                             json=dict(spec, training_mode="strict")).json()
        trusted = client.post(f"{API}/ml/train/session/{job_id}",
                              json=dict(spec, training_mode="trusted")).json()
        assert strict["leakage_guarantee"] == "strict"
        assert trusted["leakage_guarantee"] == "trusted_input"
        assert "amount_x2" not in strict["feature_schema"]
        assert "amount_x2" in trusted["feature_schema"]
        assert strict["training_mode"] == "strict"

    def test_engineered_target_in_strict_mode_is_a_422_at_train_time(self):
        job_id = _job()
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "add",
                       "right_value": 0, "new_name": "eng_y"}})
        r = client.post(f"{API}/ml/train/session/{job_id}",
                        json={"target": "eng_y", "models": ["linear"], "cv_folds": 3,
                              "training_mode": "strict"})
        assert r.status_code == 422
        assert "raw upload" in r.json()["detail"]
