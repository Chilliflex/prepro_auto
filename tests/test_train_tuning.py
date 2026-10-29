"""
Phase 3 of training: tuning.

The contract: the search space each model gets is the algorithm's standard grid
reshaped by MEASUREMENTS of this dataset's training partition, the method is
resolved by arithmetic (grid iff the space fits the budget), and the plan the
endpoint shows is computed by the same functions the trainer runs. The tests
pin four properties: spaces move with the data (and say why, with numbers),
the fit arithmetic shown is the arithmetic used, the trainer cannot drift from
the plan, and the test partition chooses nothing — the decision threshold
included, which previously leaked.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.ml.trainer as trainer_mod
import app.ml.tuning as tuning_mod
from app.main import app
from app.ml.candidates import dataset_traits
from app.ml.model_zoo import _have
from app.ml.split import _fold_sizes, cv_splitter, holdout_split, resolve_frame
from app.ml.trainer import train
from app.ml.tuning import (
    adapt_space,
    min_fold_train_size,
    plan_tuning,
    resolve_method,
    space_size,
)
from app.ml.types import ProblemType, TrainSpec
from app.notebook import register_dataframe

client = TestClient(app)
API = "/api/v1"


def _traits(n=5000, width=6, problem=ProblemType.BINARY, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(width)})
    y = (pd.Series(rng.normal(size=n)) if problem is ProblemType.REGRESSION
         else pd.Series(rng.choice([0, 1], n)))
    return dataset_traits(X, y, problem)


# ── the space adapts to the data, and says why ─────────────
class TestSpaceAdaptation:
    def test_knn_k_bounded_by_the_smallest_fold(self):
        out = adapt_space("knn", {"est__n_neighbors": [3, 5, 11, 21]},
                          _traits(n=24, width=3), min_fold_train=16)
        assert out["space"]["est__n_neighbors"] == [3, 5, 11]
        note = next(n for n in out["notes"] if "dropped" in n["note"])
        assert "16" in note["note"]                    # cites the binding fold size

    def test_knn_grows_with_sqrt_of_n(self):
        out = adapt_space("knn", {"est__n_neighbors": [3, 5, 11, 21]},
                          _traits(n=10_000, width=5), min_fold_train=8000)
        ks = out["space"]["est__n_neighbors"]
        assert ks[-1] == 101                           # ≈ sqrt(10000), made odd
        assert any("sqrt" in n["note"] for n in out["notes"])

    def test_knn_never_empties(self):
        out = adapt_space("knn", {"est__n_neighbors": [3, 5, 11, 21]},
                          _traits(n=6, width=2), min_fold_train=3)
        assert out["space"]["est__n_neighbors"] == [2]  # nearest feasible substituted
        assert any("substituting" in n["note"] for n in out["notes"])

    def test_mlp_architectures_bounded_by_rows(self):
        grid = {"net__hidden_layer_sizes": [(64,), (128, 64), (64, 32)]}
        out = adapt_space("neural_net", grid, _traits(n=3000, width=6), 2400)
        kept = out["space"]["net__hidden_layer_sizes"]
        assert (128, 64) not in kept and (64,) in kept and (64, 32) in kept
        note = next(n["note"] for n in out["notes"])
        assert "weights" in note and "3,000" in note

    def test_mlp_keeps_the_smallest_when_all_are_too_big(self):
        grid = {"net__hidden_layer_sizes": [(64,), (128, 64)]}
        out = adapt_space("neural_net", grid, _traits(n=100, width=4), 80)
        assert out["space"]["net__hidden_layer_sizes"] == [(64,)]

    def test_boosting_loses_unlimited_depth_on_small_folds(self):
        grid = {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [3, 6, None]}
        out = adapt_space("gradient_boosting", grid, _traits(n=600, width=4), 480)
        assert out["space"]["max_depth"] == [3, 6]
        assert any("memorise" in n["note"] for n in out["notes"])

    def test_boosting_keeps_unlimited_depth_on_big_folds(self):
        grid = {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [3, 6, None]}
        out = adapt_space("lightgbm", grid, _traits(n=20_000, width=4), 16_000)
        assert out["space"]["max_depth"] == [3, 6, None]

    def test_single_tree_depths_redundant_with_none_are_removed(self):
        grid = {"max_depth": [None, 5, 10, 20], "min_samples_leaf": [1, 2, 5]}
        out = adapt_space("decision_tree", grid, _traits(n=150, width=4), 120)
        # 2^10 = 1024 > 120 rows: depths 10 and 20 grow identically to None here
        assert out["space"]["max_depth"] == [None, 5]
        assert any("redundant" in n["note"] for n in out["notes"])

    def test_wide_data_extends_regularisation_both_directions(self):
        wide = _traits(n=150, width=60, problem=ProblemType.REGRESSION)
        assert wide["rows_per_feature"] < 10
        ridge = adapt_space("linear", {"alpha": [0.1, 1.0, 10.0, 100.0]}, wide, 120)
        assert ridge["space"]["alpha"][-1] == 1000.0
        logit = adapt_space("logistic", {"C": [0.01, 0.1, 1.0, 10.0]}, wide, 120)
        assert logit["space"]["C"][0] == 0.001
        for out in (ridge, logit):
            assert any("rows per encoded feature" in n["note"] for n in out["notes"])

    def test_wide_data_drops_full_feature_bagging(self):
        wide = _traits(n=150, width=60)
        out = adapt_space("random_forest", {"max_features": ["sqrt", 0.5, 1.0]}, wide, 120)
        assert 1.0 not in out["space"]["max_features"]

    def test_comfortable_data_is_left_alone(self):
        t = _traits(n=5000, width=6)
        gbm = adapt_space("gradient_boosting",
                          {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [3, 6, None]},
                          t, 4000)
        assert gbm["notes"] == []
        assert gbm["space"] == {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [3, 6, None]}
        ridge = adapt_space("linear", {"alpha": [0.1, 1.0, 10.0, 100.0]}, t, 4000)
        assert ridge["notes"] == []

    def test_every_note_cites_a_measured_number(self):
        t = _traits(n=120, width=45)
        for mid, grid in [
            ("knn", {"est__n_neighbors": [3, 5, 11, 21]}),
            ("neural_net", {"net__hidden_layer_sizes": [(64,), (128, 64)]}),
            ("gradient_boosting", {"max_depth": [3, 6, None]}),
            ("logistic", {"C": [0.01, 0.1, 1.0, 10.0]}),
        ]:
            for n in adapt_space(mid, grid, t, 96)["notes"]:
                assert any(ch.isdigit() for ch in n["note"]), (mid, n)

    def test_adaptation_is_deterministic(self):
        t = _traits(n=300, width=20)
        grid = {"est__n_neighbors": [3, 5, 11, 21], "est__C": [0.1, 1.0, 10.0]}
        assert adapt_space("knn", grid, t, 240) == adapt_space("knn", grid, t, 240)


# ── the method is arithmetic, not taste ────────────────────
class TestMethodResolution:
    def test_auto_prefers_grid_when_the_space_fits_the_budget(self):
        r = resolve_method("auto", 12, 25, optuna_ok=True)
        assert r["method"] == "grid" and r["n_settings"] == 12
        assert "12" in r["reason"] and "25" in r["reason"]

    def test_auto_samples_when_the_space_exceeds_the_budget(self):
        r = resolve_method("auto", 72, 25, optuna_ok=True)
        assert r["method"] == "random" and r["n_settings"] == 25
        assert "72" in r["reason"] and "25" in r["reason"]

    def test_explicit_grid_is_exhaustive(self):
        r = resolve_method("grid", 72, 25)
        assert r["method"] == "grid" and r["n_settings"] == 72

    def test_random_with_a_covering_budget_says_so(self):
        r = resolve_method("random", 4, 25)
        assert r["n_settings"] == 4 and "whole space" in r["reason"]

    def test_optuna_falls_back_when_not_installed(self):
        r = resolve_method("optuna", 72, 25, optuna_ok=False)
        assert r["method"] == "random"
        assert "optuna" in r["reason"] and "install" in r["reason"]

    def test_none_prices_zero(self):
        assert resolve_method("none", 72, 25)["n_settings"] == 0

    def test_halving_declares_an_adaptive_schedule(self):
        r = resolve_method("halving", 72, 25)
        assert r["method"] == "halving" and r["n_settings"] is None
        assert "schedule" in r["reason"]


# ── the plan payload: fits arithmetic, honest edge cases ───
class TestPlanArithmetic:
    def _plan(self, ids, n=2000, tuning="auto", budget=25):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(6)})
        y = pd.Series(rng.choice([0, 1], n))
        spec = TrainSpec(target="y", tuning=tuning, tuning_iter=budget)
        return plan_tuning(ids, X, y, None, ProblemType.BINARY, spec)

    def test_fits_are_settings_times_folds_and_totals_sum(self):
        p = self._plan(["gradient_boosting", "logistic"])
        total = 0
        for m in p["models"]:
            assert m["n_fits"] == m["n_settings"] * p["cv_folds"]
            total += m["n_fits"]
        assert p["total_fits"] == total

    def test_a_model_without_a_grid_is_reported_not_hidden(self):
        p = self._plan(["adaboost"])
        m = p["models"][0]
        assert m["tunable"] is False and m["n_fits"] == 0
        assert "defaults" in m["method_reason"]

    def test_an_unknown_id_is_reported_as_custom(self):
        m = self._plan(["my_custom_estimator"])["models"][0]
        assert m["tunable"] is False
        assert "custom" in m["method_reason"]

    def test_booster_availability_is_measured_not_assumed(self):
        m = self._plan(["xgboost"])["models"][0]
        assert m["available"] == _have("xgboost")

    def test_baseline_is_flagged(self):
        p = self._plan(["logistic", "gradient_boosting"])
        assert [m["is_baseline"] for m in p["models"]] == [True, False]

    def test_min_fold_matches_the_real_splitter(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({f"f{i}": rng.normal(size=900) for i in range(4)})
        y = pd.Series(rng.choice([0, 1], 900))
        spec = TrainSpec(target="y", tuning="auto", cv_folds=4)
        p = plan_tuning(["logistic"], X, y, None, ProblemType.BINARY, spec)
        splitter = cv_splitter("random", ProblemType.BINARY, y, None, 4, 42)
        folds = _fold_sizes(splitter, X, y, None)
        assert p["cv_folds"] == len(folds)
        assert p["min_fold_train"] == min(f["train"] for f in folds)

    def test_the_seal_is_stated_with_the_training_rows(self):
        p = self._plan(["logistic"], n=2000)
        assert "2,000" in p["seal"] and "TRAINING" in p["seal"]


# ── the trainer cannot drift from the plan ─────────────────
class TestTrainerSeal:
    def test_trainer_shares_the_plan_functions(self):
        """Identity, not equivalence: the run uses THE functions the plan used,
        so the two cannot disagree without a test failing here."""
        assert trainer_mod.adapt_space is tuning_mod.adapt_space
        assert trainer_mod.resolve_method is tuning_mod.resolve_method
        assert trainer_mod.space_size is tuning_mod.space_size
        assert trainer_mod.min_fold_train_size is tuning_mod.min_fold_train_size

    @staticmethod
    def _df(n=300, seed=0):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        y = (a + 0.5 * rng.normal(size=n) > 0).astype(int)
        return pd.DataFrame({"a": a, "b": b, "y": y})

    def test_auto_resolves_to_grid_and_the_chosen_params_come_from_the_space(self):
        art = train(self._df(), TrainSpec(target="y", models=["logistic"],
                                          tuning="auto", cv_folds=3,
                                          refit_on_full=False))
        m = art.report.leaderboard[0]
        assert m.tuning_method == "grid"          # 4 combos ≤ budget of 25
        assert m.best_params and m.best_params["C"] in [0.01, 0.1, 1.0, 10.0]

    def test_random_respects_the_budget(self):
        art = train(self._df(), TrainSpec(target="y", models=["random_forest"],
                                          tuning="random", tuning_iter=2,
                                          cv_folds=3, refit_on_full=False))
        m = art.report.leaderboard[0]
        assert m.tuning_method == "random"
        assert set(m.best_params) <= {"n_estimators", "max_depth",
                                      "min_samples_leaf", "max_features"}

    def test_no_tuning_records_no_method(self):
        art = train(self._df(), TrainSpec(target="y", models=["logistic"],
                                          cv_folds=3, refit_on_full=False))
        assert art.report.leaderboard[0].tuning_method is None


# ── the threshold seal (the Phase-3 leak fix) ──────────────
class TestThresholdSeal:
    @staticmethod
    def _grouped_df(n_groups=30, per=10, seed=3):
        rng = np.random.default_rng(seed)
        n = n_groups * per
        a = rng.normal(size=n)
        return pd.DataFrame({
            "a": a,
            "b": rng.normal(size=n),
            "g": np.repeat([f"g{i}" for i in range(n_groups)], per),
            "y": (a + 0.4 * rng.normal(size=n) > 0).astype(int),
        })

    def test_threshold_is_in_range_and_reported(self):
        df = TestTrainerSeal._df(400)
        art = train(df, TrainSpec(target="y", models=["logistic"],
                                  tune_threshold=True, cv_folds=3,
                                  refit_on_full=False))
        t = art.report.decision_threshold
        assert t is not None and 0.05 <= t <= 0.95

    def test_threshold_never_reads_the_test_rows(self):
        """Corrupt ONLY the test partition's labels: the holdout metrics must
        move (the corruption reached the test side) while the threshold must
        not (it is chosen out-of-fold on train). The old implementation read
        y_test and fails this."""
        df = self._grouped_df()
        spec = TrainSpec(target="y", group_column="g", models=["logistic"],
                         tune_threshold=True, cv_folds=3, refit_on_full=False)

        # The same shared primitives training uses tell us which groups land in
        # the test partition (a group split ignores y, so flipping labels
        # afterwards cannot move rows between the sides).
        data, X, y, groups_all, _f, _k = resolve_frame(df, spec)
        _, _, _, _, groups_train = holdout_split(
            X, y, groups_all, data, spec, ProblemType.BINARY, "group")
        test_groups = set(df["g"]) - set(pd.Series(groups_train))
        assert test_groups                        # the split actually held groups out

        corrupted = df.copy()
        mask = corrupted["g"].isin(test_groups)
        corrupted.loc[mask, "y"] = 1 - corrupted.loc[mask, "y"]

        art_clean = train(df, spec)
        art_bad = train(corrupted, spec)
        assert art_clean.report.decision_threshold == art_bad.report.decision_threshold
        # sanity: the corruption really did reach the holdout evaluation
        acc = art_clean.report.best.holdout.get("accuracy")
        acc_bad = art_bad.report.best.holdout.get("accuracy")
        assert acc is not None and acc_bad is not None and acc != acc_bad

    def test_no_probability_model_defaults_to_half(self):
        df = TestTrainerSeal._df(300)
        art = train(df, TrainSpec(target="y", models=["ridge_classifier"],
                                  tune_threshold=True, cv_folds=3,
                                  refit_on_full=False))
        assert art.report.decision_threshold == 0.5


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


class TestTuningEndpoint:
    def test_plans_the_selected_models_in_order(self):
        r = client.post(f"{API}/ml/tuning/{_job()}",
                        json={"target": "y", "tuning": "auto",
                              "models": ["gradient_boosting", "logistic"]})
        assert r.status_code == 200, r.text
        b = r.json()
        assert [m["model_id"] for m in b["models"]] == ["gradient_boosting", "logistic"]
        assert b["models_source"] == "selection"
        assert all(m["tunable"] for m in b["models"])
        assert b["total_fits"] == sum(m["n_fits"] for m in b["models"])
        assert b["primary_metric"]

    def test_defaults_to_the_phase2_preselection(self):
        b = client.post(f"{API}/ml/tuning/{_job()}",
                        json={"target": "y", "tuning": "auto"}).json()
        assert b["models_source"] == "phase2_preselection"
        ids = [m["model_id"] for m in b["models"]]
        assert "logistic" in ids                  # the baseline is always preselected

    def test_plan_prices_the_phase1_training_partition(self):
        job_id = _job()
        spec = {"target": "y", "test_size": 0.3, "random_state": 7, "tuning": "auto"}
        split = client.post(f"{API}/ml/split/{job_id}", json=spec).json()
        plan = client.post(f"{API}/ml/tuning/{job_id}", json=spec).json()
        assert plan["traits"]["n_train"] == split["rows"]["train"]
        assert plan["split"]["rows"] == split["rows"]

    def test_explicit_grid_applies_to_every_tunable_model(self):
        b = client.post(f"{API}/ml/tuning/{_job()}",
                        json={"target": "y", "tuning": "grid",
                              "models": ["gradient_boosting", "random_forest"]}).json()
        assert all(m["method"] == "grid" for m in b["models"] if m["tunable"])

    def test_none_prices_zero_fits(self):
        b = client.post(f"{API}/ml/tuning/{_job()}",
                        json={"target": "y", "tuning": "none",
                              "models": ["gradient_boosting"]}).json()
        assert b["total_fits"] == 0
        assert b["models"][0]["tunable"] is False

    def test_unknown_job_404(self):
        r = client.post(f"{API}/ml/tuning/nope", json={"target": "y"})
        assert r.status_code == 404

    def test_bad_target_422(self):
        r = client.post(f"{API}/ml/tuning/{_job()}", json={"target": "nope"})
        assert r.status_code == 422

    def test_bogus_strategy_is_rejected_by_validation(self):
        r = client.post(f"{API}/ml/tuning/{_job()}",
                        json={"target": "y", "tuning": "bogus"})
        assert r.status_code == 422

    def test_the_plan_fits_nothing(self):
        job_id = _job()
        before = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        client.post(f"{API}/ml/tuning/{job_id}", json={"target": "y", "tuning": "auto"})
        after = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        assert before == after

    def test_catalog_offers_auto(self):
        opts = client.get(f"{API}/ml/catalog").json()["tuning_options"]
        assert "auto" in [o["id"] for o in opts]


class TestTunedTrainingEndToEnd:
    def test_selected_models_train_with_the_planned_method(self):
        """Phase 2 selection -> Phase 3 plan -> train: the leaderboard records
        the method the plan resolved, and the chosen params come from a space
        the plan showed."""
        job_id = _job(_frame(600))
        spec = {"target": "y", "models": ["logistic"], "tuning": "auto",
                "cv_folds": 3, "refit_on_full": False}
        plan = client.post(f"{API}/ml/tuning/{job_id}", json=spec).json()
        planned = plan["models"][0]
        assert planned["method"] == "grid"

        run = client.post(f"{API}/ml/train/session/{job_id}", json=spec)
        assert run.status_code == 200, run.text
        row = run.json()["leaderboard"][0]
        assert row["tuning_method"] == planned["method"]
        shown = [float(v) for v in
                 next(p["values"] for p in planned["space"] if p["param"] == "C")]
        assert float(row["best_params"]["C"]) in shown
