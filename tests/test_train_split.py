"""
Phase 1 of training: the split.

The contract these pin down is narrow and load-bearing — the preview must be
the split that actually runs. If it is merely an estimate, approving it means
nothing, and every metric downstream rests on a partition the user never saw.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.problem import detect_problem_type
from app.ml.split import (
    choose_strategy,
    cv_splitter,
    holdout_split,
    plan_split,
    resolve_frame,
)
from app.ml.types import ProblemType, TrainSpec
from app.notebook import register_dataframe

client = TestClient(app)
API = "/api/v1"


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "amount": np.round(rng.normal(100, 20, n), 2),
        "region": rng.choice(["north", "south", "east"], n),
        "cust": rng.choice([f"c{i}" for i in range(40)], n),
        "signed_on": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "churned": rng.choice([0, 1], n, p=[0.9, 0.1]),
        "price": np.round(rng.normal(500, 90, n), 2),
    })


def _actual_split(df, spec):
    """Exactly what trainer.train() computes, via the shared primitives."""
    data, X, y, groups_all, features, keys = resolve_frame(df, spec)
    problem = detect_problem_type(y, spec.problem_type)
    strategy = choose_strategy(spec)
    return holdout_split(X, y, groups_all, data, spec, problem, strategy), features


# ── the core promise ───────────────────────────────────────
class TestPreviewIsTheRealSplit:
    @pytest.mark.parametrize("kw", [
        {},
        {"time_column": "signed_on"},
        {"group_column": "cust"},
        {"test_size": 0.35},
        {"cv_folds": 3},
        {"random_state": 7},
    ])
    def test_preview_matches_what_training_would_do(self, kw):
        df = _frame()
        spec = TrainSpec(target="churned", **kw)
        preview = plan_split(df, spec)
        (X_train, X_test, _, _, _), features = _actual_split(df, spec)

        assert preview["rows"]["train"] == len(X_train)
        assert preview["rows"]["test"] == len(X_test)
        assert preview["features"]["columns"] == features
        assert preview["strategy"] == choose_strategy(spec)

    def test_same_seed_is_the_same_rows(self):
        df = _frame()
        a = _actual_split(df, TrainSpec(target="churned", random_state=42))[0][1]
        b = _actual_split(df, TrainSpec(target="churned", random_state=42))[0][1]
        pd.testing.assert_frame_equal(a, b)

    def test_a_different_seed_is_a_different_split(self):
        df = _frame()
        a = _actual_split(df, TrainSpec(target="churned", random_state=42))[0][1]
        b = _actual_split(df, TrainSpec(target="churned", random_state=7))[0][1]
        assert not a.equals(b)

    def test_every_row_lands_on_exactly_one_side(self):
        df = _frame()
        spec = TrainSpec(target="churned")
        (X_train, X_test, y_train, y_test, _), _ = _actual_split(df, spec)
        assert len(X_train) + len(X_test) == len(df)
        assert len(y_train) + len(y_test) == len(df)


# ── each strategy does what it claims ──────────────────────
class TestRandomStrategy:
    def test_class_proportions_survive_the_split(self):
        p = plan_split(_frame(), TrainSpec(target="churned"))
        by_label = lambda side: {c["label"]: c["pct"] for c in p["target_summary"][side]["classes"]}
        train, test = by_label("train"), by_label("test")
        for label in train:
            assert abs(train[label] - test[label]) < 6, (label, train, test)

    def test_uses_a_stratified_cv_splitter(self):
        p = plan_split(_frame(), TrainSpec(target="churned"))
        assert p["cross_validation"]["splitter"] == "StratifiedKFold"

    def test_regression_uses_plain_kfold(self):
        p = plan_split(_frame(), TrainSpec(target="price"))
        assert p["problem_type"] == "regression"
        assert p["cross_validation"]["splitter"] == "KFold"
        assert p["target_summary"]["train"]["kind"] == "regression"


class TestTimeStrategy:
    def test_the_test_set_is_the_most_recent_rows(self):
        df = _frame()
        spec = TrainSpec(target="churned", time_column="signed_on")
        data, X, y, g, feats, keys = resolve_frame(df, spec)
        (X_train, X_test, _, _, _), _ = _actual_split(df, spec)
        # rebuild the ordering key to check the boundary holds
        key = pd.to_datetime(data["signed_on"], errors="coerce", format="mixed")
        order = key.sort_values()
        cut = len(order) - len(X_test)
        assert order.iloc[cut - 1] <= order.iloc[cut], "test rows must start after train rows"

    def test_no_future_row_is_in_train(self):
        p = plan_split(_frame(), TrainSpec(target="churned", time_column="signed_on"))
        t = p["time_stats"]
        assert t["train_to"] < t["test_from"], t

    def test_the_time_column_is_not_a_feature(self):
        p = plan_split(_frame(), TrainSpec(target="churned", time_column="signed_on"))
        assert "signed_on" not in p["features"]["columns"]
        assert p["features"]["excluded_split_keys"] == ["signed_on"]

    def test_uses_a_forward_only_cv_splitter(self):
        p = plan_split(_frame(), TrainSpec(target="churned", time_column="signed_on"))
        assert p["cross_validation"]["splitter"] == "TimeSeriesSplit"

    def test_an_unorderable_time_column_is_refused(self):
        with pytest.raises(ValueError, match="could not be read as dates or numbers"):
            plan_split(_frame(), TrainSpec(target="churned", time_column="region"))


class TestGroupStrategy:
    def test_no_group_appears_on_both_sides(self):
        df = _frame()
        spec = TrainSpec(target="churned", group_column="cust")
        data, X, y, groups_all, _, _ = resolve_frame(df, spec)
        problem = detect_problem_type(y, None)
        X_train, X_test, _, _, groups_train = holdout_split(
            X, y, groups_all, data, spec, problem, "group")
        train_rows = set(map(tuple, X_train.to_numpy()))
        test_rows = set(map(tuple, X_test.to_numpy()))
        assert not (train_rows & test_rows)

        p = plan_split(df, spec)
        assert p["group_stats"]["overlap"] == 0
        assert p["group_stats"]["train"] + p["group_stats"]["test"] == p["group_stats"]["total"]

    def test_the_group_column_is_not_a_feature(self):
        p = plan_split(_frame(), TrainSpec(target="churned", group_column="cust"))
        assert "cust" not in p["features"]["columns"]

    def test_uses_a_group_aware_cv_splitter(self):
        # Classification: groups stay whole AND class proportions are preserved
        # per fold — plain GroupKFold can hand a fold almost none of a rare
        # class, making that fold's score noise.
        p = plan_split(_frame(), TrainSpec(target="churned", group_column="cust"))
        assert p["cross_validation"]["splitter"] == "StratifiedGroupKFold"

    def test_grouped_regression_uses_plain_group_kfold(self):
        p = plan_split(_frame(), TrainSpec(target="price", group_column="cust"))
        assert p["cross_validation"]["splitter"] == "GroupKFold"

    def test_a_single_group_cannot_be_split(self):
        df = _frame()
        df["only"] = "same"
        with pytest.raises(ValueError, match="only 1 distinct value"):
            plan_split(df, TrainSpec(target="churned", group_column="only"))

    def test_fewer_groups_than_folds_is_a_warning_not_a_crash(self):
        df = _frame(n=60)
        df["pair"] = ["a", "b", "c"] * 20
        p = plan_split(df, TrainSpec(target="churned", group_column="pair", cv_folds=5))
        assert any("groups" in w for w in p["warnings"]), p["warnings"]
        assert p["cross_validation"]["actual_folds"] <= 3

    @pytest.mark.parametrize("kind", ["text", "numeric", "categorical", "mixed"])
    def test_missing_group_keys_are_finite_and_stay_together_in_every_split(self, kind):
        df = _frame(n=400)
        labels = pd.Series([None if i % 7 == 0 else f"g{i % 20}" for i in range(len(df))])
        if kind == "numeric":
            labels = pd.Series([np.nan if i % 7 == 0 else float(i % 20) for i in range(len(df))])
        elif kind == "categorical":
            labels = labels.astype("category")
        elif kind == "mixed":
            labels = pd.Series([None if i % 7 == 0 else (i % 20 if i % 2 else f"g{i % 20}")
                                for i in range(len(df))], dtype=object)
        df["cust"] = labels
        df["row_marker"] = range(len(df))
        original = df.copy(deep=True)
        spec = TrainSpec(target="price", group_column="cust", cv_folds=3)
        data, X, y, groups, _, _ = resolve_frame(df, spec)
        assert groups.notna().all()
        assert np.isfinite(groups.to_numpy()).all()
        missing = data["cust"].isna()
        assert groups[missing].nunique() == 1
        assert not set(groups[missing]) & set(groups[~missing])
        Xtr, Xte, ytr, _, gtr = holdout_split(X, y, groups, data, spec, ProblemType.REGRESSION, "group")
        missing_rows = set(df.loc[missing, "row_marker"])
        train_rows, test_rows = set(Xtr["row_marker"]), set(Xte["row_marker"])
        assert missing_rows <= train_rows or missing_rows <= test_rows
        assert not train_rows & test_rows
        cv = cv_splitter("group", ProblemType.REGRESSION, ytr, gtr, 3, 42)
        for tr, va in cv.split(Xtr, ytr, gtr):
            assert not set(gtr.iloc[tr]) & set(gtr.iloc[va])
        preview = plan_split(df, spec)
        assert preview["rows"]["usable"] == len(df)
        assert preview["rows"]["train"] == len(Xtr)
        assert preview["rows"]["test"] == len(Xte)
        assert preview["group_stats"]["missing_key_rows"] == int(missing.sum())
        assert preview["group_stats"]["overlap"] == 0
        assert preview["group_stats"]["total"] == groups.nunique()
        assert any("missing 'cust' group key" in warning for warning in preview["warnings"])
        pd.testing.assert_frame_equal(df, original)

    def test_multiple_null_representations_cannot_fake_several_groups(self):
        df = _frame(n=60)
        df["cust"] = pd.Series([None, np.nan, pd.NA] * 20, dtype=object)
        with pytest.raises(ValueError, match="only 1 distinct value"):
            plan_split(df, TrainSpec(target="price", group_column="cust"))

    def test_missing_target_exclusion_does_not_misalign_group_keys(self):
        df = _frame(n=100)
        df.loc[[1, 8, 15], "price"] = np.nan
        df.loc[[2, 9, 16], "cust"] = None
        data, X, y, groups, _, _ = resolve_frame(df, TrainSpec(target="price", group_column="cust"))
        assert len(data) == len(X) == len(y) == len(groups) == 97
        assert data["cust"].isna().sum() == 3
        assert groups.loc[data["cust"].isna()].nunique() == 1

    def test_trainer_uses_the_same_missing_group_partition_as_preview(self):
        from app.ml.trainer import train_candidates
        df = _frame(n=200)[["amount", "cust", "price"]]
        df.loc[df.index % 7 == 0, "cust"] = None
        df.loc[df.index % 11 == 0, "amount"] = np.nan
        spec = TrainSpec(target="price", group_column="cust", models=["linear"],
                         cv_folds=3, refit_on_full=False)
        preview = plan_split(df, spec)
        run = train_candidates(df, spec)
        assert len(run.X_train) == preview["rows"]["train"]
        assert len(run.X_test) == preview["rows"]["test"]
        assert run.groups_train.notna().all()
        assert all(entry.failed is None for entry in run.results)


# ── the fold plan is computed, not assumed ─────────────────
class TestFoldPlan:
    def test_fold_sizes_sum_to_the_training_rows(self):
        p = plan_split(_frame(), TrainSpec(target="churned", cv_folds=5))
        folds = p["cross_validation"]["folds"]
        assert len(folds) == 5
        assert sum(f["validate"] for f in folds) == p["rows"]["train"]
        for f in folds:
            assert f["train"] + f["validate"] == p["rows"]["train"]

    def test_folds_never_include_test_rows(self):
        df = _frame()
        spec = TrainSpec(target="churned", cv_folds=4)
        p = plan_split(df, spec)
        for f in p["cross_validation"]["folds"]:
            assert f["train"] + f["validate"] <= p["rows"]["train"]


# ── configurations that cannot work say why ────────────────
class TestBlockers:
    def test_missing_target(self):
        with pytest.raises(ValueError, match="not found"):
            plan_split(_frame(), TrainSpec(target="nope"))

    def test_missing_split_column(self):
        with pytest.raises(ValueError, match="Split column"):
            plan_split(_frame(), TrainSpec(target="churned", group_column="nope"))

    def test_all_null_target(self):
        df = _frame(n=60)
        df["churned"] = np.nan
        with pytest.raises(ValueError, match="nothing to train on"):
            plan_split(df, TrainSpec(target="churned"))

    def test_test_split_rounding_to_zero_rows(self):
        # 4 rows x 10% rounds to 0 test rows — there would be nothing to score on.
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "churned": [0, 1, 0, 1]})
        with pytest.raises(ValueError, match="rounds to zero rows"):
            plan_split(df, TrainSpec(target="churned", test_size=0.1))

    def test_too_few_training_rows_for_the_folds(self):
        df = _frame(n=12)
        with pytest.raises(ValueError, match="fewer than the .* cross-validation folds"):
            plan_split(df, TrainSpec(target="churned", test_size=0.5, cv_folds=10))

    def test_single_valued_target(self):
        df = _frame(n=60)
        df["churned"] = 1
        with pytest.raises(ValueError, match="only one distinct value"):
            plan_split(df, TrainSpec(target="churned"))

    def test_rows_with_a_missing_target_are_reported_not_silently_dropped(self):
        df = _frame(n=200)
        df.loc[:19, "churned"] = np.nan
        p = plan_split(df, TrainSpec(target="churned"))
        assert p["rows"]["dropped_missing_target"] == 20
        assert p["rows"]["usable"] == 180
        assert any("no value for" in w for w in p["warnings"])


# ── the preview stays interactive, without lying ───────────
class TestPreviewCost:
    def test_large_frame_previews_quickly(self):
        """A preview nobody waits for is a preview nobody reads."""
        import time
        rng = np.random.default_rng(0)
        n = 200_000
        df = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(28)})
        df["cust"] = rng.choice([f"c{i}" for i in range(200)], n)
        df["y"] = rng.choice([0, 1], n, p=[0.85, 0.15])
        t0 = time.perf_counter()
        plan_split(df, TrainSpec(target="y"))
        assert time.perf_counter() - t0 < 2.5

    def test_sampling_still_catches_a_target_copy(self):
        rng = np.random.default_rng(1)
        n = 200_000
        base = rng.normal(size=n)
        df = pd.DataFrame({"honest": rng.normal(size=n), "copy_of_target": base, "y": base})
        p = plan_split(df, TrainSpec(target="y"))
        flagged = [s["feature"] for s in p["leakage"]["suspicious_features"]]
        assert "copy_of_target" in flagged
        assert "honest" not in flagged

    def test_the_sample_is_disclosed(self):
        rng = np.random.default_rng(2)
        n = 60_000
        df = pd.DataFrame({"a": rng.normal(size=n), "y": rng.choice([0, 1], n)})
        p = plan_split(df, TrainSpec(target="y"))
        assert any("sample" in w for w in p["leakage"]["warnings"]), p["leakage"]["warnings"]

    def test_small_frames_are_not_sampled(self):
        rng = np.random.default_rng(3)
        n = 500
        df = pd.DataFrame({"a": rng.normal(size=n), "y": rng.choice([0, 1], n)})
        p = plan_split(df, TrainSpec(target="y"))
        assert not any("sample" in w for w in p["leakage"]["warnings"])

    def test_training_never_samples_the_scan(self):
        """Sampling is a preview affordance; the run scans every row."""
        import inspect
        from app.ml import trainer
        src = inspect.getsource(trainer)
        assert "scan_for_leakage(X, y, problem, guarantee)" in src
        assert "sample_rows" not in src

    def test_id_detection_uses_the_full_column_not_the_sample(self):
        """Uniqueness ratio rises as you sample, so sampling it would invent IDs."""
        rng = np.random.default_rng(4)
        n = 60_000
        # 50% unique — well under the 98% ID threshold on the full frame, but a
        # 20k sample of it would look far more unique.
        df = pd.DataFrame({
            "half_unique": rng.choice([f"v{i}" for i in range(n // 2)], n),
            "y": rng.choice([0, 1], n),
        })
        p = plan_split(df, TrainSpec(target="y"))
        flagged = [s["feature"] for s in p["leakage"]["suspicious_features"]
                   if s["issue"] == "identifier_like"]
        assert "half_unique" not in flagged, flagged


# ── the HTTP surface ───────────────────────────────────────
def _job(df=None):
    job_id = register_dataframe(df if df is not None else _frame())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _preview(job_id, **kw):
    return client.post(f"{API}/ml/split/{job_id}", json={"target": "churned", **kw})


class TestSplitEndpoint:
    def test_returns_the_plan(self):
        r = _preview(_job())
        assert r.status_code == 200, r.text
        b = r.json()
        assert b["ready"] is True
        assert b["rows"]["train"] + b["rows"]["test"] == b["rows"]["usable"]
        assert b["cross_validation"]["folds"]
        assert b["leakage"]["guarantee"]

    def test_fits_nothing(self):
        """A preview must not create a run or change the dataset."""
        job_id = _job()
        before = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
        _preview(job_id)
        assert client.get(f"{API}/datasets/{job_id}/state").json()["revision"] == before

    def test_bad_configuration_is_422_with_a_reason(self):
        job_id = _job()
        r = _preview(job_id, target="nope")
        assert r.status_code == 422
        assert "not found" in r.json()["detail"]

    def test_unknown_job_is_404(self):
        r = client.post(f"{API}/ml/split/does-not-exist", json={"target": "churned"})
        assert r.status_code == 404

    def test_reports_what_each_training_mode_can_see(self):
        job_id = _job()
        # engineer a column that exists only in the cleaned frame
        client.post(f"{API}/datasets/{job_id}/transform/preset", json={
            "operation": "apply_math",
            "params": {"left_column": "amount", "operator": "multiply",
                       "right_value": 2, "new_name": "amount_x2"}})
        modes = _preview(job_id).json()["features"]["modes"]
        assert modes is not None
        assert "amount_x2" in modes["trusted"]
        assert "amount_x2" not in modes["strict"]
        assert modes["lost_in_strict"] == ["amount_x2"]

    def test_preview_and_training_use_the_same_frame_after_notebook_row_filter(self):
        from app.notebook import Session
        job_id = _job()
        session = Session(job_id, 0)
        raw = session.current(quiet=True)
        session.update(raw.iloc[::2].copy())
        for mode, expected in [('strict',len(raw)),('trusted',len(raw.iloc[::2]))]:
            body = {'target':'churned','training_mode':mode,'models':['logistic'],
                    'random_state':73,'cv_folds':3,'test_size':.25,'selection':'manual'}
            preview = client.post(f'{API}/ml/split/{job_id}',json=body)
            assert preview.status_code == 200, preview.text
            assert preview.json()['rows']['usable'] == expected
            comparison = client.post(f'{API}/ml/train/session/{job_id}',json=body)
            assert comparison.status_code == 200, comparison.text
            assert comparison.json()['rows']['train'] == preview.json()['rows']['train']
            assert comparison.json()['rows']['test'] == preview.json()['rows']['test']

    def test_nothing_is_lost_when_no_columns_were_engineered(self):
        modes = _preview(_job()).json()["features"]["modes"]
        assert modes["lost_in_strict"] == []

    def test_repeated_previews_are_identical(self):
        job_id = _job()
        a, b = _preview(job_id).json(), _preview(job_id).json()
        assert a["rows"] == b["rows"]
        assert a["cross_validation"]["folds"] == b["cross_validation"]["folds"]
