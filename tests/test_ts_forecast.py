"""
Forecast mode (T7): horizon labels, purge gaps, baselines, clipping — and the
seal: the preview, the tuning plan, and the run share one transform by
identity, so they cannot disagree about the label or the purge.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.types import TrainSpec
from app.ml import forecast as F
from app.ml import trainer
from app.ml.split import plan_split, cv_splitter

client = TestClient(app)


def frame(n=400):
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    r7 = np.random.default_rng(7)
    signal = 200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
    return pd.DataFrame({
        "ts": rng,
        "power": (signal + r7.normal(0, 8, n)).round(2),
        "physics_est": signal.round(2),
        "temp": (15 + r7.normal(0, 1, n)).round(2),
    })


def spec(**kw):
    base = dict(target="power", time_column="ts", forecast_horizon=4,
                models=["linear"])
    base.update(kw)
    return TrainSpec(**base)


class TestApplyForecastSpec:
    def test_label_is_the_future_value(self):
        df = frame()
        df2, spec2, info = F.apply_forecast_spec(df, spec())
        assert spec2.target == "power__h4"
        assert len(df2) == len(df) - 4
        for i in (0, 57, 200):
            assert float(df2["power__h4"].iloc[i]) == float(df["power"].iloc[i + 4])
        assert info["n_dropped_tail"] == 4 and info["purge_gap"] == 4

    def test_unsorted_input_is_sorted_first(self):
        df = frame().sample(frac=1.0, random_state=1).reset_index(drop=True)
        df2, _s, _i = F.apply_forecast_spec(df, spec())
        assert df2["ts"].is_monotonic_increasing
        assert float(df2["power__h4"].iloc[10]) == float(df2["power"].iloc[14])

    def test_noop_without_horizon(self):
        df = frame()
        df2, spec2, info = F.apply_forecast_spec(df, spec(forecast_horizon=None))
        assert df2 is df and info is None and spec2.target == "power"

    def test_guards(self):
        df = frame()
        with pytest.raises(ValueError, match="time_column"):
            F.apply_forecast_spec(df, spec(time_column=None))
        with pytest.raises(ValueError, match="numeric"):
            F.apply_forecast_spec(df.assign(power=df["power"].astype(str)), spec())
        with pytest.raises(ValueError, match="already exists"):
            F.apply_forecast_spec(df.assign(power__h4=1.0), spec())
        with pytest.raises(ValueError, match="forecast_baseline_col"):
            F.apply_forecast_spec(df, spec(forecast_baseline_col="nope"))

    def test_original_target_stays_a_feature(self):
        df2, spec2, _ = F.apply_forecast_spec(frame(), spec())
        assert "power" in df2.columns and spec2.target != "power"


class TestPurge:
    def test_holdout_gap_arithmetic(self):
        df = frame()
        plan = plan_split(df, spec())
        usable = plan["rows"]["usable"]
        assert usable == len(df) - 4                     # dropped tail
        purged = usable - plan["rows"]["train"] - plan["rows"]["test"]
        assert purged == 4                               # boundary purge
        assert plan["forecast"]["n_purged_at_boundary"] == 4
        assert any("purged" in w for w in plan["warnings"])

    def test_cv_folds_keep_the_gap(self):
        y = pd.Series(np.arange(300.0))
        cv = cv_splitter("time", None, y, None, 5, 42, gap=4)
        X = pd.DataFrame({"a": np.arange(300.0)})
        for tr, va in cv.split(X, y):
            assert min(va) - max(tr) > 4    # gap rows belong to neither side

    def test_seal_identity(self):
        # The trainer and the preview import ONE function — not two copies.
        assert trainer.apply_forecast_spec is F.apply_forecast_spec

    def test_preview_equals_run_partitions(self):
        df = frame()
        s = spec()
        plan = plan_split(df, s)
        runs = trainer.train_candidates(df, s)
        assert plan["rows"]["train"] == len(runs.X_train)
        assert plan["rows"]["test"] == len(runs.X_test)


class TestClipRegressor:
    def test_bounds_predictions(self):
        from sklearn.linear_model import LinearRegression
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        y = pd.Series([10.0, 20.0, 30.0])
        m = F.ClipRegressor(LinearRegression(), clip_min=12.0, clip_max=25.0)
        m.fit(X, y)
        pred = m.predict(pd.DataFrame({"a": [0.0, 2.0, 10.0]}))
        assert pred.min() >= 12.0 and pred.max() <= 25.0
        assert pred[1] == pytest.approx(20.0)

    def test_sklearn_clone_compatible(self):
        from sklearn.base import clone
        from sklearn.linear_model import LinearRegression
        m = F.ClipRegressor(LinearRegression(), clip_min=0.0)
        m2 = clone(m)
        assert m2.clip_min == 0.0


class TestBaselines:
    def test_cv_arithmetic_by_hand(self):
        # Persistence on a pure ramp with step 1 and horizon 1: label = value+1
        # → every persistence error is exactly 1 → RMSE = MAE = 1 per fold.
        n = 100
        X = pd.DataFrame({"power": np.arange(n, dtype="float64")})
        y = pd.Series(np.arange(n, dtype="float64") + 1.0)
        cv = cv_splitter("time", None, y, None, 4, 42, gap=1)
        out = F.baseline_cv_scores(X, y, cv, {"persistence": "power"})
        assert out["persistence"]["cv"]["rmse"]["mean"] == pytest.approx(1.0)
        assert out["persistence"]["cv"]["mae"]["mean"] == pytest.approx(1.0)
        assert out["persistence"]["cv"]["rmse"]["std"] == pytest.approx(0.0)

    def test_holdout_skill_arithmetic(self):
        X_test = pd.DataFrame({"power": [10.0, 20.0]})
        y_test = pd.Series([12.0, 22.0])                # persistence error = 2
        baselines = {"persistence": {"column": "power", "cv": {}}}
        out = F.baseline_holdout_scores(X_test, y_test, baselines,
                                        {"rmse": 1.0, "mae": 1.0})
        b = out["persistence"]
        assert b["holdout"]["rmse"] == pytest.approx(2.0)
        assert b["champion_skill"]["rmse"] == pytest.approx(0.5)   # 1 - 1/2
        assert "skill_note" in b


class TestEndToEnd:
    def test_report_carries_everything(self):
        art = trainer.train(frame(), spec(forecast_baseline_col="physics_est",
                                          clip_min=0.0, clip_max=400.0))
        rep = art.report
        assert rep.forecast["horizon_steps"] == 4
        assert rep.forecast["clip"] == {"min": 0.0, "max": 400.0}
        assert set(rep.baselines) == {"persistence", "physics"}
        for b in rep.baselines.values():
            assert "cv" in b and "holdout" in b and "champion_skill" in b
        skill = rep.baselines["persistence"]["champion_skill"]["rmse"]
        expect = 1 - rep.best.holdout["rmse"] / rep.baselines["persistence"]["holdout"]["rmse"]
        assert skill == pytest.approx(expect, abs=1e-4)

    def test_clip_is_in_the_shipped_pipeline(self):
        art = trainer.train(frame(), spec(clip_min=0.0, clip_max=400.0))
        assert isinstance(art.pipeline.named_steps["model"], F.ClipRegressor)
        wild = frame().drop(columns=["ts"]).iloc[:20].copy()
        wild["power"] = 99_999.0
        pred = art.pipeline.predict(wild[[c for c in art.feature_schema]])
        assert pred.max() <= 400.0 and pred.min() >= 0.0

    def test_manual_selection_keeps_baselines_sealed_then_reveals(self):
        runs = trainer.train_candidates(frame(), spec())
        assert runs.baselines and "persistence" in runs.baselines
        assert "holdout" not in runs.baselines["persistence"]   # still sealed
        art = trainer.evaluate_champion(runs)
        assert "holdout" in art.report.baselines["persistence"]
        assert "champion_skill" in art.report.baselines["persistence"]

    def test_no_baselines_without_forecast(self):
        art = trainer.train(frame(), spec(forecast_horizon=None))
        assert art.report.forecast is None and art.report.baselines is None


class TestService:
    def test_time_column_autofilled_for_ts_jobs(self):
        df = frame()
        up = df.assign(ts=df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"))
        r = client.post("/api/v1/datasets/upload",
                        files={"file": ("p.csv", io.BytesIO(up.to_csv(index=False).encode()), "text/csv")},
                        data={"dataset_type": "time_series"})
        jid = r.json()["job_id"]
        client.post(f"/api/v1/datasets/{jid}/profile")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index")
        for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
            if c["status"] == "pending":
                client.post(f"/api/v1/decisions/{c['id']}/approve")
        client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")

        from app.db.session import SessionLocal
        from app.services.ml_service import train_from_session
        db = SessionLocal()
        out = train_from_session(
            jid, TrainSpec(target="power", forecast_horizon=4, models=["linear"]),
            db, training_mode="trusted")
        db.close()
        assert out["split_strategy"] == "time"
        assert out["forecast"]["horizon_steps"] == 4
        assert "persistence" in out["baselines"]

    def test_spec_body_passthrough(self):
        from app.api.routes.ml import SpecBody
        s = SpecBody(target="power", forecast_horizon=16,
                     forecast_baseline_col="physics_est",
                     clip_min=0.0, clip_max=2000.0).to_spec()
        assert s.forecast_horizon == 16
        assert s.forecast_baseline_col == "physics_est"
        assert s.clip_max == 2000.0


class TestNotebook:
    def test_train_horizons_curve(self):
        import prepro_auto
        curve = prepro_auto.train_horizons(frame(), "power", horizons=[1, 4],
                                           time_column="ts", models=["linear"])
        assert list(curve["horizon_steps"]) == [1, 4]
        assert "skill_vs_persistence_rmse" in curve.columns
        assert curve["holdout_rmse"].notna().all()
        # Lead-time honesty: further ahead is harder (or at best equal).
        assert (curve["holdout_rmse"].iloc[1]
                >= curve["holdout_rmse"].iloc[0] - 1e-9)
