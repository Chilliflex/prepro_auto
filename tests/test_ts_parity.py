"""
T11: notebook parity wrap-up + the train-script export for FORECAST runs.

The heavyweight guarantee lives here: the emitted script re-runs a forecast
training in a SUBPROCESS — shifted label built in-script, purge gap, gapped
walk-forward CV, inlined ClipRegressor, persistence + physics baselines —
and every recorded number must reproduce; tampered data must trip it.
"""

import io
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.db.session import SessionLocal

client = TestClient(app)


def _frame(n=600):
    rng = pd.date_range("2024-03-01", periods=n, freq="15min")
    r7 = np.random.default_rng(7)
    signal = 200 + 80 * np.sin(np.arange(n) * 2 * np.pi / 96)
    return pd.DataFrame({
        "ts": rng.strftime("%Y-%m-%d %H:%M:%S"),
        "power": (signal + r7.normal(0, 8, n)).round(2),
        "physics_est": signal.round(2),
        "temp": (15 + 8 * np.sin(np.arange(n) * 2 * np.pi / 96)
                 + r7.normal(0, .5, n)).round(2),
    })


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    df = _frame()
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("p.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                    data={"dataset_type": "time_series"})
    jid = r.json()["job_id"]
    client.post(f"/api/v1/datasets/{jid}/profile")
    client.post(f"/api/v1/datasets/{jid}/stages/time_index")
    for c in client.get(f"/api/v1/datasets/{jid}/decisions?stage=time_index").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve")
    client.post(f"/api/v1/datasets/{jid}/stages/time_index/execute")

    from app.ml.types import TrainSpec
    from app.services.ml_service import train_from_session, export as ml_export
    db = SessionLocal()
    out = train_from_session(
        jid, TrainSpec(target="power", forecast_horizon=4, models=["linear"],
                       forecast_baseline_col="physics_est",
                       clip_min=0.0, clip_max=400.0),
        db, training_mode="trusted")
    from app.models.job import PipelineJob
    from app.services.versioning_service import load_active_dataframe
    frame = load_active_dataframe(db.get(PipelineJob, jid), db)
    db.close()

    tmp = tmp_path_factory.mktemp("t11")
    data_path = tmp / "prepared.csv"
    frame.to_csv(data_path, index=False)
    exp = ml_export(out["run_id"], "train_script")
    return {"jid": jid, "rid": out["run_id"], "script": exp["path"],
            "data": str(data_path), "frame": frame, "tmp": tmp}


class TestForecastScript:
    def test_script_is_standalone_and_forecast_aware(self, env):
        text = open(env["script"], encoding="utf-8").read()
        assert "FORECAST_HORIZON = 4" in text
        assert "build_forecast_target" in text
        assert "gap=FORECAST_HORIZON" in text
        assert "train_end = max(1, cut - FORECAST_HORIZON)" in text
        assert "class ClipRegressor" in text        # inlined
        assert "from app." not in text              # standalone
        assert "import prepro" not in text
        assert '"baselines"' in text or "'baselines'" in text

    def test_every_number_reproduces_in_a_subprocess(self, env):
        p = subprocess.run([sys.executable, env["script"],
                            "--data", env["data"], "--tol", "1e-6"],
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout + p.stderr
        assert "ALL REPRODUCED" in p.stdout
        assert "baseline persistence rmse" in p.stdout
        assert "baseline physics rmse" in p.stdout
        assert p.stdout.count("[OK]") >= 10

    def test_tampered_data_trips_the_checks(self, env):
        bad = env["frame"].copy()
        bad["power"] = bad["power"].sample(frac=1.0, random_state=1).to_numpy()
        bad_path = env["tmp"] / "tampered.csv"
        bad.to_csv(bad_path, index=False)
        p = subprocess.run([sys.executable, env["script"],
                            "--data", str(bad_path), "--tol", "1e-6"],
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 1
        assert "MISMATCH" in p.stdout

    def test_missing_source_target_fails_loudly(self, env):
        bad = env["frame"].drop(columns=["power"])
        bad_path = env["tmp"] / "no_target.csv"
        bad.to_csv(bad_path, index=False)
        p = subprocess.run([sys.executable, env["script"],
                            "--data", str(bad_path)],
                           capture_output=True, text=True, timeout=600)
        assert p.returncode != 0
        assert "missing required columns" in (p.stdout + p.stderr)

    def test_non_forecast_script_unchanged(self, env):
        from app.ml.types import TrainSpec
        from app.services.ml_service import train_from_session, export as ml_export
        db = SessionLocal()
        out = train_from_session(
            env["jid"], TrainSpec(target="power", time_column="ts",
                                  models=["linear"]),
            db, training_mode="trusted")
        db.close()
        text = open(ml_export(out["run_id"], "train_script")["path"],
                    encoding="utf-8").read()
        assert "build_forecast_target" not in text
        assert "FORECAST_HORIZON = None" in text
        assert "gap=FORECAST_HORIZON" not in text


class TestParity:
    def test_train_result_contract(self, env):
        import prepro_auto
        res = prepro_auto.train(env["frame"], "power", time_column="ts",
                                forecast_horizon=4, models=["linear"],
                                importance=True)
        ct = res.contract()
        assert ct["forecast"]["horizon_steps"] == 4
        assert ct["importance_available"] is True
        assert ct["n_required_columns"] == 3

    def test_session_contract_and_prune(self, env):
        from app.notebook import Session as NbSession
        from app.ml.types import TrainSpec
        from app.services.ml_service import train_from_session
        db = SessionLocal()
        out = train_from_session(
            env["jid"], TrainSpec(target="power", forecast_horizon=4,
                                  models=["linear"], importance=True),
            db, training_mode="trusted")
        db.close()
        s = NbSession(env["jid"], 1)
        ct = s.contract(out["run_id"])
        assert ct["run_id"] == out["run_id"]
        with pytest.raises(ValueError, match="[Nn]othing to prune"):
            s.prune_run(out["run_id"], 0.000001)   # all-signal fixture

    def test_phase_wrappers_pass_forecast_fields(self):
        from prepro_auto._phases import _spec
        sp = _spec("power", forecast_horizon=16, clip_max=2000.0,
                   time_column="ts")
        assert sp.forecast_horizon == 16 and sp.clip_max == 2000.0
