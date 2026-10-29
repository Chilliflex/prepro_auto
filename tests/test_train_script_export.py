"""
C2: the training-script export.

The contract: the emitted script re-runs the training outside the app — pinned
columns, same split and seed, same preprocessing, the champion in its shipping
configuration — and CHECKS ITSELF against the recorded numbers, exiting 0 only
when everything matches. The tests execute the generated scripts in a
subprocess: trusted scripts from a bare directory (proving they are standalone
pandas+sklearn), strict scripts with prepro-auto importable (as their header
requires), and a tampered dataset must make the script fail loudly.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.train_script_export import emit_train_script
from app.ml.trainer import train
from app.ml.types import TrainSpec
from app.notebook import register_dataframe
from app.services import ml_service

client = TestClient(app)
API = "/api/v1"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(script, data, *, tmp, strict=False, timeout=300):
    """Execute an emitted script. Trusted scripts run from a bare directory —
    if they secretly needed the repo, the import would fail here."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if strict:
        env["PYTHONPATH"] = REPO
    return subprocess.run([sys.executable, str(script), "--data", str(data)],
                          capture_output=True, text=True, timeout=timeout,
                          cwd=str(tmp), env=env)


def _bin_df(n=900, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": rng.normal(size=n),
                         "city": rng.choice([f"c{i}" for i in range(30)], n),
                         "y": np.where(a > 1.0, "event", "common")})


class TestTrustedReproduction:
    def test_numeric_text_and_repeated_categories_reproduce_standalone(self, tmp_path):
        rng = np.random.default_rng(15)
        n = 400
        area = rng.integers(500, 3000, n)
        df = pd.DataFrame({'area': area.astype(str),
                           'location': [f'place{i % 40}' for i in range(n)],
                           'y': area * .1 + rng.normal(0, 4, n)})
        df.loc[0, 'area'] = 'bad-range'
        art = train(df, TrainSpec(target='y', models=['linear'], cv_folds=3))
        csv = tmp_path / 'data.csv'
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / 'train.py')
        result = _run(script, csv, tmp=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
        assert 'ALL REPRODUCED' in result.stdout

    def test_historical_frequency_routing_is_preserved(self, tmp_path, monkeypatch):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from app.ml.encoders import FrequencyEncoder
        from app.ml import trainer

        def legacy(frame):
            return ColumnTransformer([
                ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                                  ('scale', StandardScaler())]), ['a', 'b']),
                ('freq', FrequencyEncoder(), ['city'])], verbose_feature_names_out=False)
        monkeypatch.setattr(trainer, 'build_finisher', legacy)
        df = _bin_df(n=300)
        art = train(df, TrainSpec(target='y', models=['logistic'], cv_folds=3))
        csv = tmp_path / 'data.csv'
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / 'train.py')
        result = _run(script, csv, tmp=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr

    def test_grouped_run_with_missing_keys_reproduces(self, tmp_path):
        df = _bin_df(n=300)
        df["entity"] = [None if i % 7 == 0 else f"g{i % 30}" for i in range(len(df))]
        art = train(df, TrainSpec(target="y", group_column="entity", models=["logistic"],
                                  cv_folds=3, refit_on_full=False))
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / "train.py")
        result = _run(script, csv, tmp=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "ALL REPRODUCED" in result.stdout

    def test_binary_tuned_calibrated_threshold_reproduces(self, tmp_path):
        """The hardest configuration: tuned params, calibration (candidate and
        champion are different models), an OOF threshold, string labels with a
        minority event class, a high-cardinality categorical."""
        df = _bin_df()
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  tuning="auto", tune_threshold=True,
                                  calibrate=True, refit_on_full=False))
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / "train.py")
        r = _run(script, csv, tmp=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ALL REPRODUCED" in r.stdout
        assert "decision_threshold" in r.stdout          # the tuned cutoff checked too

    def test_tampered_data_fails_loudly(self, tmp_path):
        df = _bin_df()
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        script = emit_train_script(art, tmp_path / "train.py")
        bad = df.copy()
        bad["y"] = np.random.default_rng(1).permutation(bad["y"].to_numpy())
        csv = tmp_path / "tampered.csv"
        bad.to_csv(csv, index=False)
        r = _run(script, csv, tmp=tmp_path)
        assert r.returncode == 1, r.stdout + r.stderr
        assert "MISMATCH" in r.stdout

    def test_regression_with_refit_on_full_reproduces(self, tmp_path):
        """refit_on_full changes the SHIPPED artifact, not the recorded metrics
        — the script must still reproduce them (config cloned, fit on train)."""
        rng = np.random.default_rng(2)
        n = 800
        a = rng.normal(size=n)
        df = pd.DataFrame({"a": a, "b": rng.normal(size=n),
                           "y": 3 * a + rng.normal(size=n)})
        art = train(df, TrainSpec(target="y", models=["linear"], cv_folds=3,
                                  refit_on_full=True))
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / "train.py")
        r = _run(script, csv, tmp=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "test rmse" in r.stdout and "test r2" in r.stdout

    def test_group_split_reproduces(self, tmp_path):
        rng = np.random.default_rng(3)
        n = 600
        a = rng.normal(size=n)
        df = pd.DataFrame({"a": a, "b": rng.normal(size=n),
                           "g": np.repeat([f"g{i}" for i in range(30)], n // 30),
                           "y": (a + 0.4 * rng.normal(size=n) > 0).astype(int)})
        art = train(df, TrainSpec(target="y", group_column="g",
                                  models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / "train.py")
        assert "GroupShuffleSplit" in script.read_text(encoding="utf-8")
        r = _run(script, csv, tmp=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr

    def test_time_split_reproduces(self, tmp_path):
        rng = np.random.default_rng(4)
        n = 500
        t = np.arange(n)
        df = pd.DataFrame({
            "x": rng.normal(size=n),
            "when": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
            "y": 0.01 * t + rng.normal(size=n),
        })
        art = train(df, TrainSpec(target="y", time_column="when",
                                  models=["linear"], cv_folds=3,
                                  refit_on_full=False))
        csv = tmp_path / "data.csv"
        df.to_csv(csv, index=False)
        script = emit_train_script(art, tmp_path / "train.py")
        assert "TimeSeriesSplit" in script.read_text(encoding="utf-8")
        r = _run(script, csv, tmp=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr

    def test_trusted_script_is_standalone(self, tmp_path):
        df = _bin_df()
        art = train(df, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                                  refit_on_full=False))
        text = emit_train_script(art, tmp_path / "train.py").read_text(encoding="utf-8")
        assert "from app." not in text               # no hidden dependency
        assert "import prepro" not in text and "pip install" not in text
        assert art.report.run_id in text
        assert repr(list(art.feature_schema.keys())) in text   # columns pinned
        # no machine-local paths leak into a shareable artifact
        assert REPO.lower() not in text.lower()


class TestStrictReproduction:
    def test_strict_run_reproduces_from_the_raw_upload(self, tmp_path):
        """A strict run replays the recipe from raw inside every fold; the
        script embeds that recipe and rebuilds it via prepro-auto."""
        df = _bin_df(n=700, seed=5)
        job_id = register_dataframe(df)
        client.post(f"{API}/datasets/{job_id}/profile")
        out = ml_service.train_from_session(
            job_id, TrainSpec(target="y", models=["logistic"], cv_folds=3,
                              refit_on_full=False),
            db=None if False else _db(), training_mode="strict")
        assert out["leakage_guarantee"] == "strict"
        path = os.path.abspath(ml_service.export(out["run_id"], "train_script")["path"])
        text = open(path, encoding="utf-8").read()
        assert "PreproRecipe" in text and "pip install prepro-auto" in text
        csv = tmp_path / "raw.csv"
        df.to_csv(csv, index=False)
        r = _run(path, csv, tmp=tmp_path, strict=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ALL REPRODUCED" in r.stdout


def _db():
    from app.db.session import get_db, init_db
    init_db()
    return next(get_db())


class TestExportSurface:
    def _run_id(self):
        df = _bin_df(n=400, seed=6)
        job_id = register_dataframe(df)
        client.post(f"{API}/datasets/{job_id}/profile")
        b = client.post(f"{API}/ml/train/session/{job_id}",
                        json={"target": "y", "models": ["logistic"],
                              "cv_folds": 3, "refit_on_full": False}).json()
        return b["run_id"]

    def test_endpoint_serves_the_script(self):
        r = client.get(f"{API}/ml/runs/{self._run_id()}/export?fmt=train_script")
        assert r.status_code == 200, r.text
        text = r.content.decode("utf-8")
        assert "ALL REPRODUCED" in text and "def split(" in text

    def test_pending_runs_cannot_export_a_script(self):
        df = _bin_df(n=400, seed=7)
        job_id = register_dataframe(df)
        client.post(f"{API}/datasets/{job_id}/profile")
        pend = client.post(f"{API}/ml/train/session/{job_id}",
                           json={"target": "y", "models": ["logistic"],
                                 "cv_folds": 3, "selection": "manual",
                                 "refit_on_full": False}).json()
        r = client.get(f"{API}/ml/runs/{pend['run_id']}/export?fmt=train_script")
        assert r.status_code == 409

    def test_unknown_format_is_rejected(self):
        r = client.get(f"{API}/ml/runs/nope/export?fmt=magic")
        assert r.status_code == 422
