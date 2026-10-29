"""Exercise the file-based skill ZIP with installed application code.

Set PREPRO_SKILL_TEST_PYTHON to a Python with prepro-auto==4.0.0 installed.
The integration tests start/stop only their own isolated loopback process.
"""
import csv
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "integrations/agensi/prepro-auto/scripts/prepro_auto_agent.py"
spec = importlib.util.spec_from_file_location("agensi_client", SCRIPT)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_training_uuid_serialization_preserved():
    run = helper.uuid.uuid4().hex
    assert helper.identifier(run) == run


@pytest.mark.parametrize("url", ["https://127.0.0.1:8765", "http://example.com:8765",
    "http://localhost:8765", "http://127.0.0.1:8765/path", "http://user@127.0.0.1:8765",
    "http://127.0.0.1:8765?token=x"])
def test_remote_or_ambiguous_destination_refused(url):
    with pytest.raises(helper.SkillError):
        helper.local_base(url)


def test_redirect_cannot_send_dataset_to_another_host():
    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "https://example.com/private-data")
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = helper.Client(f"http://127.0.0.1:{server.server_port}", 2)
        with pytest.raises(helper.SkillError, match="redirect refused"):
            client.request("/api/v1/test")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.skipif(os.environ.get("PREPRO_SKILL_TEST_INSTALL") != "1",
                    reason="Set PREPRO_SKILL_TEST_INSTALL=1 for fresh PyPI installation")
def test_file_setup_installs_pinned_public_package(tmp_path):
    work = tmp_path / "runtime"
    result = subprocess.run([sys.executable, str(SCRIPT.with_name("setup.py")), "--workspace", str(work)], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert result.returncode == 0, result.stderr + result.stdout
    configured = json.loads(result.stdout)
    assert configured["package_version"] == "4.0.0"
    assert Path(configured["python"]).is_file()
    assert not (tmp_path / "scripts").exists()
    assert not (work / "prepro_auto_agent.py").exists()
    assert not (work / "requirements.txt").exists()


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    python = os.environ.get("PREPRO_SKILL_TEST_PYTHON")
    if not python:
        pytest.skip("Set PREPRO_SKILL_TEST_PYTHON for installed-package integration tests")
    python = str(Path(python).resolve())
    folder = tmp_path_factory.mktemp("standalone skill with spaces")
    build_spec = importlib.util.spec_from_file_location("build_skill", ROOT / "integrations/agensi/build_skill.py")
    builder = importlib.util.module_from_spec(build_spec)
    build_spec.loader.exec_module(builder)
    archive = builder.build(folder / "skill.zip")
    skill = folder / "input data"
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == set(builder.FILES)
        bundle.extractall(skill)  # Archive was just built from the explicit allowlist.
    executable = skill / "scripts/prepro_auto_agent.py"
    work = folder / "runtime workspace"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def cli(*args, ok=True):
        result = subprocess.run([sys.executable, "-I", str(executable),
            "--workspace", str(work), "--timeout", "300", *map(str, args)], cwd=folder,
            capture_output=True, text=True, encoding="utf-8", timeout=360)
        if ok:
            assert result.returncode == 0, result.stderr + result.stdout
            return json.loads(result.stdout)
        assert result.returncode != 0, result.stdout
        return json.loads(result.stderr)

    cli("setup", "--python", python, "--port", port)
    # Unrelated inherited mode/provider/storage must not change the helper store.
    original = {key: os.environ.get(key) for key in ("DEBUG", "API_PREFIX", "DATABASE_URL", "LLM_PROVIDER")}
    os.environ.update(DEBUG="release", API_PREFIX="/wrong-prefix", DATABASE_URL="sqlite:///unrelated.db", LLM_PROVIDER="groq")
    try:
        cli("start")
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    try:
        yield cli, skill, work, port
    finally:
        cli("stop")
        for _ in range(80):
            try:
                with socket.create_connection(("127.0.0.1", port), .2):
                    pass
            except OSError:
                break
            time.sleep(.1)


def upload_demo(runtime):
    cli, skill, _, _ = runtime
    return cli("upload", "--file", skill / "examples/sample.csv")


def test_standalone_ui_real_rows_and_workspace_identity(runtime):
    cli, _, work, port = runtime
    uploaded = upload_demo(runtime)
    result = cli("inspect")
    assert result["data"]["row_count"] == 10
    assert result["data"]["sample"][1]["bath"] == 3
    assert result["workbench_url"].endswith("?job=" + uploaded["job_id"])
    with urlopen(result["workbench_url"]) as response:
        assert response.status == 200
        assert b"<html" in response.read().lower()
    assert cli("start")["started"] is False
    assert cli("doctor")["runtime"]["workspace_id"] == helper.settings(work)["workspace_id"]
    # A second config pointing to this port must not adopt or terminate it.
    other = work.parent / "other workspace"
    config = helper.settings(work).copy()
    config["workspace_id"] = str(helper.uuid.uuid4())
    helper.save_json(other / "config.json", config)
    with pytest.raises(helper.SkillError, match="another workspace"):
        helper.start(other, 1)
    assert cli("doctor")["runtime"]["pid"] > 0
    assert (work / "prepro_auto.db").exists()
    assert not (work / "unrelated.db").exists()
    assert not list(work.rglob("*.py"))  # Selected interpreter is outside this workspace.


def test_preview_approval_boundary_replay_and_export(runtime):
    cli, _, work, _ = runtime
    upload_demo(runtime)
    before = cli("state")
    proposal = cli("preview", "--expression", "df[df['bath'] <= df['size'] + 1]")
    assert cli("state")["revision"] == before["revision"]
    assert "needs --approve" in cli("apply", "--proposal", proposal["id"], ok=False)["error"]
    cli("apply", "--proposal", proposal["id"], "--approve")
    rows = cli("inspect", "--rows", 20)["data"]
    assert rows["row_count"] == 7
    ids = {row["id"] for row in rows["sample"]}
    assert 2 in ids and 3 not in ids and 5 not in ids and 7 not in ids
    assert "already attempted" in cli("apply", "--proposal", proposal["id"], "--approve", ok=False)["error"]
    destination = work / "exports/cleaned.csv"
    cli("export", "--format", "csv", "--output", destination)
    with destination.open(newline="", encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream))) == 7
    assert "already exists" in cli("export", "--format", "csv", "--output", destination, ok=False)["error"]
    cli("undo", "--approve")
    assert cli("inspect")["data"]["row_count"] == 10
    cli("redo", "--approve")
    assert cli("inspect")["data"]["row_count"] == 7


def test_stale_and_cross_job_proposals_blocked(runtime):
    cli, _, _, _ = runtime
    upload_demo(runtime)
    old = cli("preview", "--expression", "df.drop(columns=['id'])")
    fresh = cli("preview", "--expression", "df.drop(columns=['location'])")
    cli("apply", "--proposal", fresh["id"], "--approve")
    assert "changed since" in cli("apply", "--proposal", old["id"], "--approve", ok=False)["error"]
    pending = cli("preview", "--expression", "df.drop(columns=['id'])")
    upload_demo(runtime)
    assert "another job" in cli("apply", "--proposal", pending["id"], "--approve", ok=False)["error"]


def test_cleaning_evidence_comes_from_actual_missing_row(runtime):
    cli, _, _, _ = runtime
    upload_demo(runtime)
    cli("profile")
    before = cli("state")["revision"]
    analysis = cli("analyze", "--stage", "missing_values")
    assert cli("state")["revision"] == before
    cards = analysis["cards"]
    bath = next(card for card in cards if card["column_name"] == "bath")
    evidence = cli("evidence", "--card", bath["id"])
    assert evidence["available"]
    assert evidence["rows"][0]["row_number"] == 7
    assert evidence["rows"][0]["values"]["bath"] is None
    for card in cards:
        cli("decide", "--card", card["id"], "--action", "approve" if card == bath else "skip")
    assert "needs --approve" in cli("execute", "--stage", "missing_values", ok=False)["error"]
    cli("execute", "--stage", "missing_values", "--approve")
    current = cli("inspect", "--rows", 20)["data"]["sample"]
    assert all(row["bath"] is not None for row in current)
    assert current[7]["location"] is None  # The other card was skipped.
    assert "Analyse this stage" in cli("execute", "--stage", "missing_values", "--approve", ok=False)["error"]


def test_cv_champion_prediction_and_persisted_artifact(runtime):
    cli, _, work, _ = runtime
    data = work / "training.csv"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y"])
        writer.writerows((i, 3 * i + 2) for i in range(100))
    cli("upload", "--file", data)
    spec_path = work / "train.json"
    helper.save_json(spec_path, {"target": "y", "problem_type": "regression",
        "feature_columns": ["x"], "models": ["linear_regression"], "training_mode": "trusted",
        "cv_folds": 2, "test_size": .2, "random_state": 42, "tuning": "none", "refit_on_full": False})
    plan = cli("train-plan", "--spec", spec_path)
    assert set(plan) == {"split", "candidates", "tuning"}
    assert "needs --approve" in cli("compare", "--spec", spec_path, ok=False)["error"]
    compared = cli("compare", "--spec", spec_path, "--approve")
    run = compared["run_id"]
    assert "409" in cli("report", "--run", run, ok=False)["error"]
    cli("select", "--run", run, "--approve")
    assert "409" in cli("select", "--run", run, "--approve", ok=False)["error"]
    report = cli("report", "--run", run)
    contract = cli("contract", "--run", run)
    assert report and contract
    records = work / "predict.json"
    helper.save_json(records, [{"x": 10}])
    prediction = cli("predict", "--run", run, "--records", records)
    assert prediction["predictions"][0] == pytest.approx(32, abs=.1)
    model = work / "model.joblib"
    cli("export-model", "--run", run, "--format", "joblib", "--output", model)
    assert model.stat().st_size > 100
    cli("stop")
    time.sleep(.5)
    cli("start")
    assert cli("report", "--run", run)
    assert cli("predict", "--run", run, "--records", records)["predictions"][0] == pytest.approx(32, abs=.1)


def test_server_configuration_does_not_inherit_host_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVATE_TEST_TOKEN", "synthetic-test-value")
    monkeypatch.setenv("DATABASE_URL", "unexpected-external-database")
    child = helper.server_environment(tmp_path)
    assert "PRIVATE_TEST_TOKEN" not in child
    assert child["DATABASE_URL"] == "sqlite:///" + (tmp_path / "prepro_auto.db").as_posix()
    assert child["LLM_PROVIDER"] == ""
    assert child["STORAGE_BACKEND"] == "local"
