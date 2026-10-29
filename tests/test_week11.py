"""
Week 11 tests: the export engine (clean data, audit report, pipeline code) and
that the generated pipeline script actually reproduces the cleaning.

Run:  pytest -v
"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _run_full_missing_value_flow() -> str:
    """Upload a CSV with missing values, profile, run + execute missing_values."""
    rows = ["score,city"]
    for i in range(40):
        score = "" if i % 4 == 0 else str(50 + i % 30)
        rows.append(f"{score},{'Mumbai' if i % 2 else 'Delhi'}")
    csv = ("\n".join(rows) + "\n").encode()

    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("data.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    client.post(f"/api/v1/datasets/{job_id}/stages/missing_values")
    # approve all pending
    for c in client.get(f"/api/v1/datasets/{job_id}/decisions").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve", json={})
    client.post(f"/api/v1/datasets/{job_id}/stages/missing_values/execute")
    return job_id


# ── clean data export ──────────────────────────────────────
def test_export_clean_csv():
    job_id = _run_full_missing_value_flow()
    r = client.get(f"/api/v1/datasets/{job_id}/export/data?format=csv")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    assert "attachment" in r.headers["content-disposition"]
    # Parse it back; the imputed 'score' column should have no blanks.
    df = pd.read_csv(io.BytesIO(r.content))
    assert "score" in df.columns
    assert df["score"].isna().sum() == 0


def test_export_clean_parquet():
    job_id = _run_full_missing_value_flow()
    r = client.get(f"/api/v1/datasets/{job_id}/export/data?format=parquet")
    assert r.status_code == 200
    df = pd.read_parquet(io.BytesIO(r.content))
    assert df.shape[0] > 0


def test_export_data_unknown_job_404():
    r = client.get("/api/v1/datasets/nope/export/data")
    assert r.status_code == 404


# ── audit export ───────────────────────────────────────────
def test_export_audit_report():
    job_id = _run_full_missing_value_flow()
    r = client.get(f"/api/v1/datasets/{job_id}/export/audit")
    assert r.status_code == 200
    # PDF if reportlab installed, else text — both are valid downloads.
    assert r.headers["content-type"] in ("application/pdf", "text/plain")
    assert len(r.content) > 0
    assert "attachment" in r.headers["content-disposition"]


# ── pipeline code export ───────────────────────────────────
def test_export_pipeline_code():
    job_id = _run_full_missing_value_flow()
    r = client.get(f"/api/v1/datasets/{job_id}/export/pipeline")
    assert r.status_code == 200
    code = r.content.decode()
    assert "def run(df):" in code
    assert "STEPS = [" in code
    # The script must be syntactically valid Python.
    compile(code, "generated_pipeline.py", "exec")


def test_generated_pipeline_reproduces_cleaning():
    """Execute the generated script's logic on fresh data and verify it cleans."""
    job_id = _run_full_missing_value_flow()
    code = client.get(f"/api/v1/datasets/{job_id}/export/pipeline").content.decode()

    # Exec the generated module in an isolated namespace.
    ns: dict = {}
    exec(compile(code, "gen.py", "exec"), ns)
    assert "run" in ns and "STEPS" in ns

    # Build fresh raw-style data with missing scores and run the pipeline.
    raw = pd.DataFrame({
        "score": [10.0, None, 30.0, None, 50.0, 60.0],
        "city": ["A", "B", "A", "B", "A", "B"],
    })
    cleaned = ns["run"](raw.copy())
    # The approved action was mode/median fill -> no missing scores remain.
    assert cleaned["score"].isna().sum() == 0
