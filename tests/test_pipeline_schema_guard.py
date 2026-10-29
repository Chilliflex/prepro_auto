"""
The exported pipeline.py must be schema-aware: when a FUTURE dataset adds columns
(passed through uncleaned) or drops some, the generated script should WARN rather
than silently mislead — and it must never crash on the schema change.
"""

import io
import sys
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _build_pipeline_code():
    """Upload -> profile -> run+execute a stage -> fetch the generated pipeline.py text."""
    df = pd.DataFrame({
        "age": [np.nan if i % 5 == 0 else float(20 + i % 30) for i in range(60)],
        "price": np.r_[np.random.normal(100, 10, 57), [900, 950, 1000]],
    })
    csv = df.to_csv(index=False).encode()
    job = client.post("/api/v1/datasets/upload",
                      files={"file": ("u.csv", io.BytesIO(csv), "text/csv")}).json()["job_id"]
    client.post(f"/api/v1/datasets/{job}/profile")
    client.post(f"/api/v1/datasets/{job}/stages/missing_values")
    # approve all pending so execute has something to apply
    for c in client.get(f"/api/v1/datasets/{job}/decisions?stage=missing_values").json():
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve", json={})
    client.post(f"/api/v1/datasets/{job}/stages/missing_values/execute")
    r = client.get(f"/api/v1/datasets/{job}/export/pipeline")
    assert r.status_code == 200
    return r.text, job


def _exec_pipeline(code):
    ns = {}
    exec(compile(code, "pipeline.py", "exec"), ns)
    return ns


def test_generated_code_embeds_original_columns_and_guard():
    code, _ = _build_pipeline_code()
    assert "ORIGINAL_COLUMNS" in code
    assert "_warn_schema" in code
    assert "WITHOUT any cleaning" in code


def test_new_column_triggers_warning_and_passes_through(capsys):
    code, _ = _build_pipeline_code()
    ns = _exec_pipeline(code)
    # A future extract: same columns PLUS a brand-new one.
    new_df = pd.DataFrame({
        "age": [10.0, None, 30.0],
        "price": [100.0, 200.0, 300.0],
        "brand_new_col": ["x", "y", "z"],
    })
    out = ns["run"](new_df.copy())
    err = capsys.readouterr().err
    assert "brand_new_col" in err          # warned about the unknown column
    assert "brand_new_col" in out.columns  # and passed it through (uncleaned, not dropped)


def test_removed_column_is_skipped_without_crashing(capsys):
    code, _ = _build_pipeline_code()
    ns = _exec_pipeline(code)
    # A future extract missing the 'age' column entirely.
    only_price = pd.DataFrame({"price": [100.0, 200.0, 300.0]})
    out = ns["run"](only_price.copy())     # must not raise
    assert "price" in out.columns
    err = capsys.readouterr().err
    assert "age" in err                     # noted the expected-but-absent column
