"""
Week 6 tests: imputation execution, snapshots, and the audit log.

Run:  pytest -v
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.imputation import apply_action

client = TestClient(app)


def test_apply_median_fill():
    df = pd.DataFrame({"x": [1.0, 2.0, None, 4.0, 5.0]})
    out, before, after = apply_action(df, "x", "impute_median")
    assert out["x"].isna().sum() == 0
    assert before["missing_count"] == 1
    assert after["missing_count"] == 0


def test_apply_mode_fill():
    df = pd.DataFrame({"c": ["a", "a", None, "b", None]})
    out, _, _ = apply_action(df, "c", "impute_mode")
    assert out["c"].isna().sum() == 0
    assert (out["c"] == "a").sum() >= 3


def test_apply_drop_column():
    df = pd.DataFrame({"keep": [1, 2, 3], "remove": [None, None, 1]})
    out, _, after = apply_action(df, "remove", "drop_column")
    assert "remove" not in out.columns
    assert "keep" in out.columns
    assert after["dropped"] is True


def test_apply_indicator_plus_fill():
    df = pd.DataFrame({"x": [1.0, None, 3.0, None, 5.0]})
    out, _, after = apply_action(df, "x", "indicator_plus_fill", {"fill": "median"})
    assert "x__was_missing" in out.columns
    assert out["x"].isna().sum() == 0
    assert out["x__was_missing"].tolist() == [0, 1, 0, 1, 0]


def test_apply_knn_fills_numeric():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(10, 2, 50), "b": rng.normal(5, 1, 50)})
    df.loc[[3, 7, 11], "a"] = np.nan
    out, _, _ = apply_action(df, "a", "impute_knn", {"k": 5})
    assert out["a"].isna().sum() == 0


def test_apply_mice_fills_numeric():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(10, 2, 60), "b": rng.normal(5, 1, 60)})
    df.loc[[2, 9, 15, 20], "a"] = np.nan
    out, _, _ = apply_action(df, "a", "impute_mice")
    assert out["a"].isna().sum() == 0


def test_apply_action_on_missing_column_is_safe():
    df = pd.DataFrame({"x": [1, 2, 3]})
    out, _, after = apply_action(df, "ghost", "impute_median")
    assert "note" in after


def _upload_profile_stage(csv: bytes) -> str:
    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    client.post(f"/api/v1/datasets/{job_id}/stages/missing_values")
    return job_id


def test_execute_stage_end_to_end():
    rows = ["score,city"]
    for i in range(60):
        score = "" if i % 5 == 0 else str(50 + i % 30)
        rows.append(f"{score},{'Mumbai' if i % 2 else 'Delhi'}")
    csv = ("\n".join(rows) + "\n").encode()

    job_id = _upload_profile_stage(csv)

    cards = client.get(f"/api/v1/datasets/{job_id}/decisions").json()
    for c in cards:
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve", json={})

    r = client.post(f"/api/v1/datasets/{job_id}/stages/missing_values/execute")
    assert r.status_code == 200
    body = r.json()
    assert body["applied"] >= 1
    assert body["skipped_pending"] == 0
    assert body["snapshot_version"] == 1

    snaps = client.get(f"/api/v1/datasets/{job_id}/snapshots").json()
    assert len(snaps) == 1
    assert snaps[0]["version"] == 1

    pv = client.get(f"/api/v1/datasets/{job_id}/snapshots/1/preview").json()
    assert "score" in pv["columns"]

    logs = client.get(f"/api/v1/datasets/{job_id}/transformations").json()
    assert len(logs) >= 1
    assert logs[0]["action"]
    assert logs[0]["decided_by"] in ("approved", "auto_approved", "overridden")


def test_execute_without_decisions_fails_cleanly():
    csv = b"a,b\n1,2\n3,4\n"
    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    r = client.post(f"/api/v1/datasets/{job_id}/stages/missing_values/execute")
    assert r.status_code == 422
