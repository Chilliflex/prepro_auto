"""
Week 3 tests: type inference, profiler, quality score, and profile endpoint.

Run:  pytest -v
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.type_inference import infer_column_type, SemanticType
from app.preprocessing.profiler import (
    profile_dataframe,
    profile_column,
    compute_quality_score,
)

client = TestClient(app)


# ── type inference ─────────────────────────────────────────
def test_infer_boolean():
    s = pd.Series(["yes", "no", "yes", "no"])
    assert infer_column_type(s)["semantic_type"] == SemanticType.BOOLEAN.value


def test_infer_numeric_continuous():
    s = pd.Series([1.5, 2.7, 3.14, 9.9, 100.2, 5.5, 8.8])
    assert infer_column_type(s)["semantic_type"] == SemanticType.NUMERIC_CONTINUOUS.value


def test_infer_numeric_discrete():
    s = pd.Series([1, 2, 3, 1, 2, 3, 1, 2])  # few distinct integers
    assert infer_column_type(s)["semantic_type"] == SemanticType.NUMERIC_DISCRETE.value


def test_infer_email():
    s = pd.Series(["a@x.com", "b@y.org", "c@z.net", "d@w.io"])
    assert infer_column_type(s)["semantic_type"] == SemanticType.EMAIL.value


def test_infer_datetime():
    s = pd.Series(["2024-01-01", "2024-06-15", "2023-12-31", "2024-03-03"])
    assert infer_column_type(s)["semantic_type"] == SemanticType.DATETIME.value


def test_infer_identifier_string():
    s = pd.Series([f"USR{i:05d}" for i in range(100)])  # all unique
    assert infer_column_type(s)["semantic_type"] == SemanticType.IDENTIFIER.value


def test_infer_free_text():
    s = pd.Series([
        "the quick brown fox jumps over",
        "a completely different long sentence here",
        "yet another distinct multi word phrase indeed",
        "more unique text with several words present",
    ])
    assert infer_column_type(s)["semantic_type"] == SemanticType.FREE_TEXT.value


def test_infer_categorical():
    s = pd.Series(["red", "green", "blue", "red", "green", "blue", "red"])
    assert infer_column_type(s)["semantic_type"] == SemanticType.CATEGORICAL_NOMINAL.value


def test_infer_empty_column():
    s = pd.Series([None, None, None], dtype="object")
    assert infer_column_type(s)["semantic_type"] == SemanticType.EMPTY.value


# ── profiler ───────────────────────────────────────────────
def test_profile_column_missing_rate():
    s = pd.Series([1.0, 2.0, None, None, 5.0])
    col = profile_column(s)
    assert col["missing_count"] == 2
    assert col["missing_rate"] == 0.4


def test_profile_numeric_stats_present():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0])
    col = profile_column(s)
    assert "numeric_stats" in col
    assert col["numeric_stats"]["min"] == 1.0
    assert col["numeric_stats"]["max"] == 100.0


def test_profile_dataframe_full():
    df = pd.DataFrame({
        "user_id": [f"U{i:04d}" for i in range(60)],
        "age": np.random.randint(18, 80, 60),
        "country": ["IN", "US", "UK"] * 20,
        "signup": pd.to_datetime(["2024-01-01"] * 60),
        "active": ["yes", "no"] * 30,
    })
    profile = profile_dataframe(df)
    assert profile["row_count"] == 60
    assert profile["column_count"] == 5
    assert 0 <= profile["quality_score"] <= 100
    assert "type_breakdown" in profile
    assert len(profile["columns"]) == 5


def test_quality_score_penalises_missing():
    clean = [{"missing_rate": 0.0, "semantic_type": "numeric_continuous"}]
    dirty = [{"missing_rate": 0.8, "semantic_type": "numeric_continuous"}]
    assert compute_quality_score(clean, 1000) > compute_quality_score(dirty, 1000)


def test_quality_score_penalises_empty_columns():
    has_empty = [
        {"missing_rate": 0.0, "semantic_type": "empty"},
        {"missing_rate": 0.0, "semantic_type": "numeric_continuous"},
    ]
    no_empty = [
        {"missing_rate": 0.0, "semantic_type": "numeric_continuous"},
        {"missing_rate": 0.0, "semantic_type": "numeric_continuous"},
    ]
    assert compute_quality_score(no_empty, 1000) > compute_quality_score(has_empty, 1000)


# ── profile endpoint (sync, no Redis) ──────────────────────
def test_profile_endpoint_sync():
    csv = (
        b"id,age,city,active\n"
        + b"\n".join(
            f"{i},{20+i%40},{'Mumbai' if i%2 else 'Delhi'},{'yes' if i%2 else 'no'}".encode()
            for i in range(60)
        )
        + b"\n"
    )
    up = client.post("/api/v1/datasets/upload", files={"file": ("u.csv", io.BytesIO(csv), "text/csv")})
    job_id = up.json()["job_id"]

    r = client.post(f"/api/v1/datasets/{job_id}/profile")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "profiled"
    assert body["quality_score"] is not None
    assert body["row_count"] == 60
    assert body["column_count"] == 4
    assert body["type_breakdown"] is not None
    assert len(body["columns"]) == 4

    # GET should return the stored profile
    g = client.get(f"/api/v1/datasets/{job_id}/profile")
    assert g.status_code == 200
    assert g.json()["quality_score"] == body["quality_score"]


def test_profile_unknown_job_404():
    r = client.post("/api/v1/datasets/nope/profile")
    assert r.status_code == 404
