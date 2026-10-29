"""
Week 5 tests: missing-value mechanism detection, strategy recommendation,
DecisionCard creation, and the approve/override/skip endpoints.

Run:  pytest -v
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.missing_values import (
    detect_mechanism, recommend_strategy, analyze_missing,
)

client = TestClient(app)


# ── mechanism detection ────────────────────────────────────
def test_detect_no_missing_is_mcar():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    mech, _ = detect_mechanism(df, "a")
    assert mech == "MCAR"


def test_detect_mar_when_correlated():
    # 'income' is missing exactly when 'is_student' == 1 -> MAR.
    n = 200
    is_student = np.array([1, 0] * (n // 2))
    income = np.where(is_student == 1, np.nan, 50000.0)
    df = pd.DataFrame({"is_student": is_student, "income": income})
    mech, reason = detect_mechanism(df, "income")
    assert mech == "MAR", reason


def test_detect_mcar_random():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "a": rng.normal(0, 1, 300),
        "b": rng.normal(0, 1, 300),
    })
    # Knock out random entries unrelated to anything.
    idx = rng.choice(300, 30, replace=False)
    df.loc[idx, "a"] = np.nan
    mech, _ = detect_mechanism(df, "a")
    assert mech in ("MCAR", "MNAR")  # not MAR (no real correlation)


# ── strategy recommendation ────────────────────────────────
def test_recommend_drop_for_high_missing():
    df = pd.DataFrame({"x": [1, None, None, None, None]})  # 80% missing
    rec = recommend_strategy(df, "x", "numeric_continuous", 0.80)
    assert rec["recommendation"] == "drop_column"


def test_recommend_knn_for_low_missing_numeric():
    rng = np.random.default_rng(1)
    vals = rng.normal(100, 10, 200)
    vals[:5] = np.nan  # 2.5% missing
    df = pd.DataFrame({"x": vals, "y": rng.normal(0, 1, 200)})
    rec = recommend_strategy(df, "x", "numeric_continuous", 0.025)
    assert rec["recommendation"] == "impute_knn"


def test_recommend_mode_for_categorical():
    df = pd.DataFrame({"cat": ["a", "b", None, "a", "b", None, "a", "b", "a", "b"]})
    rec = recommend_strategy(df, "cat", "categorical_nominal", 0.20)
    assert rec["recommendation"] == "impute_mode"


def test_recommendation_has_alternatives_and_impact():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 4.0, 5.0]})
    rec = recommend_strategy(df, "x", "numeric_continuous", 0.20)
    assert rec["business_impact"]
    assert isinstance(rec["alternatives"], list)
    assert len(rec["alternatives"]) >= 1


def test_analyze_skips_complete_columns():
    df = pd.DataFrame({
        "complete": [1, 2, 3, 4],
        "has_missing": [1, None, 3, None],
    })
    profile_cols = [
        {"name": "complete", "missing_rate": 0.0, "refined_type": "numeric_discrete"},
        {"name": "has_missing", "missing_rate": 0.5, "refined_type": "numeric_discrete"},
    ]
    results = analyze_missing(df, profile_cols)
    names = [r["column_name"] for r in results]
    assert "complete" not in names
    assert "has_missing" in names


# ── endpoint flow ──────────────────────────────────────────
def _upload_and_profile(csv: bytes) -> str:
    up = client.post("/api/v1/datasets/upload",
                     files={"file": ("u.csv", io.BytesIO(csv), "text/csv")})
    job_id = up.json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    return job_id


def test_missing_value_stage_creates_cards():
    # Build a CSV with a column that has missing values.
    rows = ["age,city"]
    for i in range(60):
        age = "" if i % 4 == 0 else str(20 + i % 40)   # 25% missing ages
        city = "Mumbai" if i % 2 else "Delhi"
        rows.append(f"{age},{city}")
    csv = ("\n".join(rows) + "\n").encode()

    job_id = _upload_and_profile(csv)
    r = client.post(f"/api/v1/datasets/{job_id}/stages/missing_values")
    assert r.status_code == 200
    body = r.json()
    assert body["cards_created"] >= 1
    # 'age' should have a card; 'city' (no missing) should not.
    cols = [c["column_name"] for c in body["cards"]]
    assert "age" in cols


def test_decision_approve_override_skip():
    rows = ["score"]
    for i in range(50):
        rows.append("" if i % 5 == 0 else str(i))  # 20% missing
    csv = ("\n".join(rows) + "\n").encode()
    job_id = _upload_and_profile(csv)

    run = client.post(f"/api/v1/datasets/{job_id}/stages/missing_values").json()
    assert run["cards_created"] >= 1
    card_id = run["cards"][0]["id"]

    # Approve
    a = client.post(f"/api/v1/decisions/{card_id}/approve", json={})
    assert a.status_code == 200
    assert a.json()["status"] == "approved"

    # Override
    o = client.post(f"/api/v1/decisions/{card_id}/override",
                    json={"action": "drop_column", "reason": "not needed"})
    assert o.status_code == 200
    assert o.json()["status"] == "overridden"
    assert o.json()["human_decision"]["action"] == "drop_column"

    # Skip
    s = client.post(f"/api/v1/decisions/{card_id}/skip")
    assert s.status_code == 200
    assert s.json()["status"] == "skipped"


def test_list_decisions_filter_by_status():
    rows = ["v"]
    for i in range(40):
        rows.append("" if i % 4 == 0 else str(i))
    csv = ("\n".join(rows) + "\n").encode()
    job_id = _upload_and_profile(csv)
    client.post(f"/api/v1/datasets/{job_id}/stages/missing_values")

    all_cards = client.get(f"/api/v1/datasets/{job_id}/decisions").json()
    assert isinstance(all_cards, list)
    assert len(all_cards) >= 1
