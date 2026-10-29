"""
Week 9 tests: encoding selection (cardinality routing + ordinal), encoding
execution (label/ordinal/one-hot/frequency/target), and the stage endpoint.

Run:  pytest -v
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.encoding import recommend_encoding, select_encodings
from app.preprocessing.imputation import apply_action

client = TestClient(app)


# ── selection routing ──────────────────────────────────────
def test_boolean_gets_label():
    s = pd.Series(["yes", "no", "yes", "no"])
    col = {"name": "flag", "refined_type": "boolean"}
    r = recommend_encoding(s, col)
    assert r["recommendation"] == "encode_label"


def test_ordinal_gets_ordinal_encoding():
    s = pd.Series(["Poor", "Good", "Excellent", "Average"] * 5)
    col = {
        "name": "Rating text", "refined_type": "categorical_ordinal",
        "is_ordinal": True,
        "ordinal_order": ["Poor", "Average", "Good", "Very Good", "Excellent"],
    }
    r = recommend_encoding(s, col)
    assert r["recommendation"] == "encode_ordinal"
    assert r["params"]["order"][0] == "Poor"


def test_low_cardinality_gets_onehot():
    s = pd.Series((["a", "b", "c", "d", "e"] * 20))
    col = {"name": "cat", "refined_type": "categorical_nominal"}
    r = recommend_encoding(s, col)
    assert r["recommendation"] == "encode_onehot"


def test_medium_cardinality_gets_frequency_without_target():
    s = pd.Series([f"cat_{i % 25}" for i in range(300)])
    col = {"name": "mid", "refined_type": "categorical_nominal"}
    r = recommend_encoding(s, col)
    assert r["recommendation"] == "encode_frequency"


def test_medium_cardinality_gets_target_with_target():
    s = pd.Series([f"cat_{i % 25}" for i in range(300)])
    col = {"name": "mid", "refined_type": "categorical_nominal"}
    r = recommend_encoding(s, col, target_column="y")
    assert r["recommendation"] == "encode_target"


def test_high_cardinality_gets_frequency():
    s = pd.Series([f"id_{i}" for i in range(200)])
    col = {"name": "hi", "refined_type": "categorical_nominal"}
    r = recommend_encoding(s, col)
    assert r["recommendation"] == "encode_frequency"


def test_free_text_skipped():
    s = pd.Series(["some long text here"] * 10)
    col = {"name": "notes", "refined_type": "free_text"}
    assert recommend_encoding(s, col) is None


# ── execution ──────────────────────────────────────────────
def test_apply_label_encode():
    df = pd.DataFrame({"flag": ["yes", "no", "yes", "no"]})
    out, _, after = apply_action(df, "flag", "encode_label")
    assert set(out["flag"].dropna().unique()) <= {0, 1}
    assert after["method"] == "label"


def test_apply_ordinal_encode():
    df = pd.DataFrame({"r": ["Poor", "Good", "Excellent", "Average"]})
    out, _, after = apply_action(
        df, "r", "encode_ordinal",
        {"order": ["Poor", "Average", "Good", "Very Good", "Excellent"]},
    )
    # Poor->0, Average->1, Good->2, Excellent->4
    assert out["r"].tolist() == [0, 2, 4, 1]
    assert after["method"] == "ordinal"


def test_apply_onehot_encode():
    df = pd.DataFrame({"color": ["red", "green", "blue", "red"]})
    out, _, after = apply_action(df, "color", "encode_onehot", {"max_categories": 10})
    assert "color" not in out.columns
    assert any(c.startswith("color_") for c in out.columns)
    assert after["method"] == "one_hot"


def test_apply_frequency_encode():
    df = pd.DataFrame({"c": ["a", "a", "a", "b", "c"]})
    out, _, after = apply_action(df, "c", "encode_frequency")
    # 'a' appears 3/5 = 0.6
    assert abs(out["c"].iloc[0] - 0.6) < 1e-9
    assert after["method"] == "frequency"


def test_apply_target_encode():
    df = pd.DataFrame({
        "cat": ["a", "a", "b", "b", "b"],
        "y": [1.0, 1.0, 0.0, 0.0, 1.0],
    })
    out, _, after = apply_action(df, "cat", "encode_target", {"target": "y"})
    # Smoothed target encoding: each category mean is shrunk toward the global
    # mean (0.6 here). 'a' (raw mean 1.0) lands strictly between 0.6 and 1.0 —
    # it is NOT the raw 1.0 (that plain mean would overfit / leak).
    a_val = out["cat"].iloc[0]
    assert 0.6 < a_val < 1.0
    assert after["method"] == "target_mean_smoothed"
    assert "target_map" in after["__fitted__"]


# ── endpoint ───────────────────────────────────────────────
def test_encoding_stage_endpoint():
    rows = ["grade,city"]
    grades = ["Low", "Medium", "High"]
    cities = ["Mumbai", "Delhi", "Pune", "Chennai"]
    for i in range(60):
        rows.append(f"{grades[i % 3]},{cities[i % 4]}")
    csv = ("\n".join(rows) + "\n").encode()
    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    r = client.post(f"/api/v1/datasets/{job_id}/stages/encoding")
    assert r.status_code == 200
    assert r.json()["cards_created"] >= 1
