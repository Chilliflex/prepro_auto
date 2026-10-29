"""
Week 7 tests: univariate + multivariate outlier detection, classification,
the cap_outliers / drop_outlier_rows actions, and the outlier stage endpoint.

Run:  pytest -v
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.outliers import (
    iqr_bounds, modified_zscore, detect_univariate, detect_multivariate,
    detect_outliers,
)
from app.preprocessing.imputation import apply_action

client = TestClient(app)


# ── univariate detection ───────────────────────────────────
def test_iqr_bounds_basic():
    s = pd.Series(list(range(1, 101)))  # 1..100
    low, high = iqr_bounds(s)
    assert low < 25 and high > 75


def test_modified_zscore_flags_extreme():
    s = pd.Series([10, 11, 12, 10, 11, 12, 10, 11, 12, 1000])
    mz = modified_zscore(s)
    assert mz.abs().max() > 3.5  # the 1000 is way out


def test_detect_univariate_finds_outlier():
    vals = list(np.random.default_rng(0).normal(50, 5, 200)) + [5000.0]
    s = pd.Series(vals)
    f = detect_univariate(s, "amount")
    assert f is not None
    assert f["n_flagged"] >= 1
    assert f["classification"] in ("data_error", "rare_event")


def test_detect_univariate_clean_column_returns_none():
    s = pd.Series(np.random.default_rng(1).normal(0, 1, 200))
    f = detect_univariate(s, "x")
    # A clean normal column may still have a couple of tail points; allow None
    # or a small rare_event finding, but never a data_error.
    if f is not None:
        assert f["classification"] == "rare_event"


def test_extreme_typo_classified_data_error():
    # 199 normal values around 30, one absurd 999999 -> data error.
    vals = list(np.random.default_rng(2).normal(30, 3, 199)) + [999999.0]
    f = detect_univariate(pd.Series(vals), "age")
    assert f is not None
    assert f["classification"] == "data_error"


# ── multivariate detection ─────────────────────────────────
def test_detect_multivariate_flags_weird_combo():
    rng = np.random.default_rng(3)
    age = rng.integers(20, 60, 200).astype(float)
    experience = age - 18  # plausible: experience tracks age
    df = pd.DataFrame({"age": age, "experience": experience})
    # Inject an impossible combo: very young, huge experience.
    df.loc[0, "age"] = 22
    df.loc[0, "experience"] = 40
    f = detect_multivariate(df)
    assert f is not None
    assert f["n_flagged"] >= 1
    assert "columns_used" in f


def test_detect_multivariate_too_few_columns_none():
    df = pd.DataFrame({"only": [1.0, 2.0, 3.0] * 10})
    assert detect_multivariate(df) is None


# ── cap / drop actions ─────────────────────────────────────
def test_cap_outliers_action():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1000.0]})
    out, _, after = apply_action(df, "x", "cap_outliers", {"low": 0, "high": 10})
    assert out["x"].max() == 10.0
    assert "capped_to" in after


def test_drop_outlier_rows_action():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    out, _, after = apply_action(df, "x", "drop_outlier_rows", {"row_indices": [0, 4]})
    assert len(out) == 3
    assert after["rows_dropped"] == 2


# ── stage endpoint ─────────────────────────────────────────
def test_outlier_stage_creates_cards():
    rows = ["amount,city"]
    rng = np.random.default_rng(4)
    for i in range(200):
        amt = rng.normal(500, 50)
        if i == 0:
            amt = 999999  # one obvious data error
        rows.append(f"{amt:.0f},{'Mumbai' if i % 2 else 'Delhi'}")
    csv = ("\n".join(rows) + "\n").encode()

    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")

    r = client.post(f"/api/v1/datasets/{job_id}/stages/outliers")
    assert r.status_code == 200
    body = r.json()
    assert body["cards_created"] >= 1
    cols = [c["column_name"] for c in body["cards"]]
    assert "amount" in cols


def test_outlier_stage_without_profile_fails():
    csv = b"a,b\n1,2\n3,4\n"
    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    r = client.post(f"/api/v1/datasets/{job_id}/stages/outliers")
    assert r.status_code == 422
