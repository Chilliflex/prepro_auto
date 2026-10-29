"""
Week 4 tests: column-name expansion, semantic enrichment, type correction.

These test the OFFLINE layers (dictionary + heuristics). The LLM layer is
optional and not exercised here (it no-ops without an API key).

Run:  pytest -v
"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.abbreviations import expand_name
from app.preprocessing.semantics import enrich_column
from app.preprocessing.profiler import profile_column, profile_dataframe
from app.preprocessing.type_inference import SemanticType

client = TestClient(app)


# ── abbreviation dictionary ────────────────────────────────
def test_expand_exact_dob():
    r = expand_name("DOB")
    assert r is not None
    assert r["expanded_name"] == "date of birth"
    assert r["confidence"] >= 0.95


def test_expand_handles_separators_and_case():
    for variant in ["emp_id", "EmpID", "emp-id", "emp id"]:
        r = expand_name(variant)
        assert r is not None, variant
        assert "employee" in r["expanded_name"]


def test_expand_token_wise():
    r = expand_name("order_amt")
    assert r is not None
    assert "amount" in r["expanded_name"]


def test_expand_unknown_returns_none():
    assert expand_name("xqzplmw") is None


# ── semantic enrichment ────────────────────────────────────
def test_enrich_adds_expanded_name():
    s = pd.Series([1, 2, 3], name="qty")
    col = profile_column(s)
    enrich_column(s, col)
    assert col["expanded_name"] == "quantity"
    assert "refined_type" in col


def test_votes_not_misclassified_as_id():
    # Column NAMED 'votes' with high-uniqueness numbers: statistics alone would
    # call it an identifier; name-based heuristic must correct it.
    s = pd.Series(range(1000, 1100), name="votes")  # all unique integers
    col = profile_column(s)
    # statistical type may be 'identifier'
    enrich_column(s, col)
    assert col["refined_type"] in (
        SemanticType.NUMERIC_CONTINUOUS.value,
        SemanticType.NUMERIC_DISCRETE.value,
    ), f"votes was classified as {col['refined_type']}"


def test_numeric_named_id_becomes_identifier():
    # A numeric column named 'customer_id' should be an identifier even if its
    # values look like an ordinary discrete number.
    s = pd.Series([10, 20, 30, 40, 50, 60, 70, 80], name="customer_id")
    col = profile_column(s)
    enrich_column(s, col)
    assert col["refined_type"] == SemanticType.IDENTIFIER.value


def test_enrich_sets_ordinal_defaults():
    s = pd.Series(["a", "b", "c"], name="grade")
    col = profile_column(s)
    enrich_column(s, col)
    assert "is_ordinal" in col
    assert "ordinal_order" in col


# ── full profile uses refined types ────────────────────────
def test_profile_breakdown_uses_refined_types():
    df = pd.DataFrame({
        "votes": range(1000, 1080),         # name fixes it to numeric
        "customer_id": range(80),           # statistically discrete, name -> id
        "city": (["Mumbai", "Delhi"] * 40),
    })
    profile = profile_dataframe(df)
    by_name = {c["name"]: c for c in profile["columns"]}
    assert by_name["votes"]["refined_type"] in (
        SemanticType.NUMERIC_CONTINUOUS.value,
        SemanticType.NUMERIC_DISCRETE.value,
    )
    assert by_name["customer_id"]["refined_type"] == SemanticType.IDENTIFIER.value


# ── endpoint still works with enrichment ───────────────────
def test_profile_endpoint_includes_expanded_names():
    csv = b"dob,amt,qty\n2000-01-01,100,5\n1999-05-05,200,10\n2001-12-12,300,15\n"
    up = client.post("/api/v1/datasets/upload",
                     files={"file": ("u.csv", io.BytesIO(csv), "text/csv")})
    job_id = up.json()["job_id"]
    r = client.post(f"/api/v1/datasets/{job_id}/profile")
    assert r.status_code == 200
    cols = {c["name"]: c for c in r.json()["columns"]}
    assert cols["dob"]["expanded_name"] == "date of birth"
    assert cols["amt"]["expanded_name"] == "amount"
    assert cols["qty"]["expanded_name"] == "quantity"
