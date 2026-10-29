"""
Week 2 tests: file reading, dataset inspection, and the preview endpoint.

Run:  pytest -v
"""

import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.file_reader import read_dataframe, FileReadError
from app.services.dataset_inspector import inspect_dataframe

client = TestClient(app)


# ── file_reader unit tests ─────────────────────────────────
def test_read_csv_basic():
    data = b"id,name,amount\n1,alice,100\n2,bob,200\n"
    df = read_dataframe(data, "csv")
    assert df.shape == (2, 3)
    assert list(df.columns) == ["id", "name", "amount"]


def test_read_csv_semicolon_delimiter():
    # pandas should sniff the semicolon delimiter automatically.
    data = b"id;name;amount\n1;alice;100\n2;bob;200\n"
    df = read_dataframe(data, "csv")
    assert df.shape == (2, 3)


def test_read_csv_single_column():
    # A single-column file has NO delimiter; the sniffer must not split the
    # header on a letter (regression: "value" was being split on 'v').
    data = b"value\n1\n2\n3\n4\n5\n"
    df = read_dataframe(data, "csv")
    assert df.shape == (5, 1)
    assert list(df.columns) == ["value"]


def test_read_csv_single_column_preserves_missing():
    # In a single-column file, a BLANK line is a missing value, not a row to
    # drop (regression: blank lines were being silently skipped, hiding the
    # missingness and producing zero missing-value decision cards).
    data = b"score\n10\n\n30\n\n50\n"
    df = read_dataframe(data, "csv")
    assert list(df.columns) == ["score"]
    assert df["score"].isna().sum() >= 2  # the two blank lines are NaN


def test_read_csv_strips_column_whitespace():
    data = b" id , name \n1,alice\n"
    df = read_dataframe(data, "csv")
    assert list(df.columns) == ["id", "name"]


def test_read_json_array():
    payload = json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]).encode()
    df = read_dataframe(payload, "json")
    assert df.shape == (2, 2)


def test_read_json_lines():
    payload = b'{"a": 1}\n{"a": 2}\n{"a": 3}\n'
    df = read_dataframe(payload, "json")
    assert df.shape == (3, 1)


def test_read_parquet_roundtrip():
    df_in = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    buf = io.BytesIO()
    df_in.to_parquet(buf)
    df_out = read_dataframe(buf.getvalue(), "parquet")
    assert df_out.shape == (3, 2)


def test_read_unsupported_extension_raises():
    with pytest.raises(FileReadError):
        read_dataframe(b"x", "pdf")


def test_read_empty_rows_raises():
    with pytest.raises(FileReadError):
        read_dataframe(b"id,name\n", "csv")  # header only, zero rows


# ── inspector unit tests ───────────────────────────────────
def test_inspect_handles_nan_and_numpy_types():
    df = pd.DataFrame({
        "ints": [1, 2, None],          # becomes float with NaN
        "text": ["a", None, "c"],
        "floats": [1.5, 2.5, 3.5],
    })
    summary = inspect_dataframe(df, preview_rows=5)
    assert summary["row_count"] == 3
    assert summary["column_count"] == 3
    # NaN must serialise to None, not a float that breaks JSON
    assert summary["preview"][2]["ints"] is None
    assert summary["preview"][1]["text"] is None
    # Whole summary must be JSON-serialisable
    json.dumps(summary)  # raises if any value is not JSON-safe


# ── preview endpoint integration test ──────────────────────
def test_preview_endpoint_end_to_end():
    csv = b"id,name,amount\n1,alice,100\n2,bob,200\n3,carol,300\n"
    files = {"file": ("data.csv", io.BytesIO(csv), "text/csv")}
    up = client.post("/api/v1/datasets/upload", files=files)
    assert up.status_code == 201
    job_id = up.json()["job_id"]

    pv = client.get(f"/api/v1/datasets/{job_id}/preview?rows=2")
    assert pv.status_code == 200
    body = pv.json()
    assert body["row_count"] == 3
    assert body["column_count"] == 3
    assert len(body["preview"]) == 2          # we asked for 2 rows
    assert body["columns"][0]["name"] == "id"

    # The job record should now carry the shape.
    detail = client.get(f"/api/v1/datasets/{job_id}").json()
    assert detail["row_count"] == 3
    assert detail["column_count"] == 3


def test_preview_unknown_job_404():
    r = client.get("/api/v1/datasets/does-not-exist/preview")
    assert r.status_code == 404
