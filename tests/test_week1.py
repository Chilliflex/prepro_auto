"""
Week 1 tests: verify the app boots, health works, and upload works.

Run:  pytest -v
"""

import io

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["app"] == "PrePro Auto"


def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"


def test_upload_csv_success():
    csv_content = b"id,name,amount\n1,alice,100\n2,bob,200\n"
    files = {"file": ("test.csv", io.BytesIO(csv_content), "text/csv")}
    r = client.post("/api/v1/datasets/upload", files=files, data={"domain": "general"})
    assert r.status_code == 201
    body = r.json()
    assert body["file_extension"] == "csv"
    assert body["file_size_bytes"] == len(csv_content)
    assert body["status"] == "uploaded"
    assert "job_id" in body

    # The job should now be retrievable
    job_id = body["job_id"]
    r2 = client.get(f"/api/v1/datasets/{job_id}")
    assert r2.status_code == 200
    assert r2.json()["id"] == job_id


def test_upload_finance_domain():
    csv_content = b"txn_id,amt,is_fraud\n1,5000,0\n"
    files = {"file": ("txn.csv", io.BytesIO(csv_content), "text/csv")}
    r = client.post("/api/v1/datasets/upload", files=files, data={"domain": "finance"})
    assert r.status_code == 201
    assert r.json()["domain"] == "finance"


def test_upload_rejects_bad_extension():
    files = {"file": ("malware.exe", io.BytesIO(b"x"), "application/octet-stream")}
    r = client.post("/api/v1/datasets/upload", files=files)
    assert r.status_code == 400


def test_upload_rejects_empty_file():
    files = {"file": ("empty.csv", io.BytesIO(b""), "text/csv")}
    r = client.post("/api/v1/datasets/upload", files=files)
    assert r.status_code == 400


def test_get_unknown_job_404():
    r = client.get("/api/v1/datasets/nonexistent-id")
    assert r.status_code == 404
