"""
Week 10 tests: the HITL queue summary endpoint and the review UI route.

Run:  pytest -v
"""

import io

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _upload_profile(csv: bytes) -> str:
    job_id = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("u.csv", io.BytesIO(csv), "text/csv")},
    ).json()["job_id"]
    client.post(f"/api/v1/datasets/{job_id}/profile")
    return job_id


def test_review_ui_served():
    r = client.get("/review")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "PrePro Auto" in r.text
    assert "Decision" in r.text


def test_workbench_ui_served():
    r = client.get("/workbench")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "PrePro Auto" in r.text
    assert "Workbench" in r.text


def test_root_advertises_workbench_ui():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["workbench_ui"] == "/workbench"


def test_root_advertises_review_ui():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["review_ui"] == "/review"


def test_queue_summary_empty():
    csv = b"a,b\n1,2\n3,4\n5,6\n"
    job_id = _upload_profile(csv)
    r = client.get(f"/api/v1/datasets/{job_id}/queue")
    assert r.status_code == 200
    body = r.json()
    assert body["job_id"] == job_id
    assert body["total_decisions"] == 0
    assert body["total_pending"] == 0
    assert body["stages"] == []


def test_queue_summary_after_stage():
    # CSV with missing values so the missing-value stage creates a card.
    rows = ["score,city"]
    for i in range(40):
        score = "" if i % 4 == 0 else str(i)
        rows.append(f"{score},{'Mumbai' if i % 2 else 'Delhi'}")
    csv = ("\n".join(rows) + "\n").encode()
    job_id = _upload_profile(csv)
    client.post(f"/api/v1/datasets/{job_id}/stages/missing_values")

    r = client.get(f"/api/v1/datasets/{job_id}/queue")
    assert r.status_code == 200
    body = r.json()
    assert body["total_decisions"] >= 1
    assert len(body["stages"]) >= 1
    stage = body["stages"][0]
    assert stage["stage"] == "missing_values"
    assert "pending" in stage
    assert stage["total"] >= 1


def test_queue_summary_unknown_job_404():
    r = client.get("/api/v1/datasets/does-not-exist/queue")
    assert r.status_code == 404


def test_queue_counts_reflect_resolution():
    rows = ["v"]
    for i in range(40):
        rows.append("" if i % 4 == 0 else str(i))
    csv = ("\n".join(rows) + "\n").encode()
    job_id = _upload_profile(csv)
    run = client.post(f"/api/v1/datasets/{job_id}/stages/missing_values").json()
    # Resolve every pending card by approving it.
    cards = client.get(f"/api/v1/datasets/{job_id}/decisions").json()
    for c in cards:
        if c["status"] == "pending":
            client.post(f"/api/v1/decisions/{c['id']}/approve", json={})

    q = client.get(f"/api/v1/datasets/{job_id}/queue").json()
    assert q["total_pending"] == 0
