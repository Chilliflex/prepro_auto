"""
Week 12 tests: hardening + integration.

Two kinds of tests:
  1. INTEGRATION — run the entire pipeline end to end on one dataset (upload ->
     profile -> all five stages -> execute each -> export), the way a real user
     would, to prove the whole product holds together.
  2. EDGE CASES — odd inputs that must fail cleanly rather than crash:
     single-column files, all-missing columns, single-row data, duplicate
     uploads, wrong formats, unknown IDs, and exports before any cleaning.

Run:  pytest -v
"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
API = "/api/v1"


# ── helpers ────────────────────────────────────────────────
def _upload(csv: bytes, name: str = "data.csv", domain: str = "general") -> str:
    r = client.post(
        f"{API}/datasets/upload",
        files={"file": (name, io.BytesIO(csv), "text/csv")},
        data={"domain": domain},
    )
    assert r.status_code == 201, r.text
    return r.json()["job_id"]


def _resolve_all_pending(job_id: str, stage: str):
    for c in client.get(f"{API}/datasets/{job_id}/decisions?stage={stage}").json():
        if c["status"] == "pending":
            client.post(f"{API}/decisions/{c['id']}/approve", json={})


def _realistic_csv() -> bytes:
    """A small but varied dataset: numeric, categorical, ordinal, missing, outlier."""
    rows = ["price,rating,city,score"]
    cities = ["Mumbai", "Delhi", "Pune", "Chennai", "Kolkata"]
    ratings = ["Poor", "Average", "Good", "Very Good", "Excellent"]
    for i in range(120):
        price = "" if i % 15 == 0 else str(100 + (i * 7) % 900)   # some missing
        if i == 50:
            price = "999999"                                       # an outlier
        rating = ratings[i % 5]
        city = cities[i % 5]
        score = round(1 + (i % 50) / 10, 2)
        rows.append(f"{price},{rating},{city},{score}")
    return ("\n".join(rows) + "\n").encode()


# ════════════════════════════════════════════════════════════
# 1. FULL END-TO-END INTEGRATION
# ════════════════════════════════════════════════════════════
def test_full_pipeline_end_to_end():
    job_id = _upload(_realistic_csv(), name="full.csv")

    # profile
    prof = client.post(f"{API}/datasets/{job_id}/profile")
    assert prof.status_code == 200
    body = prof.json()
    assert body["row_count"] == 120
    assert body["column_count"] == 4
    assert body["quality_score"] is not None

    # run + resolve + execute every stage in pipeline order
    last_version = 0
    for stage in ["missing_values", "outliers", "scaling", "correlation", "encoding"]:
        run = client.post(f"{API}/datasets/{job_id}/stages/{stage}")
        assert run.status_code == 200, f"{stage}: {run.text}"
        assert run.json()["stage_name"] == stage

        # A stage can legitimately produce ZERO cards (e.g. correlation finds no
        # correlated pairs or leakage in this data). There is nothing to execute
        # in that case, so only execute when the stage created cards.
        if run.json()["cards_created"] == 0:
            continue

        _resolve_all_pending(job_id, stage)

        ex = client.post(f"{API}/datasets/{job_id}/stages/{stage}/execute")
        assert ex.status_code == 200, f"{stage} execute: {ex.text}"
        ex_body = ex.json()
        # Each execute should produce a new (higher) snapshot version.
        assert ex_body["snapshot_version"] >= last_version
        last_version = ex_body["snapshot_version"]

    # queue should now show zero pending
    q = client.get(f"{API}/datasets/{job_id}/queue").json()
    assert q["total_pending"] == 0

    # exports all succeed
    data = client.get(f"{API}/datasets/{job_id}/export/data?format=csv")
    assert data.status_code == 200
    cleaned = pd.read_csv(io.BytesIO(data.content))
    assert cleaned.shape[0] > 0

    audit = client.get(f"{API}/datasets/{job_id}/export/audit")
    assert audit.status_code == 200
    assert len(audit.content) > 0

    pipeline = client.get(f"{API}/datasets/{job_id}/export/pipeline")
    assert pipeline.status_code == 200
    compile(pipeline.content.decode(), "gen.py", "exec")  # valid Python


def test_pipeline_with_overrides_and_skips():
    """The pipeline must also hold together when the human overrides/skips."""
    job_id = _upload(_realistic_csv(), name="mixed.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")

    cards = client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json()
    assert cards, "expected at least one missing-value card"
    # Skip the first, approve the rest.
    for i, c in enumerate(cards):
        if c["status"] != "pending":
            continue
        if i == 0:
            client.post(f"{API}/decisions/{c['id']}/skip")
        else:
            client.post(f"{API}/decisions/{c['id']}/approve", json={})

    ex = client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    assert ex.status_code == 200


# ════════════════════════════════════════════════════════════
# 2. EDGE CASES — must fail cleanly, never crash
# ════════════════════════════════════════════════════════════
def test_single_column_file():
    csv = b"value\n1\n2\n3\n4\n5\n"
    job_id = _upload(csv, name="single.csv")
    r = client.post(f"{API}/datasets/{job_id}/profile")
    assert r.status_code == 200
    assert r.json()["column_count"] == 1


def test_single_row_file():
    csv = b"a,b,c\n1,2,3\n"
    job_id = _upload(csv, name="onerow.csv")
    r = client.post(f"{API}/datasets/{job_id}/profile")
    # One row is degenerate but must not crash; either profiles or 422s cleanly.
    assert r.status_code in (200, 422)


def test_all_missing_column():
    csv = b"good,empty\n1,\n2,\n3,\n4,\n"
    job_id = _upload(csv, name="allmissing.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    assert r.status_code == 200  # should recommend dropping the empty column


def test_profile_before_upload_is_404():
    r = client.post(f"{API}/datasets/this-id-does-not-exist/profile")
    assert r.status_code == 404


def test_stage_before_profile_fails_cleanly():
    csv = b"a,b\n1,2\n3,4\n5,6\n"
    job_id = _upload(csv, name="noprofile.csv")
    # Run a stage WITHOUT profiling first.
    r = client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    assert r.status_code == 422  # clean validation error, not a 500


def test_execute_unknown_stage_or_job():
    r = client.post(f"{API}/datasets/nope/stages/missing_values/execute")
    assert r.status_code in (404, 422)


def test_export_before_cleaning_returns_raw():
    """Exporting before any stage runs should give back the raw data, not crash."""
    csv = b"a,b\n1,2\n3,4\n"
    job_id = _upload(csv, name="raw.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.get(f"{API}/datasets/{job_id}/export/data?format=csv")
    assert r.status_code == 200
    df = pd.read_csv(io.BytesIO(r.content))
    assert list(df.columns) == ["a", "b"]


def test_bad_format_param_rejected():
    csv = b"a,b\n1,2\n3,4\n"
    job_id = _upload(csv, name="fmt.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.get(f"{API}/datasets/{job_id}/export/data?format=xml")
    assert r.status_code == 422  # only csv|parquet allowed


def test_duplicate_upload_gets_distinct_jobs():
    csv = b"a,b\n1,2\n3,4\n"
    j1 = _upload(csv, name="dup.csv")
    j2 = _upload(csv, name="dup.csv")
    assert j1 != j2  # same bytes, independent jobs


def test_unknown_decision_action_is_safe():
    """Overriding with a nonsense action must not crash execution."""
    csv = _realistic_csv()
    job_id = _upload(csv, name="weird.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    cards = client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json()
    pend = [c for c in cards if c["status"] == "pending"]
    if pend:
        # Override with a clearly invalid action.
        client.post(
            f"{API}/decisions/{pend[0]['id']}/override",
            json={"action": "definitely_not_a_real_action", "reason": "test"},
        )
        ex = client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
        # Must still return cleanly (the unknown action becomes a safe no-op).
        assert ex.status_code == 200


# ════════════════════════════════════════════════════════════
# 3. META — version + health
# ════════════════════════════════════════════════════════════
def test_version_is_stable():
    """The API reports the version the package is built with — one number,
    stated once in pyproject.toml and once in settings, and they must agree —
    and a stable release carries no beta/rc suffix."""
    import re
    from pathlib import Path
    r = client.get("/").json()
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    packaged = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    assert r["version"] == packaged, (r["version"], packaged)
    assert re.fullmatch(r"\d+\.\d+\.\d+", r["version"]), "stable release: no beta/rc suffix"


def test_health_ok():
    r = client.get(f"{API}/health")
    assert r.status_code == 200
    assert r.json().get("status") in ("ok", "healthy") or r.json().get("ok") is True


# ════════════════════════════════════════════════════════════
# 4. WORKBENCH SUPPORT — comparison endpoint + upload limit
# ════════════════════════════════════════════════════════════
def test_root_reports_max_upload_mb():
    r = client.get("/").json()
    assert "max_upload_mb" in r
    assert isinstance(r["max_upload_mb"], int)
    assert r["max_upload_mb"] > 0


def test_comparison_before_cleaning():
    csv = _realistic_csv()
    job_id = _upload(csv, name="cmp.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.get(f"{API}/datasets/{job_id}/comparison")
    assert r.status_code == 200
    body = r.json()
    assert body["cleaned"] is False
    # before and after identical when nothing executed
    assert body["before"]["column_count"] == body["after"]["column_count"]
    assert "types" in body["before"] and "sample" in body["before"]


def test_comparison_after_cleaning_shows_changes():
    job_id = _upload(_realistic_csv(), name="cmp2.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    # run + execute encoding so columns change (one-hot adds columns)
    run = client.post(f"{API}/datasets/{job_id}/stages/encoding")
    if run.json()["cards_created"] > 0:
        _resolve_all_pending(job_id, "encoding")
        client.post(f"{API}/datasets/{job_id}/stages/encoding/execute")
        r = client.get(f"{API}/datasets/{job_id}/comparison").json()
        assert r["cleaned"] is True
        assert r["snapshot_version"] >= 1
        # types dict present for both sides
        assert isinstance(r["before"]["types"], dict)
        assert isinstance(r["after"]["types"], dict)


def test_comparison_unknown_job_404():
    r = client.get(f"{API}/datasets/nope/comparison")
    assert r.status_code == 404


def test_root_reports_effective_upload_limit():
    r = client.get("/").json()
    assert "effective_max_upload_mb" in r
    assert isinstance(r["effective_max_upload_mb"], int)
    assert r["effective_max_upload_mb"] > 0
    # The effective limit is now RAM-aware (streamable ceiling), computed from
    # available memory, so it is independent of the static MAX_UPLOAD_MB. It must
    # never exceed the 10 GB hard ceiling enforced by the memory module.
    assert r["effective_max_upload_mb"] <= 10240


def test_system_limits_endpoint():
    r = client.get(f"{API}/system/limits")
    assert r.status_code == 200
    b = r.json()
    assert "streamable_max_mb" in b and "heavy_max_mb" in b and "effective_max_mb" in b
    # streamable ceiling is always >= heavy ceiling, both positive
    assert b["streamable_max_mb"] >= b["heavy_max_mb"] > 0
    assert b["effective_max_mb"] == b["streamable_max_mb"]


def test_root_reports_memory_limits():
    r = client.get("/").json()
    assert "memory_limits" in r
    assert "heavy_max_mb" in r["memory_limits"]
    assert "streamable_max_mb" in r["memory_limits"]


def test_notebook_register_dataframe_no_upload():
    # The notebook bridge registers an in-memory DataFrame as a job WITHOUT an
    # HTTP upload, then every normal endpoint must work on it.
    import pandas as pd
    from app.notebook import register_dataframe
    df = pd.DataFrame({"a": [1, 2, 3, None], "b": ["x", "y", "x", "z"]})
    job_id = register_dataframe(df, filename="nb_test")
    assert isinstance(job_id, str) and len(job_id) > 10
    # The job is now usable exactly like an uploaded one:
    prof = client.post(f"{API}/datasets/{job_id}/profile")
    assert prof.status_code == 200, prof.text
    body = prof.json()
    assert body["row_count"] == 4
    assert body["column_count"] == 2


def test_notebook_session_current_round_trips():
    # Session.current() must return the dataframe that was registered.
    import pandas as pd
    from app.notebook import register_dataframe, Session
    df = pd.DataFrame({"x": [10, 20, 30], "y": [1.5, 2.5, 3.5]})
    job_id = register_dataframe(df, filename="nb_round")
    sess = Session(job_id, port=0)
    back = sess.current()
    assert list(back.columns) == ["x", "y"]
    assert back.shape[0] == 3
    assert back["x"].tolist() == [10, 20, 30]


def test_system_llm_endpoint_lists_five_providers():
    r = client.get(f"{API}/system/llm")
    assert r.status_code == 200
    b = r.json()
    ids = [o["id"] for o in b["options"]]
    assert ids == ["groq", "openai", "anthropic", "gemini", "mistral"]
    # each option must carry the metadata the UI needs
    for o in b["options"]:
        for k in ("label", "env_key", "default_model", "install", "signup", "key_set"):
            assert k in o, f"{o['id']} missing {k}"
    # LLM forced disabled by conftest
    assert b["enabled"] is False


def test_llm_configure_rejects_unknown_provider():
    r = client.post(f"{API}/system/llm/configure",
                    json={"provider": "fakebot", "api_key": "x"})
    assert r.status_code == 200    # endpoint returns 200 with ok:false (designed UX)
    b = r.json()
    assert b["ok"] is False
    assert "unknown provider" in b["reason"].lower()


def test_llm_configure_rejects_empty_key():
    r = client.post(f"{API}/system/llm/configure",
                    json={"provider": "openai", "api_key": ""})
    assert r.status_code == 200
    b = r.json()
    assert b["ok"] is False
    assert "empty" in b["reason"].lower()


def test_llm_configure_disable_succeeds():
    r = client.post(f"{API}/system/llm/configure",
                    json={"provider": "", "api_key": ""})
    assert r.status_code == 200
    b = r.json()
    assert b["ok"] is True
    assert b["verified"] is True
    assert b["provider"] == "disabled"


def test_notebook_set_api_key_helper_exists():
    import prepro_auto
    assert hasattr(prepro_auto, "set_api_key")
    # disabling via the helper works (no network)
    r = prepro_auto.set_api_key("", "")
    assert r["ok"] is True
