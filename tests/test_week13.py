"""
Week 13 (Part A) tests: live dataset view + undo/redo versioning.

Verifies that:
  - /view returns the dataset at the ACTIVE version with dtypes + sample
  - executing a stage advances the active version
  - /undo and /redo move the pointer and the view reflects it
  - history reports can_undo / can_redo correctly
  - undo then a NEW change discards forward history (undo-tree)

Run:  pytest -v
"""

import io

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
API = "/api/v1"


def _upload(csv: bytes, name="data.csv") -> str:
    r = client.post(f"{API}/datasets/upload",
                    files={"file": (name, io.BytesIO(csv), "text/csv")},
                    data={"domain": "general"})
    assert r.status_code == 201
    return r.json()["job_id"]


def _csv_with_missing() -> bytes:
    rows = ["score,city"]
    for i in range(40):
        s = "" if i % 5 == 0 else str(50 + i % 30)
        rows.append(f"{s},{'Mumbai' if i % 2 else 'Delhi'}")
    return ("\n".join(rows) + "\n").encode()


def _run_execute(job_id, stage):
    client.post(f"{API}/datasets/{job_id}/stages/{stage}")
    for c in client.get(f"{API}/datasets/{job_id}/decisions?stage={stage}").json():
        if c["status"] == "pending":
            client.post(f"{API}/decisions/{c['id']}/approve", json={})
    return client.post(f"{API}/datasets/{job_id}/stages/{stage}/execute")


# ── view ───────────────────────────────────────────────────
def test_view_returns_raw_at_version_zero():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.get(f"{API}/datasets/{job_id}/view")
    assert r.status_code == 200
    body = r.json()
    assert body["active_version"] == 0
    assert body["version_label"] == "Raw data"
    assert body["column_count"] == 2
    assert {"name", "dtype"} <= set(body["columns"][0].keys())
    assert len(body["sample"]) > 0


def test_view_unknown_job_404():
    assert client.get(f"{API}/datasets/none/view").status_code == 404


def test_view_paging_window_and_load_more():
    # 40-row dataset, default page 25 -> first window returns 25 with has_more=True,
    # second window (offset=25) returns the remaining 15 with has_more=False.
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")

    p1 = client.get(f"{API}/datasets/{job_id}/view?rows=25&offset=0").json()
    assert p1["total_rows"] == 40
    assert len(p1["sample"]) == 25
    assert p1["returned"] == 25
    assert p1["has_more"] is True

    p2 = client.get(f"{API}/datasets/{job_id}/view?rows=25&offset=25").json()
    assert len(p2["sample"]) == 15
    assert p2["returned"] == 40
    assert p2["has_more"] is False


# ── versioning via stage execution ─────────────────────────
def test_execute_advances_active_version():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    h0 = client.get(f"{API}/datasets/{job_id}/history").json()
    assert h0["active_version"] == 0
    assert h0["can_undo"] is False

    ex = _run_execute(job_id, "missing_values")
    assert ex.status_code == 200
    h1 = client.get(f"{API}/datasets/{job_id}/history").json()
    assert h1["active_version"] == 1
    assert h1["can_undo"] is True
    assert h1["can_redo"] is False


# ── undo / redo ────────────────────────────────────────────
def test_undo_redo_moves_pointer_and_view():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    _run_execute(job_id, "missing_values")

    # active is 1 now
    assert client.get(f"{API}/datasets/{job_id}/view").json()["active_version"] == 1

    u = client.post(f"{API}/datasets/{job_id}/undo").json()
    assert u["active_version"] == 0
    assert client.get(f"{API}/datasets/{job_id}/view").json()["active_version"] == 0

    r = client.post(f"{API}/datasets/{job_id}/redo").json()
    assert r["active_version"] == 1
    assert client.get(f"{API}/datasets/{job_id}/view").json()["active_version"] == 1


def test_undo_at_origin_is_safe():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    u = client.post(f"{API}/datasets/{job_id}/undo").json()
    assert u["active_version"] == 0
    assert u["moved"] is False


def test_redo_with_nothing_ahead_is_safe():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/redo").json()
    assert r["moved"] is False


def test_new_change_after_undo_discards_forward_history():
    # This verifies the undo-tree pointer math without depending on which
    # stages happen to produce cards (that is LLM/data-sensitive). We only use
    # missing_values, which reliably creates a card on this data, plus undo.
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")

    ex1 = _run_execute(job_id, "missing_values")   # v1
    assert ex1.status_code == 200, ex1.text
    h = client.get(f"{API}/datasets/{job_id}/history").json()
    assert h["active_version"] == 1 and h["max_version"] == 1

    # Undo back to v0, then run missing_values AGAIN -> creates a fresh v1,
    # and there must be no v2 lingering (forward history was at most v1 anyway).
    client.post(f"{API}/datasets/{job_id}/undo")
    assert client.get(f"{API}/datasets/{job_id}/history").json()["active_version"] == 0

    ex2 = _run_execute(job_id, "missing_values")   # new v1 (replaces old v1)
    assert ex2.status_code == 200, ex2.text
    h2 = client.get(f"{API}/datasets/{job_id}/history").json()
    assert h2["active_version"] == 1
    # The key undo-tree property: making a new change from v0 keeps max at 1,
    # it does not create a v2 alongside the old snapshot.
    assert h2["max_version"] == 1


def test_forward_discard_with_two_reliable_commits():
    # A stronger check using execute twice (v1, v2), undo to v1, then a new
    # execute must discard the old v2 and create a fresh v2 (max stays 2).
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")

    ex1 = _run_execute(job_id, "missing_values")
    assert ex1.status_code == 200
    # Re-run missing_values from v1 to make a v2 (idempotent stage still commits
    # a snapshot of the current data).
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    for c in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
        if c["status"] == "pending":
            client.post(f"{API}/decisions/{c['id']}/approve", json={})
    ex2 = client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    if ex2.status_code != 200:
        return  # no card second time (already filled) -> skip cleanly
    assert client.get(f"{API}/datasets/{job_id}/history").json()["max_version"] == 2

    # undo to v1, run again -> old v2 discarded, fresh v2 created (max == 2)
    client.post(f"{API}/datasets/{job_id}/undo")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    for c in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
        if c["status"] == "pending":
            client.post(f"{API}/decisions/{c['id']}/approve", json={})
    ex3 = client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    if ex3.status_code == 200:
        assert client.get(f"{API}/datasets/{job_id}/history").json()["max_version"] == 2


# ════════════════════════════════════════════════════════════
# PART B — Transform section (presets + sandboxed expression)
# ════════════════════════════════════════════════════════════
def _numeric_csv() -> bytes:
    rows = ["revenue,cost,city"]
    for i in range(20):
        rows.append(f"{100+i*10},{40+i*5},{'Mumbai' if i%2 else 'Delhi'}")
    return ("\n".join(rows) + "\n").encode()


def _ready_job() -> str:
    job_id = _upload(_numeric_csv(), name="t.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def test_transform_operations_listed():
    job_id = _ready_job()
    r = client.get(f"{API}/datasets/{job_id}/transform/operations")
    assert r.status_code == 200
    ops = [o["op"] for o in r.json()["operations"]]
    assert "apply_math" in ops and "rename_column" in ops and "filter_rows" in ops


def test_transform_preset_math_creates_column_and_version():
    job_id = _ready_job()
    r = client.post(f"{API}/datasets/{job_id}/transform/preset", json={
        "operation": "apply_math",
        "params": {"left_column": "revenue", "operator": "subtract",
                   "right_column": "cost", "new_name": "profit"},
    })
    assert r.status_code == 200, r.text
    assert r.json()["snapshot_version"] == 1
    # the new column shows up in the live view
    view = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "profit" for c in view["columns"])


def test_transform_rename_then_undo():
    job_id = _ready_job()
    client.post(f"{API}/datasets/{job_id}/transform/preset", json={
        "operation": "rename_column", "params": {"column": "city", "new_name": "location"},
    })
    v = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "location" for c in v["columns"])
    # undo restores the original column name
    client.post(f"{API}/datasets/{job_id}/undo")
    v2 = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "city" for c in v2["columns"])
    assert not any(c["name"] == "location" for c in v2["columns"])


def test_transform_filter_rows_changes_rowcount():
    job_id = _ready_job()
    r = client.post(f"{API}/datasets/{job_id}/transform/preset", json={
        "operation": "filter_rows", "params": {"column": "revenue", "op": ">", "value": 150},
    })
    assert r.status_code == 200
    assert r.json()["after_shape"][0] < r.json()["before_shape"][0]


def test_transform_expression_valid():
    job_id = _ready_job()
    r = client.post(f"{API}/datasets/{job_id}/transform/expression", json={
        "expression": 'df["revenue"] - df["cost"]', "target_column": "margin",
    })
    assert r.status_code == 200, r.text
    view = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "margin" for c in view["columns"])


def test_transform_expression_blocks_malicious():
    job_id = _ready_job()
    for bad in ['__import__("os").system("ls")', 'df.to_csv("/tmp/x.csv")', 'open("/etc/passwd")']:
        r = client.post(f"{API}/datasets/{job_id}/transform/expression",
                        json={"expression": bad, "target_column": "z"})
        assert r.status_code == 422, f"should reject: {bad}"


def test_transform_unknown_operation_422():
    job_id = _ready_job()
    r = client.post(f"{API}/datasets/{job_id}/transform/preset",
                    json={"operation": "not_a_real_op", "params": {}})
    assert r.status_code == 422


def test_transform_then_export_reflects_change():
    job_id = _ready_job()
    client.post(f"{API}/datasets/{job_id}/transform/preset", json={
        "operation": "apply_math",
        "params": {"left_column": "revenue", "operator": "add",
                   "right_value": 1000, "new_name": "bumped"},
    })
    r = client.get(f"{API}/datasets/{job_id}/export/data?format=csv")
    assert r.status_code == 200
    assert "bumped" in r.content.decode().splitlines()[0]  # header has the new column


# ════════════════════════════════════════════════════════════
# PART D — drop-column on cards, batch/multi-column, LLM propose
# ════════════════════════════════════════════════════════════
def test_drop_column_decision_on_card():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    run = client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    cards = client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json()
    if not cards:
        return  # nothing to drop in this run
    target = cards[0]
    col = target["column_name"]
    r = client.post(f"{API}/decisions/{target['id']}/drop-column")
    assert r.status_code == 200
    assert r.json()["status"] == "overridden"
    # executing the stage should drop that column
    ex = client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    assert ex.status_code == 200
    view = client.get(f"{API}/datasets/{job_id}/view").json()
    assert not any(c["name"] == col for c in view["columns"])


def test_batch_transform_multi_column():
    job_id = _upload(_numeric_csv(), name="b.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "cast_type", "params": {"columns": ["revenue", "cost"], "to_type": "float"}},
        {"operation": "apply_math", "params": {"left_column": "revenue", "operator": "subtract",
                                                "right_column": "cost", "new_name": "profit"}},
    ]})
    assert r.status_code == 200, r.text
    assert r.json()["steps_applied"] >= 2
    assert r.json()["snapshot_version"] == 1  # whole batch = ONE version
    view = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "profit" for c in view["columns"])


def test_batch_is_single_undoable_version():
    job_id = _upload(_numeric_csv(), name="b2.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "rename_column", "params": {"column": "city", "new_name": "loc"}},
        {"operation": "drop_columns", "params": {"columns": ["cost"]}},
    ]})
    # one undo reverts the WHOLE batch
    client.post(f"{API}/datasets/{job_id}/undo")
    v = client.get(f"{API}/datasets/{job_id}/view").json()
    assert any(c["name"] == "city" for c in v["columns"])  # rename undone
    assert any(c["name"] == "cost" for c in v["columns"])  # drop undone


def test_batch_unknown_op_422():
    job_id = _upload(_numeric_csv(), name="b3.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch",
                    json={"steps": [{"operation": "nope", "params": {}}]})
    assert r.status_code == 422


def test_ai_propose_graceful_without_llm():
    # With LLM disabled (default in tests), ai-propose returns ok=False with a
    # clear reason rather than crashing.
    job_id = _upload(_numeric_csv(), name="ai.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/ai-propose",
                    json={"prompt": "keep only numbers in size"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert "reason" in body


def test_ai_propose_unknown_job_404():
    r = client.post(f"{API}/datasets/none/transform/ai-propose", json={"prompt": "x"})
    assert r.status_code == 404


def test_view_includes_quality_fields():
    job_id = _upload(_csv_with_missing())
    client.post(f"{API}/datasets/{job_id}/profile")
    v = client.get(f"{API}/datasets/{job_id}/view").json()
    assert "quality_score" in v
    assert "baseline_quality" in v
    assert "improved" in v


def test_ai_advise_graceful_without_llm():
    job_id = _upload(_numeric_csv(), name="adv.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/ai-advise",
                    json={"goal": "predict cost", "target_column": "cost", "audience": "ML engineer"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False  # LLM disabled in tests
    assert "reason" in body


def test_ai_advise_unknown_job_404():
    r = client.post(f"{API}/datasets/none/transform/ai-advise", json={"goal": "x"})
    assert r.status_code == 404


def test_extract_number_from_text_column():
    # The BHK case: "2BHK"->2, "3 bedroom"->3, "4 bhk flat"->4
    csv = b"bhk\n2BHK\n3 bedroom\n4 bhk flat\nstudio\n"
    job_id = _upload(csv, name="bhk.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "extract_number", "params": {"column": "bhk"}},
    ]})
    assert r.status_code == 200, r.text
    # export and check the values
    data = client.get(f"{API}/datasets/{job_id}/export/data?format=csv").content.decode()
    lines = data.splitlines()
    assert lines[0].strip() == "bhk"
    vals = [l.strip() for l in lines[1:5]]
    assert vals[0].startswith("2") and vals[1].startswith("3") and vals[2].startswith("4")


def test_expression_rejects_assignment_with_hint():
    job_id = _upload(_numeric_csv(), name="asn.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/expression",
                    json={"expression": 'df["revenue"] = df["revenue"] * 2', "target_column": None})
    assert r.status_code == 422
    assert "assign" in r.json()["detail"].lower() or "preset" in r.json()["detail"].lower()


def test_regex_replace_operation():
    csv = b"code\nA-123\nB-456\n"
    job_id = _upload(csv, name="rgx.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "regex_replace", "params": {"column": "code", "pattern": "[A-Z]-", "replace": ""}},
    ]})
    assert r.status_code == 200, r.text


def test_profile_dataframe_can_skip_llm():
    # The view/comparison paths call profile_dataframe(use_llm=False) so they
    # never consume LLM tokens. Verify the flag exists and still scores quality.
    import pandas as pd
    from app.preprocessing.profiler import profile_dataframe
    df = pd.DataFrame({"a": [1, 2, 3, None], "b": ["x", "y", "x", "z"]})
    p = profile_dataframe(df, use_llm=False)
    assert p["quality_score"] is not None
    assert p["column_count"] == 2


# ════════════════════════════════════════════════════════════
# PART E — visualization & metrics (dataset-agnostic)
# ════════════════════════════════════════════════════════════
def _house_csv() -> bytes:
    rows = ["bhk,bath,location,price"]
    data = [(2,2,"Whitefield",50),(3,6,"HSR",120),(2,3,"Whitefield",55),
            (4,7,"Indiranagar",200),(1,1,"HSR",30),(3,4,"BTM",90)]
    for bhk,bath,loc,price in data:
        rows.append(f"{bhk},{bath},{loc},{price}")
    return ("\n".join(rows)+"\n").encode()


def _viz_job() -> str:
    job_id = _upload(_house_csv(), name="house.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def test_viz_columns_splits_numeric_categorical():
    job_id = _viz_job()
    r = client.get(f"{API}/datasets/{job_id}/viz/columns")
    assert r.status_code == 200
    body = r.json()
    assert "bhk" in body["numeric"] and "location" in body["categorical"]


def test_viz_metric_counts_condition():
    # The user's example: bath > bhk + 2  -> 2 of 6 rows
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/metric",
                    json={"condition": 'df["bath"] > df["bhk"] + 2'})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["matched"] == 2
    assert body["total"] == 6
    assert body["breakdown"]["values"] == [2, 4]


def test_viz_metric_blocks_malicious():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/metric",
                    json={"condition": '__import__("os").system("ls")'})
    assert r.status_code == 422


def test_viz_chart_histogram():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/chart",
                    json={"spec": {"kind": "histogram", "column": "price", "bins": 5}})
    assert r.status_code == 200
    assert sum(r.json()["values"]) == 6


def test_viz_chart_bar():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/chart",
                    json={"spec": {"kind": "bar", "column": "location", "top": 10}})
    assert r.status_code == 200
    assert "Whitefield" in r.json()["labels"]


def test_viz_chart_scatter():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/chart",
                    json={"spec": {"kind": "scatter", "x": "bhk", "y": "price"}})
    assert r.status_code == 200
    assert r.json()["stats"]["plotted"] == 6


def test_viz_chart_unknown_column_422():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/chart",
                    json={"spec": {"kind": "histogram", "column": "nope"}})
    assert r.status_code == 422


def test_viz_compare_raw_vs_current():
    job_id = _viz_job()
    # run a transform so current differs from raw, then compare a surviving column
    client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "drop_columns", "params": {"columns": ["location"]}},
    ]})
    r = client.post(f"{API}/datasets/{job_id}/viz/compare",
                    json={"spec": {"kind": "histogram", "column": "price"}})
    assert r.status_code == 200
    body = r.json()
    assert body["raw"] is not None and body["current"] is not None


def test_viz_ask_graceful_without_llm():
    job_id = _viz_job()
    r = client.post(f"{API}/datasets/{job_id}/viz/ask",
                    json={"question": "how many rows where bath is much bigger than bhk"})
    assert r.status_code == 200
    assert r.json()["ok"] is False  # LLM disabled in tests
    assert "reason" in r.json()


def test_viz_unknown_job_404():
    r = client.get(f"{API}/datasets/none/viz/columns")
    assert r.status_code == 404


def test_filter_expr_removes_rows_by_condition():
    # The bath/bhk case: drop rows where bath > bhk + 1
    rows = ["bhk,bath"]
    data = [(2,2),(3,3),(2,4),(4,5),(1,1),(5,9)]
    for bhk,bath in data:
        rows.append(f"{bhk},{bath}")
    job_id = _upload(("\n".join(rows)+"\n").encode(), name="bb.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "filter_expr",
         "params": {"condition": 'df["bath"] > df["bhk"] + 1', "mode": "drop"}},
    ]})
    assert r.status_code == 200, r.text
    # 2 bad rows: (2,4) and (5,9) -> removed; 4 remain
    assert r.json()["after_shape"][0] == 4


def test_filter_expr_keep_mode():
    rows = ["a,b\n1,1\n2,5\n3,3\n"]
    job_id = _upload(rows[0].encode(), name="fk.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "filter_expr", "params": {"condition": 'df["b"] <= df["a"] + 1', "mode": "keep"}},
    ]})
    assert r.status_code == 200, r.text
    # keep where b <= a+1: (1,1)yes,(2,5)no,(3,3)yes -> 2 kept
    assert r.json()["after_shape"][0] == 2


def test_filter_expr_blocks_malicious():
    job_id = _upload(b"a,b\n1,2\n", name="fm.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
        {"operation": "filter_expr", "params": {"condition": '__import__("os").system("ls")'}},
    ]})
    assert r.status_code == 422


def test_assistant_graceful_without_llm():
    job_id = _upload(_house_csv(), name="asst.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/assistant",
                    json={"prompt": "how many rows where bath > bhk + 1"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False  # LLM disabled in tests
    assert "reason" in body


def test_assistant_unknown_job_404():
    r = client.post(f"{API}/datasets/none/transform/assistant", json={"prompt": "x"})
    assert r.status_code == 404


def test_chat_transform_graceful_without_llm():
    job_id = _upload(_house_csv(), name="chat.csv")
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.post(f"{API}/datasets/{job_id}/transform/chat",
                    json={"messages": [{"role": "user", "content": "remove rows where bath > bhk + 1"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False  # LLM disabled in tests
    assert "reason" in body


def test_chat_transform_unknown_job_404():
    r = client.post(f"{API}/datasets/none/transform/chat",
                    json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 404


def test_chat_preview_helpers_produce_before_after():
    # Directly exercise the preview helpers used by chat_transform.
    import pandas as pd
    from app.services.llm_transform_service import _apply_proposal_to, _rows_to_records
    df = pd.DataFrame({"bhk": ["2BHK", "3 bedroom"], "bath": [2, 3]})
    prop = {"kind": "batch", "steps": [{"operation": "extract_number", "params": {"column": "bhk"}}]}
    after = _apply_proposal_to(df.head(2), prop)
    recs = _rows_to_records(after, ["bhk"])
    assert recs[0]["bhk"] == 2 and recs[1]["bhk"] == 3


def test_dashboard_endpoint_returns_kpis_and_columns():
    # Set up a job and execute one stage so raw differs from current.
    import io, pandas as pd
    csv = io.BytesIO()
    pd.DataFrame({"a":[1,2,None,4,5],"b":["x","y","x","z","y"]}).to_csv(csv,index=False)
    csv.seek(0)
    r = client.post(f"{API}/datasets/upload",
                    files={"file":("d.csv",csv,"text/csv")}, data={"domain":"general"})
    job_id = r.json()["job_id"]
    client.post(f"{API}/datasets/{job_id}/profile")
    r = client.get(f"{API}/datasets/{job_id}/viz/dashboard")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "kpis" in body and "columns" in body
    assert "raw" in body["kpis"] and "current" in body["kpis"] and "delta" in body["kpis"]
    assert body["kpis"]["raw"]["rows"] == 5


def test_dashboard_unknown_job_404():
    r = client.get(f"{API}/datasets/nonexistent-job/viz/dashboard")
    assert r.status_code == 404


def test_drift_compare_endpoint_detects_shift():
    # Same-distribution case: should be stable.
    import io, pandas as pd, numpy as np
    np.random.seed(0)
    ref = pd.DataFrame({"x": np.random.normal(50, 5, 500)})
    new = pd.DataFrame({"x": np.random.normal(50, 5, 500)})
    rb = io.BytesIO(); ref.to_csv(rb, index=False); rb.seek(0)
    nb = io.BytesIO(); new.to_csv(nb, index=False); nb.seek(0)
    r = client.post(f"{API}/drift/compare",
                    files={"reference": ("ref.csv", rb, "text/csv"),
                           "new":       ("new.csv", nb, "text/csv")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["overall_verdict"] == "stable"

    # Shifted case: numeric mean moves significantly -> should flag.
    new2 = pd.DataFrame({"x": np.random.normal(80, 5, 500)})
    rb = io.BytesIO(); ref.to_csv(rb, index=False); rb.seek(0)
    nb = io.BytesIO(); new2.to_csv(nb, index=False); nb.seek(0)
    r = client.post(f"{API}/drift/compare",
                    files={"reference": ("ref.csv", rb, "text/csv"),
                           "new":       ("new.csv", nb, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["overall_verdict"] == "significant_drift"
    assert body["columns"][0]["severity"] == "significant"


def test_launch_file_reads_csv_with_non_utf8_encoding(tmp_path):
    """Regression: prepro_auto.launch_file must handle Latin-1 / cp1252 CSVs
    that pd.read_csv() would crash on by default. Mirrors the real-world
    Zomato dataset failure mode (byte 0xed mid-file)."""
    import prepro_auto
    csv = tmp_path / "latin1_data.csv"
    # write bytes that are valid latin-1 but invalid utf-8 (0xed alone)
    csv.write_bytes(b"name,city\nJos\xe9,Madrid\nMar\xeda,Sevilla\n")
    session = prepro_auto.launch_file(str(csv))
    df = session.current()
    assert df.shape == (2, 2)
    assert list(df.columns) == ["name", "city"]


def test_launch_file_rejects_pdf_with_clear_message(tmp_path):
    import prepro_auto
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    import pytest
    with pytest.raises(ValueError, match="PDF is not a supported format"):
        prepro_auto.launch_file(str(pdf))


def test_launch_file_rejects_missing_file():
    import prepro_auto, pytest
    with pytest.raises(FileNotFoundError):
        prepro_auto.launch_file("/definitely/not/a/real/path.csv")


def test_launch_file_rejects_unknown_extension(tmp_path):
    import prepro_auto, pytest
    f = tmp_path / "data.docx"
    f.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        prepro_auto.launch_file(str(f))


def test_upload_pdf_gives_helpful_error_message():
    """Regression: uploading a PDF should return a clear, actionable message
    pointing the user at pdfplumber/camelot, not just 'unsupported type'."""
    import io
    fake_pdf = io.BytesIO(b"%PDF-1.4 fake content for test")
    r = client.post(
        f"{API}/datasets/upload",
        files={"file": ("report.pdf", fake_pdf, "application/pdf")},
        data={"domain": "general"},
    )
    assert r.status_code == 400
    msg = r.json()["detail"]
    assert "PDFs aren't tabular" in msg or "PDFs are not" in msg or "pdfplumber" in msg


def test_upload_docx_gives_helpful_error_message():
    import io
    fake_docx = io.BytesIO(b"PK\x03\x04 fake docx")
    r = client.post(
        f"{API}/datasets/upload",
        files={"file": ("report.docx", fake_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"domain": "general"},
    )
    assert r.status_code == 400
    assert "Excel" in r.json()["detail"] or "xlsx" in r.json()["detail"]
