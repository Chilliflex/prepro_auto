"""AI filtering plans must preview, apply, and copy with the same semantics."""

import ast
import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.transforms import (
    TransformError, apply_batch, apply_expression, expression_violation,
    to_expression_code, to_pandas_code,
)
from app.services.llm_client import llm

client = TestClient(app)
CONDITION = "df['bath'] > df['size'] + 1"


def plan(prepare=None, condition=CONDITION):
    steps = ([prepare] if prepare else []) + [
        {"operation": "filter_expr", "params": {"expr": condition, "mode": "drop"}},
    ]
    return {"kind": "batch", "steps": steps}


@pytest.mark.parametrize("size,prepare", [
    ([2, 2, 3, 1], None),
    (["2", "2", "3", "1"], {"operation": "cast_type", "params": {"column": "size", "dtype": "int64"}}),
    (["2 BHK", "2 BHK", "3 Bedroom", "1 BHK"],
     {"operation": "extract_number", "params": {"column": "size", "as_int": True}}),
])
def test_notebook_code_and_expression_match_the_preset_for_bath_rule(size, prepare):
    frame = pd.DataFrame({"size": size, "bath": [3, 4, 4, 3], "id": [10, 20, 30, 40]})
    proposal = plan(prepare)
    expected, _ = apply_batch(frame, proposal["steps"])
    assert expected["id"].tolist() == [10, 30]  # equality at size+1 is kept
    code = to_pandas_code(proposal)
    assert "unknown cast" not in code and "rejected" not in code
    env = {"df": frame.copy(), "pd": pd}
    exec(code, env)
    pd.testing.assert_frame_equal(env["df"], expected)
    expr = to_expression_code(proposal, frame)
    assert expr is not None
    assert expression_violation(expr) is None
    ast.parse(expr, mode="eval")  # one expression, never assignment statements
    actual, _ = apply_expression(frame, expr, None)
    pd.testing.assert_frame_equal(actual, expected)
    if prepare is None:
        assert expr == "df[df['bath'] <= df['size'] + 1]"


@pytest.mark.parametrize("nullable", [False, True])
def test_drop_expression_preserves_rows_with_unknown_values(nullable):
    frame = pd.DataFrame({"size": [2, None, 2, 3], "bath": [4, 7, None, 4]})
    if nullable:
        frame = frame.astype("Int64")
    proposal = plan()
    expected, _ = apply_batch(frame, proposal["steps"])
    actual, _ = apply_expression(frame, to_expression_code(proposal, frame), None)
    assert len(expected) == 3
    pd.testing.assert_frame_equal(actual, expected)


def test_invalid_mode_is_rejected_instead_of_silently_keeping_rows():
    with pytest.raises(TransformError, match="Filter mode"):
        apply_batch(pd.DataFrame({"size": [2], "bath": [4]}), [
            {"operation": "filter_expr", "params": {"expr": CONDITION, "mode": "remove"}},
        ])


def test_expression_conversion_never_exports_an_unsafe_condition():
    assert to_expression_code(plan(condition="__import__('os').getcwd()")) is None
    assert to_expression_code(plan(
        {"operation": "cast_type", "params": {"column": "size", "to_type": "int"}},
        condition="__import__('os').getcwd()",
    )) is None


def _chat(frame, reply, monkeypatch, prompt="Remove rows where bath is greater than size plus 1"):
    raw = io.BytesIO(frame.to_csv(index=False).encode())
    uploaded = client.post("/api/v1/datasets/upload", files={"file": ("houses.csv", raw, "text/csv")})
    jid = uploaded.json()["job_id"]
    monkeypatch.setattr(llm, "is_enabled", lambda: True)
    def complete(system, user, **kwargs):
        assert "cast_type {column, to_type:" in system
        assert "filter_expr {condition" in system
        assert "FULL filtered DataFrame" in system
        return reply
    monkeypatch.setattr(llm, "complete_json", complete)
    response = client.post(f"/api/v1/datasets/{jid}/transform/chat", json={
        "messages": [{"role": "user", "content": prompt}],
    })
    assert response.status_code == 200
    return jid, response.json()


def test_chat_normalizes_reported_aliases_and_expression_is_previewable(monkeypatch):
    frame = pd.DataFrame({"size": ["2", "2", "3"], "bath": [3, 4, 4]})
    reply = plan({"operation": "cast_type", "params": {"column": "size", "dtype": "int64"}})
    reply["confirm"] = "Remove rows where bath is greater than size plus 1"
    jid, result = _chat(frame, reply, monkeypatch,
                        prompt="Cast size to integer, then remove rows where bath is greater than size plus 1")
    assert result["ok"] is True
    assert result["proposal"]["steps"][0]["params"]["to_type"] == "int"
    assert result["proposal"]["steps"][1]["params"]["condition"] == CONDITION
    assert result["preview"]["error"] is None
    assert result["preview"]["after_shape"] == [2, 2]
    assert result["code_expression"]
    expression_preview = client.post(f"/api/v1/datasets/{jid}/transform/expression/preview", json={
        "expression": result["code_expression"], "target_column": None,
    })
    assert expression_preview.status_code == 200, expression_preview.text
    assert expression_preview.json()["after_shape"] == [2, 2]
    # Proposal and both previews leave the live dataset untouched.
    assert client.get(f"/api/v1/datasets/{jid}/state").json()["active_version"] == 0
    applied = client.post(f"/api/v1/datasets/{jid}/transform/batch", json={
        "steps": result["proposal"]["steps"],
    })
    assert applied.status_code == 200, applied.text
    assert client.get(f"/api/v1/datasets/{jid}/view").json()["row_count"] == 2


def test_chat_simple_numeric_filter_returns_requested_dataframe_expression(monkeypatch):
    _, result = _chat(pd.DataFrame({"size": [2, 2], "bath": [3, 4]}), plan(), monkeypatch)
    assert result["code_expression"] == "df[df['bath'] <= df['size'] + 1]"


def test_chat_text_size_extracts_number_before_filtering(monkeypatch):
    reply = plan({"operation": "extract_number", "params": {"column": "size", "as_int": True}})
    _, result = _chat(pd.DataFrame({"size": ["2 BHK", "2 BHK"], "bath": [3, 4]}), reply, monkeypatch)
    assert result["preview"]["error"] is None
    assert result["preview"]["after_shape"] == [1, 2]
    assert result["code_expression"]


def test_malformed_ai_filter_does_not_offer_comment_only_code(monkeypatch):
    reply = {"kind": "batch", "steps": [{"operation": "filter_expr", "params": {"mode": "drop"}}]}
    _, result = _chat(pd.DataFrame({"size": [2], "bath": [4]}), reply, monkeypatch,
                      prompt="Remove invalid rows")
    assert result["ok"] is False
    assert "condition" in result["reason"].lower()


def test_concrete_example_corrects_inverted_ai_rule_and_redundant_cast(monkeypatch):
    frame = pd.DataFrame({"size": [2, 2, 2, 4], "bath": [2, 3, 4, 5], "price": [10, 20, 30, 40]})
    wrong = plan({"operation": "cast_type", "params": {"column": "size", "to_type": "int"}},
                 condition="df['bath'] + 1 > df['size']")
    wrong["confirm"] = "Keep bath plus 1 less than or equal to size"
    jid, result = _chat(frame, wrong, monkeypatch, prompt=(
        "remove the rows where value of bath+1 is greater than size, for ex is size is 2 "
        "then bath cannot be more than 3 if greater than 3 then remove that row."))
    assert result["code_expression"] == "df[df['bath'] <= df['size'] + 1]"
    assert result["code_pandas"] == "df = df[df['bath'] <= df['size'] + 1]"
    assert result["preview"]["after_shape"] == [3, 3]
    applied = client.post(f"/api/v1/datasets/{jid}/transform/expression", json=result["proposal"])
    assert applied.status_code == 200
    assert client.get(f"/api/v1/datasets/{jid}/view").json()["row_count"] == 3


def test_inconsistent_numeric_examples_ask_for_clarification(monkeypatch):
    _, result = _chat(pd.DataFrame({"size": [2], "bath": [4]}), plan(), monkeypatch,
        prompt="Remove rows where bath exceeds size. For example size is 2 then bath cannot be more than 3; size is 4 then bath cannot be more than 6.")
    assert result["kind"] == "chat"
    assert "different limits" in result["confirm"]
    assert "proposal" not in result


def test_numeric_rule_is_generic_and_does_not_change_text_or_unknown_values():
    from app.services.filter_intent import numeric_row_rule
    frame = pd.DataFrame({"rooms": [2, 4], "occupants": [3, 5]})
    rule = numeric_row_rule("Remove rows where occupants is greater than rooms plus 1", frame)
    assert rule["expression"] == "df[df['occupants'] <= df['rooms'] + 1]"
    assert numeric_row_rule("Remove rows where occupants is greater than rooms plus 1", frame.astype(str)) is None
    assert numeric_row_rule("Remove rows where occupants is greater than rooms plus 1", frame.replace(2, float('nan'))) is None
    assert numeric_row_rule("Count rows where occupants is greater than rooms plus 1", frame) is None


def test_expression_column_assignment_keeps_its_target():
    proposal = {"kind": "expression", "expression": "df['bath'] + 1", "target_column": "bath_plus_one"}
    assert to_expression_code(proposal) == "df['bath'] + 1"
