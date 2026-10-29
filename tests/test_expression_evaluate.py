"""
Expression read-only evaluate (+ the inspect → preview → approve flow).

Evaluate answers a data question — scalar, mask true-count, series stats,
frame shape + sample — in the SAME sandbox apply uses, and never touches the
dataset. Applying happens only through the existing preview/apply pair.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

N = 200
BOTH_ZERO = None


@pytest.fixture(scope="module")
def jid():
    global BOTH_ZERO
    r7 = np.random.default_rng(7)
    a = r7.integers(0, 5, N).astype(float)
    b = r7.integers(0, 5, N).astype(float)
    BOTH_ZERO = int(((a == 0) & (b == 0)).sum())
    df = pd.DataFrame({"a": a, "b": b, "v": r7.normal(0, 1, N).round(3),
                       "name": [f"r{i}" for i in range(N)]})
    r = client.post("/api/v1/datasets/upload",
                    files={"file": ("e.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
    j = r.json()["job_id"]
    client.post(f"/api/v1/datasets/{j}/profile")
    return j


def ev(jid_, expression):
    return client.post(f"/api/v1/datasets/{jid_}/transform/expression/evaluate",
                       json={"expression": expression})


class TestEvaluate:
    def test_scalar_answer(self, jid):
        r = ev(jid, '((df["a"]==0) & (df["b"]==0)).sum()')
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["kind"] == "scalar"
        assert out["value"] == BOTH_ZERO
        assert "not touched" in out["note"]

    def test_boolean_mask_reports_true_count(self, jid):
        out = ev(jid, '(df["a"]==0) & (df["b"]==0)').json()
        assert out["kind"] == "series"
        assert out["n_true"] == BOTH_ZERO
        assert out["true_share"] == pytest.approx(BOTH_ZERO / N)
        assert "Preview change" in out["apply_hint"]

    def test_numeric_series_stats(self, jid):
        out = ev(jid, 'df["v"] * 2').json()
        assert out["kind"] == "series" and out["length"] == N
        assert set(out["stats"]) == {"sum", "mean", "min", "max"}
        assert len(out["head"]) == 10

    def test_string_series(self, jid):
        out = ev(jid, 'df["name"].str.upper()').json()
        assert out["kind"] == "series" and "stats" not in out
        assert out["head"][0] == "R0"

    def test_dataframe_answer_never_touches_data(self, jid):
        out = ev(jid, 'df[~((df["a"]==0) & (df["b"]==0))]').json()
        assert out["kind"] == "dataframe"
        assert out["shape"][0] == N - BOTH_ZERO
        assert "REPLACE" in out["apply_hint"]
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert v["row_count"] == N                      # untouched

    def test_no_transformation_logged(self, jid):
        logs = client.get(f"/api/v1/datasets/{jid}/transformations").json()
        assert not any(l["action"] == "expression" for l in (logs or []))

    def test_sandbox_enforced(self, jid):
        assert ev(jid, '__import__("os").getcwd()').status_code == 422
        assert ev(jid, 'df.to_csv("x.csv")').status_code == 422

    def test_broken_expression_is_422(self, jid):
        r = ev(jid, 'df["nope"] + 1')
        assert r.status_code == 422
        # A missing column now names what exists instead of echoing KeyError.
        assert 'No column named "nope"' in r.json()["detail"]

    def test_non_column_error_still_explains_itself(self, jid):
        r = ev(jid, 'df["a"].str.upper()')      # .str on a float column
        assert r.status_code == 422
        assert "failed" in r.json()["detail"].lower()


class TestForgivingInput:
    """Real inputs from the workbench: notebook-style `df = ...`, and column
    names typed with a typo or the wrong case."""

    def test_df_assignment_prefix_accepted_and_disclosed(self, jid):
        expr = 'df = df[~((df["a"]==0) & (df["b"]==0))]'
        out = ev(jid, expr).json()
        assert out["kind"] == "dataframe"
        assert out["shape"][0] == N - BOTH_ZERO
        assert "leading `df = ` was dropped" in out["note"]

    def test_df_assignment_works_through_preview_and_apply(self, jid):
        expr = 'df = df[~((df["a"]==0) & (df["b"]==0))]'
        p = client.post(f"/api/v1/datasets/{jid}/transform/expression/preview",
                        json={"expression": expr}).json()
        assert p["rows_delta"] == -BOTH_ZERO
        r = client.post(f"/api/v1/datasets/{jid}/transform/expression",
                        json={"expression": expr})
        assert r.status_code == 200, r.text
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert v["row_count"] == N - BOTH_ZERO
        client.post(f"/api/v1/datasets/{jid}/undo")

    def test_preview_discloses_the_rewrite_it_ran(self, jid):
        """The preview is the screen that carries the approve button, so a
        rewritten expression has to be visible there. Approving something the
        server quietly altered is not approval."""
        p = client.post(f"/api/v1/datasets/{jid}/transform/expression/preview",
                        json={"expression": 'df = df[df["a"] > 0]'}).json()
        assert "leading `df = ` was dropped" in (p.get("rewritten") or "")

    def test_preview_claims_no_rewrite_when_there_was_none(self, jid):
        p = client.post(f"/api/v1/datasets/{jid}/transform/expression/preview",
                        json={"expression": 'df[df["a"] > 0]'}).json()
        assert p.get("rewritten") is None

    def test_column_typo_suggests_the_real_name(self, jid):
        r = ev(jid, 'df["a)"].sum()')          # stray paren, as typed in the UI
        assert r.status_code == 422
        d = r.json()["detail"]
        assert 'No column named "a)"' in d and '"a"' in d
        assert "case- and space-sensitive" in d

    def test_unknown_column_lists_what_exists(self, jid):
        d = ev(jid, 'df["totally_unrelated"].sum()').json()["detail"]
        assert "Columns in this dataset:" in d and '"name"' in d

    def test_column_assignment_still_guided_to_the_target_box(self, jid):
        d = ev(jid, 'df["x"] = df["a"] * 2').json()["detail"]
        assert "Assign result to column" in d


class TestInspectThenApprove:
    def test_full_workflow(self, jid):
        """Count the matching rows, preview the drop, apply only then."""
        n_match = ev(jid, '((df["a"]==0) & (df["b"]==0)).sum()').json()["value"]
        expr = 'df[~((df["a"]==0) & (df["b"]==0))]'
        p = client.post(f"/api/v1/datasets/{jid}/transform/expression/preview",
                        json={"expression": expr}).json()
        assert p["rows_delta"] == -n_match
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert v["row_count"] == N                      # preview touched nothing
        r = client.post(f"/api/v1/datasets/{jid}/transform/expression",
                        json={"expression": expr})
        assert r.status_code == 200
        v = client.get(f"/api/v1/datasets/{jid}/view").json()
        assert v["row_count"] == N - n_match            # applied after approval
        client.post(f"/api/v1/datasets/{jid}/undo")     # leave the fixture clean
