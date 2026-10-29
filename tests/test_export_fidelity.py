"""
The exported pipeline must reproduce what the workbench actually did.

A generated script that runs cleanly but produces a different dataset than the
tool it came from is worse than one that fails, so these tests execute the
generated code against the raw input and compare it to the live session — the
only check that actually proves reproducibility.
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.notebook import register_dataframe, Session

client = TestClient(app)
API = "/api/v1"


def _raw():
    return pd.DataFrame({
        "age": [20.0, None, 30.0, 40.0] * 15,
        "price": [10.0, 20.0, 30.0, 40.0] * 15,
        "city": ["ny", "sf", "ny", "la"] * 15,
        "junk": ["x"] * 60,
    })


def _job(df=None):
    job_id = register_dataframe(df if df is not None else _raw())
    client.post(f"{API}/datasets/{job_id}/profile")
    return job_id


def _clean_missing(job_id):
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    for card in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
        if card["status"] == "pending":
            client.post(f"{API}/decisions/{card['id']}/approve", json={})
    client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")


def _preset(job_id, operation, params):
    r = client.post(f"{API}/datasets/{job_id}/transform/preset",
                    json={"operation": operation, "params": params})
    assert r.status_code == 200, r.text
    return r


def _pipeline(job_id):
    r = client.get(f"{API}/datasets/{job_id}/export/pipeline")
    assert r.status_code == 200, r.text
    return r.text


def _exec(code):
    ns = {}
    exec(compile(code, "pipeline.py", "exec"), ns)
    return ns


def _run_body(code):
    return code[code.index("def run(df)"):code.index('if __name__')]


class TestGeneratedScriptIsValidPython:
    def test_column_less_steps_do_not_emit_json_null(self):
        """
        STEPS used to be written with json.dumps, so `null`/`true` landed in a
        .py file. Any job with a column-less step — a batch transform, a
        drop_columns, a notebook edit — produced a script that died on import.
        """
        job_id = _job()
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        code = _pipeline(job_id)
        assert "null" not in code.split("def run(df)")[0].replace("nullable", "")
        _exec(code)          # must import cleanly

    def test_batch_transform_script_imports(self):
        job_id = _job()
        r = client.post(f"{API}/datasets/{job_id}/transform/batch", json={"steps": [
            {"operation": "drop_columns", "params": {"columns": ["junk"]}},
            {"operation": "rename_column", "params": {"column": "city", "new_name": "loc"}},
        ]})
        assert r.status_code == 200, r.text
        _exec(_pipeline(job_id))


class TestTransformsAreActuallyReplayed:
    """Transform-section work used to be written into STEPS and then silently
    ignored at run time, so the script quietly returned a different dataset."""

    def test_preset_transform_is_reproduced(self):
        raw = _raw()
        job_id = _job(raw)
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        _preset(job_id, "rename_column", {"column": "city", "new_name": "location"})

        out = _exec(_pipeline(job_id))["run"](raw.copy())
        live = Session(job_id, 0).current()
        assert sorted(out.columns) == sorted(live.columns)
        assert "junk" not in out.columns and "location" in out.columns

    def test_expression_is_reproduced(self):
        raw = _raw()
        job_id = _job(raw)
        r = client.post(f"{API}/datasets/{job_id}/transform/expression",
                        json={"expression": 'df["price"] * 2', "target_column": "double"})
        assert r.status_code == 200, r.text

        out = _exec(_pipeline(job_id))["run"](raw.copy())
        assert "double" in out.columns
        assert out["double"].tolist() == (raw["price"] * 2).tolist()

    def test_full_clean_plus_transform_matches_the_workbench(self):
        raw = _raw()
        job_id = _job(raw)
        _clean_missing(job_id)
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        _preset(job_id, "rename_column", {"column": "city", "new_name": "location"})

        out = _exec(_pipeline(job_id))["run"](raw.copy())
        live = Session(job_id, 0).current()
        assert sorted(out.columns) == sorted(live.columns)
        assert len(out) == len(live)
        assert int(out["age"].isna().sum()) == int(live["age"].isna().sum()) == 0


class TestUndoneStepsAreNotExported:
    def test_an_undone_transform_is_left_out(self):
        raw = _raw()
        job_id = _job(raw)
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        _preset(job_id, "drop_columns", {"columns": ["price"]})
        client.post(f"{API}/datasets/{job_id}/undo")

        body = _run_body(_pipeline(job_id))
        assert "'price'" not in body, body
        out = _exec(_pipeline(job_id))["run"](raw.copy())
        assert "price" in out.columns          # the undo really is respected
        assert "junk" not in out.columns       # the surviving step still applies

    def test_redo_restores_the_step_in_the_export(self):
        raw = _raw()
        job_id = _job(raw)
        _preset(job_id, "drop_columns", {"columns": ["price"]})
        client.post(f"{API}/datasets/{job_id}/undo")
        assert "price" in _exec(_pipeline(job_id))["run"](raw.copy()).columns
        client.post(f"{API}/datasets/{job_id}/redo")
        assert "price" not in _exec(_pipeline(job_id))["run"](raw.copy()).columns

    def test_a_new_change_after_undo_discards_the_abandoned_branch(self):
        raw = _raw()
        job_id = _job(raw)
        _preset(job_id, "drop_columns", {"columns": ["price"]})   # v1, later undone
        client.post(f"{API}/datasets/{job_id}/undo")
        _preset(job_id, "drop_columns", {"columns": ["junk"]})    # forks a new v1

        out = _exec(_pipeline(job_id))["run"](raw.copy())
        assert "price" in out.columns and "junk" not in out.columns
        # the abandoned branch's audit row is gone with its snapshot
        actions = [(l["stage_name"], l["params"]) for l in
                   client.get(f"{API}/datasets/{job_id}/transformations").json()]
        assert not any("price" in str(p) for _, p in actions), actions


class TestNotebookEditsAreRecordedAndMarked:
    """An arbitrary notebook edit cannot be replayed from a recipe. Silently
    omitting it made the script produce a different dataset; the export now
    marks the gap at the exact point in the sequence."""

    def test_notebook_edit_is_written_to_the_audit_trail(self):
        job_id = _job()
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)

        logs = client.get(f"{API}/datasets/{job_id}/transformations").json()
        edits = [l for l in logs if l["action"] == "notebook_edit"]
        assert len(edits) == 1
        assert edits[0]["after_stats"]["added_columns"] == ["derived"]
        assert edits[0]["after_stats"]["reproducible"] is False

    def test_pipeline_marks_the_gap_instead_of_skipping_it(self):
        raw = _raw()
        job_id = _job(raw)
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)

        code = _pipeline(job_id)
        assert "MANUAL NOTEBOOK EDIT" in code
        assert "derived" in code                       # says WHAT was missed
        ns = _exec(code)
        assert ns["MANUAL_EDIT_STEPS"] == 1
        ns["run"](raw.copy())                          # warns, does not crash

    def test_strict_mode_refuses_an_incomplete_pipeline(self):
        raw = _raw()
        job_id = _job(raw)
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)

        ns = _exec(_pipeline(job_id))
        ns["STRICT_MANUAL_GAPS"] = True
        with pytest.raises(RuntimeError, match="MANUAL NOTEBOOK EDIT"):
            ns["run"](raw.copy())

    def test_sequence_is_preserved_around_a_notebook_edit(self):
        """Work done AFTER a notebook push must appear after it, not before."""
        raw = _raw()
        job_id = _job(raw)
        _clean_missing(job_id)
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)
        _preset(job_id, "rename_column", {"column": "city", "new_name": "location"})

        body = _run_body(_pipeline(job_id))
        order = [l.strip() for l in body.splitlines() if l.strip().startswith("# ---- step")]
        assert len(order) == 4
        assert "impute" in order[0]
        assert "drop_columns" in order[1]
        assert "MANUAL NOTEBOOK EDIT" in order[2]
        assert "rename_column" in order[3]
        # and the rename really is applied after the gap
        out = _exec(_pipeline(job_id))["run"](raw.copy())
        assert "location" in out.columns and "city" not in out.columns


class TestAuditReportFollowsTheSameHistory:
    def test_audit_excludes_undone_steps_and_includes_notebook_edits(self):
        job_id = _job()
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        client.post(f"{API}/datasets/{job_id}/undo")

        r = client.get(f"{API}/datasets/{job_id}/export/audit")
        assert r.status_code == 200
        body = r.content.decode("utf-8", errors="replace")
        if r.headers.get("content-type", "").startswith("text/plain"):
            assert "notebook_edit" in body
            assert "drop_columns" not in body


class TestScriptStatesItsOwnCompleteness:
    def test_says_complete_when_it_is(self):
        job_id = _job()
        _preset(job_id, "drop_columns", {"columns": ["junk"]})
        code = _pipeline(job_id)
        assert "COMPLETE: every step" in code
        assert "INCOMPLETE" not in code

    def test_says_incomplete_when_a_step_cannot_be_replayed(self):
        job_id = _job()
        session = Session(job_id, 0)
        cur = session.current()
        cur["derived"] = cur["price"] * 2
        session.update(cur)
        code = _pipeline(job_id)
        assert "INCOMPLETE: 1 step(s)" in code


class TestExportHasNoHardcodedDatasetAssumptions:
    def test_original_columns_come_from_the_raw_upload(self):
        raw = pd.DataFrame({"alpha": [1.0, 2.0] * 30, "beta": ["p", "q"] * 30})
        job_id = _job(raw)
        _preset(job_id, "drop_columns", {"columns": ["beta"]})
        ns = _exec(_pipeline(job_id))
        # the guard describes the INPUT the script expects, not the cleaned output
        assert sorted(ns["ORIGINAL_COLUMNS"]) == ["alpha", "beta"]

    def test_works_on_a_dataset_with_unusual_column_names(self):
        raw = pd.DataFrame({
            "col with space": [1.0, 2.0] * 30,
            "col-with-dash": ["a", "b"] * 30,
            "Ünïcode": [3.0, 4.0] * 30,
        })
        job_id = _job(raw)
        _preset(job_id, "rename_column",
                {"column": "col with space", "new_name": "renamed"})
        out = _exec(_pipeline(job_id))["run"](raw.copy())
        assert "renamed" in out.columns and "Ünïcode" in out.columns
