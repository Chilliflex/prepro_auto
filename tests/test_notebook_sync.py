"""
Notebook <-> workbench synchronisation.

One dataset, two views: the notebook that called prepro_auto.launch(df) and the
browser tab it opened. These tests pin down the contract that keeps them from
drifting apart:

  * work done in the UI is visible to session.current() as soon as it is executed
  * work pushed from the notebook is visible to the UI, which learns about it
    through the revision token on /state
  * every cleaning stage analyses the CURRENT data, not the raw upload it was
    first profiled from
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.notebook import Session, register_dataframe
import prepro_auto

client = TestClient(app)
API = "/api/v1"


def test_connect_existing_ui_job_keeps_latest_shape_and_history(monkeypatch):
    import io
    import json
    import urllib.request
    job_id, _ = _launched_session()
    edited = client.post(f"{API}/datasets/{job_id}/transform/preset", json={
        "operation": "drop_columns", "params": {"columns": ["b"]}})
    assert edited.status_code == 200
    class Reply(io.BytesIO):
        pass
    def local_state(url, **kwargs):
        return Reply(json.dumps(client.get(url.split(':8765')[1]).json()).encode())
    monkeypatch.setattr(urllib.request, "urlopen", local_state)
    session = prepro_auto.connect(f"http://127.0.0.1:8765/workbench?job={job_id}")
    assert session.job_id == job_id
    assert session.current().shape == (10, 2)
    assert session.version == 1
    session.update(session.current().drop(columns="c"))
    assert client.get(f"{API}/datasets/{job_id}/view").json()["column_count"] == 1
    assert session.version == 2


def test_connect_rejects_an_unrelated_server_and_invalid_urls(monkeypatch):
    import io
    import urllib.request
    jid, _ = _launched_session()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b'{"revision":"another-job"}'))
    with pytest.raises(RuntimeError, match="different dataset revision"):
        prepro_auto.connect(f"http://localhost:8765/workbench?job={jid}")
    for url in ("https://example.com/workbench?job=" + jid, "http://localhost:8765/workbench", "http://localhost:8765/workbench?job=bad"):
        with pytest.raises(ValueError):
            prepro_auto.connect(url)


def test_connect_restarts_a_stopped_notebook_server_without_resetting_job(monkeypatch):
    import io
    import json
    import urllib.request
    from urllib.error import URLError
    from app import notebook
    jid, original = _launched_session()
    original.update(original.current().drop(columns="c"))
    attempts = []
    def read_state(url, **kwargs):
        attempts.append(url)
        if len(attempts) == 1:
            raise URLError(ConnectionRefusedError('kernel server stopped'))
        return io.BytesIO(json.dumps(client.get(f"{API}/datasets/{jid}/state").json()).encode())
    monkeypatch.setattr(urllib.request, 'urlopen', read_state)
    monkeypatch.setattr(notebook, 'ensure_server', lambda port: 8766)
    resumed = prepro_auto.connect(original.url)
    assert resumed.job_id == jid and resumed.port == 8766
    assert resumed.version == 1 and resumed.current().shape == (10, 2)
    assert ':8766/' in attempts[1]


def test_old_notebook_frame_cannot_overwrite_a_new_ui_commit():
    jid, session = _launched_session()
    stale = session.current()
    response = client.post(f"{API}/datasets/{jid}/transform/preset", json={
        "operation": "drop_columns", "params": {"columns": ["b"]}})
    assert response.status_code == 200
    with pytest.raises(ValueError, match="older version"):
        session.update(stale.drop(columns="c"))
    assert session.current().shape == (10, 2)
    fresh = session.current().drop(columns="c")
    session.update(fresh)
    fresh['another'] = 7
    session.update(fresh)  # two notebook writes without an intervening UI change
    assert session.current().shape == (10, 2)


def _frame():
    return pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, np.nan],
        "b": list("xyxzyxyzxy"),
        "c": range(10, 110, 10),
    })


def _launched_session():
    """A job registered exactly as prepro_auto.launch(df) would, plus its Session."""
    job_id = register_dataframe(_frame())
    return job_id, Session(job_id, 8765)


def _clean_in_the_ui(job_id, stage="missing_values"):
    """Drive the same calls the workbench makes: analyse, approve, execute."""
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/{stage}")
    for card in client.get(f"{API}/datasets/{job_id}/decisions?stage={stage}").json():
        if card["status"] == "pending":
            client.post(f"{API}/decisions/{card['id']}/approve", json={})
    return client.post(f"{API}/datasets/{job_id}/stages/{stage}/execute").json()


# ── the revision token ─────────────────────────────────────
def test_state_reports_a_revision_that_only_moves_with_the_data():
    job_id, session = _launched_session()

    first = client.get(f"{API}/datasets/{job_id}/state").json()
    assert first["revision"]
    assert first["active_version"] == 0

    # Profiling and approving decisions change no data, so the tab has nothing
    # to re-render and the token must hold still.
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    for card in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
        if card["status"] == "pending":
            client.post(f"{API}/decisions/{card['id']}/approve", json={})
    assert client.get(f"{API}/datasets/{job_id}/state").json()["revision"] == first["revision"]

    client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    after = client.get(f"{API}/datasets/{job_id}/state").json()
    assert after["revision"] != first["revision"]
    assert after["active_version"] == 1
    assert session.version == 1


def test_undo_and_redo_move_the_revision():
    job_id, _ = _launched_session()
    _clean_in_the_ui(job_id)

    cleaned = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
    client.post(f"{API}/datasets/{job_id}/undo")
    undone = client.get(f"{API}/datasets/{job_id}/state").json()["revision"]
    assert undone != cleaned

    client.post(f"{API}/datasets/{job_id}/redo")
    assert client.get(f"{API}/datasets/{job_id}/state").json()["revision"] == cleaned


def test_view_and_history_expose_the_same_revision():
    job_id, _ = _launched_session()
    _clean_in_the_ui(job_id)
    state = client.get(f"{API}/datasets/{job_id}/state").json()
    view = client.get(f"{API}/datasets/{job_id}/view?rows=3").json()
    history = client.get(f"{API}/datasets/{job_id}/history").json()
    assert view["revision"] == history["revision"] == state["revision"]


# ── website -> notebook ────────────────────────────────────
def test_notebook_current_returns_what_the_ui_executed():
    job_id, session = _launched_session()
    assert int(session.current().isna().sum().sum()) == 3      # the raw NaNs

    _clean_in_the_ui(job_id)

    pulled = session.current()
    assert int(pulled.isna().sum().sum()) == 0
    assert session.version == 1


def test_approved_but_unexecuted_decisions_are_reported_not_silently_dropped():
    """The classic 'I cleaned it but the notebook says otherwise' case."""
    job_id, session = _launched_session()
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    for card in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
        if card["status"] == "pending":
            client.post(f"{API}/decisions/{card['id']}/approve", json={})

    # Nothing was executed, so the data genuinely has not changed...
    assert int(session.current().isna().sum().sum()) == 3
    # ...and the session says so rather than letting the user assume otherwise.
    assert session.state()["awaiting_execution"].get("missing_values")

    client.post(f"{API}/datasets/{job_id}/stages/missing_values/execute")
    assert session.state()["awaiting_execution"] == {}


# ── notebook -> website ────────────────────────────────────
class TestSnapshotVersusLiveView:
    """
    The distinction people trip over: `df = session.current()` hands back an
    ordinary DataFrame. Nothing that happens in the browser afterwards can reach
    into that variable — so `df.head()` shows what it showed when you assigned
    it. `session.df` re-reads on every access for when you want the live one.
    """

    def test_an_assigned_frame_is_a_snapshot(self):
        job_id, session = _launched_session()
        snapshot = session.current()
        before = int(snapshot.isna().sum().sum())
        assert before > 0

        _clean_in_the_ui(job_id)

        # the variable is unchanged — this is Python, not a bug
        assert int(snapshot.isna().sum().sum()) == before
        # and a fresh call sees the cleaning
        assert int(session.current().isna().sum().sum()) == 0

    def test_session_df_is_always_live(self):
        job_id, session = _launched_session()
        assert int(session.df.isna().sum().sum()) > 0
        _clean_in_the_ui(job_id)
        assert int(session.df.isna().sum().sum()) == 0

    def test_session_df_follows_column_changes(self):
        job_id, session = _launched_session()
        assert "derived" not in session.df.columns
        client.post(f"{API}/datasets/{job_id}/transform/preset",
                    json={"operation": "create_column",
                          "params": {"new_name": "derived", "value": 1}})
        assert "derived" in session.df.columns
        assert session.df.shape[1] == 4

    def test_session_df_does_not_nag_on_every_access(self, capsys):
        """It is read in a loop; the pending-decisions warning would be noise."""
        job_id, session = _launched_session()
        client.post(f"{API}/datasets/{job_id}/profile")
        client.post(f"{API}/datasets/{job_id}/stages/missing_values")
        for card in client.get(f"{API}/datasets/{job_id}/decisions?stage=missing_values").json():
            if card["status"] == "pending":
                client.post(f"{API}/decisions/{card['id']}/approve", json={})
        capsys.readouterr()
        _ = session.df.shape
        assert capsys.readouterr().out == ""
        # current() still warns, because that is where the user expects the answer
        _ = session.current()
        assert "have not been executed" in capsys.readouterr().out


def test_notebook_push_is_immediately_visible_to_the_ui():
    job_id, session = _launched_session()
    _clean_in_the_ui(job_id)
    before = client.get(f"{API}/datasets/{job_id}/state").json()

    pushed = session.current()
    pushed["amount_per_item"] = pushed["c"] * 2
    session.update(pushed)

    after = client.get(f"{API}/datasets/{job_id}/state").json()
    assert after["revision"] != before["revision"]

    view = client.get(f"{API}/datasets/{job_id}/view?rows=3").json()
    assert "amount_per_item" in [c["name"] for c in view["columns"]]
    assert view["column_count"] == 4


def test_notebook_push_clears_decisions_computed_against_the_old_data():
    job_id, session = _launched_session()
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")
    assert client.get(f"{API}/datasets/{job_id}/decisions").json()

    session.update(session.current().drop(columns=["a"]))

    # Cards were about a column that no longer exists; applying them would be
    # reasoning about a dataset that is gone.
    assert client.get(f"{API}/datasets/{job_id}/decisions").json() == []
    assert client.get(f"{API}/datasets/{job_id}/state").json()["decisions"]["pending"] == 0


def test_notebook_push_keeps_its_cards_when_reanalyze_is_off():
    job_id, session = _launched_session()
    client.post(f"{API}/datasets/{job_id}/profile")
    client.post(f"{API}/datasets/{job_id}/stages/missing_values")

    session.update(session.current(), reanalyze=False)

    assert client.get(f"{API}/datasets/{job_id}/decisions").json()


# ── the stage profile follows the data ─────────────────────
def test_stage_reanalysis_reflects_the_cleaned_data_not_the_raw_profile():
    job_id, _ = _launched_session()
    first = _clean_in_the_ui(job_id)
    assert first["applied"] >= 1

    # Re-running the stage on the cleaned snapshot must find nothing left to do.
    again = client.post(f"{API}/datasets/{job_id}/stages/missing_values").json()
    assert again["cards_created"] == 0


def test_stages_see_columns_the_notebook_added():
    job_id, session = _launched_session()
    client.post(f"{API}/datasets/{job_id}/profile")

    pushed = session.current()
    pushed["late_arrival"] = [np.nan, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    session.update(pushed)

    run = client.post(f"{API}/datasets/{job_id}/stages/missing_values").json()
    flagged = {c["column_name"] for c in run["cards"]}
    assert "late_arrival" in flagged

    profile = client.get(f"{API}/datasets/{job_id}/profile").json()
    assert "late_arrival" in [c["name"] for c in profile["columns"]]


def test_raw_quality_baseline_survives_a_stage_reprofile():
    """
    The View section shows "quality improved by N" against the RAW score, so a
    mid-pipeline re-profile must not overwrite that baseline with a later one.
    """
    job_id, _ = _launched_session()
    client.post(f"{API}/datasets/{job_id}/profile")
    raw_quality = client.get(f"{API}/datasets/{job_id}/profile").json()["quality_score"]

    _clean_in_the_ui(job_id)
    view = client.get(f"{API}/datasets/{job_id}/view?rows=3").json()

    assert view["baseline_quality"] == raw_quality
    assert view["quality_score"] >= raw_quality
    assert view["improved"] is True
