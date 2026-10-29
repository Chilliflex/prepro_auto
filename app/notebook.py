"""
Notebook bridge: use PrePro Auto directly from a Jupyter notebook with NO file upload.

    import pandas as pd, prepro_auto
    df = pd.read_csv("data.csv")
    session = prepro_auto.launch(df)        # starts the local workbench, no upload
    # -> click the printed http://localhost:.../workbench?job=... link
    df = session.current()             # pull the current (UI-edited) dataframe back
    session.update(df)                 # push a notebook-edited dataframe to the UI
    session.status()                   # which version is live, what is still open

How it works
------------
The DataFrame already lives in the notebook's RAM. We register it as a normal
PrePro Auto job by serialising it to Parquet bytes IN MEMORY and handing those bytes
to the same storage + job machinery the upload endpoint uses — so there is no
network upload and no file picker, yet every downstream feature (profile, clean,
transform, undo/redo, export) works identically because it is the same engine.

A FastAPI server is started once on a background thread inside the notebook's
own process, so the server and the notebook share memory and stay consistent.

Staying in sync
---------------
There is ONE dataset and two views of it, so neither side may cache its own
copy. Both read through the versioning service every time, which means:

  * `current()` opens a fresh DB session and returns the ACTIVE version, so it
    picks up whatever the browser executed a moment ago.
  * `update()` commits a new version, re-profiles against it, and drops the
    decision cards that described the frame it replaced. The open browser tab
    polls `/state` for a revision token, sees it move, and rebuilds whatever
    section is on screen.

Only EXECUTED work is in the data. Decisions approved in the UI whose stage has
not been executed are still in the air, so `current()` and `status()` say so
rather than quietly handing back a dataframe that looks untouched.
"""

from __future__ import annotations

import io
import socket
import threading
import time
import uuid

# These imports are deferred inside functions where heavy deps are needed so
# that importing this module never fails in a minimal environment.


def _free_port(preferred: int = 8721) -> int:
    """Return an open localhost port, trying a preferred one first."""
    for port in (preferred, 0):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", port))
            chosen = s.getsockname()[1]
            s.close()
            return chosen
        except OSError:
            continue
    return preferred


def register_dataframe(df, *, filename: str = "notebook_dataframe",
                       domain: str = "general",
                       dataset_type: str = "tabular") -> str:
    """
    Register an in-memory DataFrame as a PrePro Auto job WITHOUT an HTTP upload.
    Returns the new job_id. Reuses the exact storage + model the upload path uses.
    """
    dataset_type = (dataset_type or "tabular").lower()
    if dataset_type not in ("tabular", "time_series"):
        raise ValueError(
            f"Invalid dataset_type '{dataset_type}'. Use 'tabular' or 'time_series'."
        )
    import pandas as pd  # noqa: F401  (ensures pandas present)
    from app.services.storage import storage
    from app.models.job import PipelineJob, JobStatus, Domain
    from app.db.session import get_db, init_db

    init_db()  # safe if already initialised

    # Serialise the dataframe to CSV bytes in memory (dependency-free; the
    # file_reader handles CSV robustly). No file on disk until storage decides.
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    data = buf.getvalue()

    job_id = str(uuid.uuid4())
    storage_key = f"raw/{job_id}.csv"
    storage.save_bytes(storage_key, data)

    dom = Domain.FINANCE if str(domain).lower() == "finance" else Domain.GENERAL

    # Use a short-lived DB session from the same factory the app uses.
    db_gen = get_db()
    db = next(db_gen)
    try:
        job = PipelineJob(
            id=job_id,
            original_filename=f"{filename}.csv",
            file_extension="csv",
            storage_key=storage_key,
            file_size_bytes=len(data),
            status=JobStatus.UPLOADED,
            domain=dom,
            dataset_type=dataset_type,
        )
        db.add(job)
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass
    return job_id


_SERVER_STATE = {"thread": None, "port": None, "started": False}


def _start_server_background(port: int) -> None:
    """Run uvicorn in a daemon thread so the notebook stays interactive."""
    import uvicorn
    from app.main import app

    # Jupyter/IPython already run an asyncio event loop in the main thread.
    # nest_asyncio lets a nested loop run without the "event loop is already
    # running" error. It is harmless outside Jupyter.
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except Exception:  # noqa: BLE001 - optional; plain Python scripts don't need it
        pass

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    def _run():
        # Each thread needs its own event loop.
        import asyncio
        asyncio.set_event_loop(asyncio.new_event_loop())
        server.run()

    t = threading.Thread(target=_run, daemon=True, name="prepro_auto-server")
    t.start()
    _SERVER_STATE.update(thread=t, port=port, started=True)
    # Give uvicorn a moment to bind the port.
    time.sleep(1.5)


def ensure_server(port: int | None = None) -> int:
    """Start the local server once; return the port it is listening on."""
    thread = _SERVER_STATE["thread"]
    if _SERVER_STATE["started"] and _SERVER_STATE["port"] and thread and thread.is_alive():
        return _SERVER_STATE["port"]
    chosen = _free_port(port or 8721)
    _start_server_background(chosen)
    return chosen


def _utc_naive(dt):
    """
    Normalise a timestamp for comparison.

    SQLite hands back naive datetimes for DateTime(timezone=True) columns while
    Postgres keeps them aware, so timestamps read from the DB cannot be compared
    directly across backends without this.
    """
    from datetime import timezone as _tz
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt                      # already naive UTC (SQLite)
    return dt.astimezone(_tz.utc).replace(tzinfo=None)


def _describe_edit(before, after) -> dict:
    """
    What a notebook push actually changed, in terms an exported pipeline can
    print: shape, columns added/removed, and dtype changes. This is a
    description, not a recipe — arbitrary notebook code cannot be replayed —
    which is exactly why it has to be recorded explicitly.
    """
    before_cols = {str(c): str(before[c].dtype) for c in before.columns}
    after_cols = {str(c): str(after[c].dtype) for c in after.columns}
    return {
        "before_shape": [int(before.shape[0]), int(before.shape[1])],
        "after_shape": [int(after.shape[0]), int(after.shape[1])],
        "rows_delta": int(after.shape[0]) - int(before.shape[0]),
        "added_columns": [c for c in after_cols if c not in before_cols],
        "removed_columns": [c for c in before_cols if c not in after_cols],
        "dtype_changes": {
            c: {"before": before_cols[c], "after": after_cols[c]}
            for c in after_cols
            if c in before_cols and before_cols[c] != after_cols[c]
        },
        "reproducible": False,
    }


def _stages_awaiting_execution(job_id: str, job, db) -> dict[str, int]:
    """
    Stages whose decisions are settled but not yet applied to the data.

    A decision only reaches the dataset when its stage is EXECUTED — that is
    what writes a snapshot. So a stage still has work in the air when its newest
    settled card is newer than the newest snapshot that stage produced within
    the active history. This is what separates "the UI genuinely has nothing
    new" from "the UI has work the notebook cannot see yet".
    """
    from app.models.decision import DecisionCard, DecisionStatus
    from app.models.snapshot import PipelineSnapshot
    from sqlalchemy import select

    active = job.active_version or 0
    # Snapshots after the active version were undone, so they do not count.
    snaps = db.scalars(
        select(PipelineSnapshot).where(
            PipelineSnapshot.job_id == job_id,
            PipelineSnapshot.version <= active,
        )
    ).all()
    executed_at: dict[str, object] = {}
    for s in snaps:
        when = _utc_naive(s.created_at)
        if when is not None and (s.stage_name not in executed_at or when > executed_at[s.stage_name]):
            executed_at[s.stage_name] = when

    settled = db.scalars(
        select(DecisionCard).where(
            DecisionCard.job_id == job_id,
            DecisionCard.status.in_((
                DecisionStatus.APPROVED,
                DecisionStatus.OVERRIDDEN,
                DecisionStatus.AUTO_APPROVED,
            )),
        )
    ).all()

    awaiting: dict[str, int] = {}
    for card in settled:
        decided = _utc_naive(card.resolved_at) or _utc_naive(card.created_at)
        applied = executed_at.get(card.stage_name)
        if applied is None or (decided is not None and decided > applied):
            awaiting[card.stage_name] = awaiting.get(card.stage_name, 0) + 1
    return awaiting


class _DbScope:
    """
    A short-lived DB session that always reads committed state.

    The workbench server runs on a background thread of this very process and
    commits through its own sessions, so anything the notebook reads must come
    from a fresh session with a clean identity map — otherwise the notebook can
    hand back a dataframe the browser has already moved past.
    """

    def __enter__(self):
        from app.db.session import get_db
        self._gen = get_db()
        self._db = next(self._gen)
        self._db.expire_all()   # never serve a previously-loaded, now-stale row
        return self._db

    def __exit__(self, *exc):
        try:
            next(self._gen)
        except StopIteration:
            pass
        return False


class Session:
    """
    A live, two-way link between the notebook and the locally-hosted workbench.

    Both sides read and write ONE dataset through the same versioning service,
    so `current()` always returns whatever the browser last committed, and
    `update()` is picked up by an open browser tab within a couple of seconds
    (the workbench polls `/state` for the revision token).

        session = prepro_auto.launch(df)
        df2 = session.current()      # pull whatever the UI has done so far
        session.update(df2)          # push notebook edits back to the UI
        session.status()             # what version is live, what's still pending
    """

    def __init__(self, job_id: str, port: int):
        self.job_id = job_id
        self.port = port
        self.base = f"http://127.0.0.1:{port}"

    @property
    def url(self) -> str:
        return f"{self.base}/workbench?job={self.job_id}"

    def _job(self, db):
        from app.models.job import PipelineJob
        job = db.get(PipelineJob, self.job_id)
        if job is None:
            raise RuntimeError(
                f"Session job {self.job_id[:8]} not found. If the kernel was "
                f"restarted, call prepro_auto.launch(df) again."
            )
        return job

    @property
    def version(self) -> int:
        """The active version number (0 = the raw data you launched with)."""
        with _DbScope() as db:
            return self._job(db).active_version or 0

    def farm(self, assets: list, *, name: str | None = None,
             grid_spacing_km: float | None = None) -> dict:
        """
        Store the per-asset farm layout (time-series jobs).

            session.farm([
                {"id": "T1", "latitude": 26.91, "longitude": 70.92,
                 "rated_kw": 2100, "hub_height_m": 120},
                {"id": "T2", "latitude": 26.93, "longitude": 70.95,
                 "rated_kw": 2100, "hub_height_m": 120},
            ])

        Returns the stored record incl. a computed summary (span km, how
        many weather-grid cells the assets cover at the stated spacing).
        """
        from app.services.weather_service import set_farm
        farm = {"assets": assets}
        if name:
            farm["name"] = name
        if grid_spacing_km:
            farm["grid_spacing_km"] = grid_spacing_km
        with _DbScope() as db:
            return set_farm(self._job(db), db, farm)

    def weather(self, start: str, end: str, *, source: str = "archive",
                variables: list | None = None, model: str | None = None,
                granularity: str = "minutely_15",
                utc_offset_hours: float | None = None,
                merge: bool = True) -> dict:
        """
        Fetch Open-Meteo weather for every farm asset and merge it into the
        dataset (versioned + audited; undo works).

            session.weather("2024-01-01", "2024-03-31")          # training data
            session.weather("2025-06-01", "2025-06-16", source="live")

        source="archive" (default) uses the HISTORICAL FORECAST archive —
        past forecasts, not reanalysis — so training inputs match what the
        live system will actually receive. Dates are YYYY-MM-DD. merge=False
        returns the weather frame in the report instead of writing it.
        """
        from app.services.weather_service import fetch_farm_weather, DEFAULT_MODEL
        with _DbScope() as db:
            return fetch_farm_weather(
                self._job(db), db, start=start, end=end, source=source,
                variables=variables, model=model or DEFAULT_MODEL,
                granularity=granularity, utc_offset_hours=utc_offset_hours,
                merge=merge)

    def issue_forecasts(self, run_ids: list) -> dict:
        """Issue one prediction per trained forecast run from the LATEST data
        row (issue_time = the data's own timestamp; re-issuing on unchanged
        data is an idempotent skip). Persistence is captured alongside."""
        from app.services.forecast_service import issue_forecasts
        with _DbScope() as db:
            return issue_forecasts(self.job_id, list(run_ids), db)

    def reconcile_forecasts(self) -> dict:
        """Fill actuals for stored forecasts whose target_time now exists in
        the data. Nothing is interpolated — unrealized targets stay open."""
        from app.services.forecast_service import reconcile_forecasts
        with _DbScope() as db:
            return reconcile_forecasts(self.job_id, db)

    def forecast_accuracy(self) -> dict:
        """Live skill per (run, horizon) from REALIZED actuals — including
        skill vs the persistence prediction captured at issue time."""
        from app.services.forecast_service import forecast_accuracy
        with _DbScope() as db:
            return forecast_accuracy(self.job_id, db)

    def schedule_forecasts(self, run_ids: list,
                           interval_minutes: float = 120.0) -> dict:
        """Start the in-process issue+reconcile loop (default every 2 h).
        Lives with the server process — production cadence belongs to OS
        cron hitting the issue endpoint; the status payload says so."""
        from app.services.forecast_service import start_schedule
        with _DbScope() as db:
            return start_schedule(self.job_id, list(run_ids),
                                  interval_minutes, db)

    def stop_forecast_schedule(self) -> dict:
        from app.services.forecast_service import stop_schedule
        return stop_schedule(self.job_id)

    # ── zero-shot forecasting (TimesFM) — the same service the tab calls ──
    def timesfm_status(self) -> dict:
        """Is TimesFM usable here: installed, device, cached weights, licence."""
        from app.services.foundation_forecast_service import model_status
        return model_status()

    def timesfm_check(self, target: str, horizon_steps: int = 96) -> dict:
        """Every readiness check, pass or fail with its number. Never loads
        the model. `ok` is True only when a run would start."""
        from app.services.foundation_forecast_service import readiness
        with _DbScope() as db:
            return readiness(self.job_id, db, target, int(horizon_steps))

    def timesfm(self, target: str, horizon_steps: int = 96) -> "TimesFMRun":
        """Forecast `target` `horizon_steps` ahead with TimesFM 2.5, zero-shot:
        nothing is fit, no split, no tuning. The most recent windows are held
        back and scored against persistence and seasonal-naive first. Runs
        inline (the first call loads the ~800 MB model) and returns when done.
        The dataset is never written; see .issue() and .export()."""
        from app.services.foundation_forecast_service import start_run
        with _DbScope() as db:
            out = start_run(self.job_id, db, target, int(horizon_steps),
                            background=False)
        if out.get("status") != "done":
            raise RuntimeError(f"TimesFM run {out.get('status')}: {out.get('error')}")
        return TimesFMRun(self, out)

    def timesfm_runs(self) -> list:
        """Runs on this job, newest first — started from here or from the tab."""
        from app.services.foundation_forecast_service import list_runs
        with _DbScope() as db:
            return list_runs(self.job_id, db)["runs"]

    def forecast_series(self, runs: list | None = None, join: str = "latest"):
        """Actual vs every issued prediction in the store on one time axis, as
        a DataFrame (columns: t, actual, persistence, one per run), plus the
        per-run errors on the SAME rows. join = 'latest' or 'lead:<steps>'."""
        import pandas as pd
        from app.services.forecast_service import forecast_series
        with _DbScope() as db:
            s = forecast_series(self.job_id, db, list(runs) if runs else None, join)
        frame = pd.DataFrame({"t": pd.to_datetime(s["t"]), "actual": s["actual"],
                              "persistence": s["persistence"]})
        for r in s["runs"]:
            frame[r["label"]] = r["predicted"]
        summary = {r["label"]: {"run_id": r["run_id"], "mae_common": r["mae_common"],
                                "rmse_common": r["rmse_common"], "mae_own": r["mae_own"],
                                "n_reconciled": r["n_reconciled"]} for r in s["runs"]}
        summary["persistence_mae_common"] = s["persistence_mae_common"]
        summary["n_common"] = s["n_common"]
        summary["note"] = s["note"]
        return frame, summary

    def forecast_series_html(self, path: str, runs: list | None = None,
                             join: str = "latest") -> str:
        """The comparison chart as ONE self-contained .html file (Plotly and
        the data embedded — opens offline in any browser). Returns the path."""
        from app.services.forecast_service import forecast_series_html
        with _DbScope() as db:
            data, _name = forecast_series_html(self.job_id, db,
                                               list(runs) if runs else None, join)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def contract(self, run_id: str) -> dict:
        """The model input contract of a trained run (see /ml/runs/{id}/contract)."""
        from app.services.ml_service import get_contract
        return get_contract(run_id)

    def prune_run(self, run_id: str, threshold: float, *,
                  apply: bool = False) -> dict:
        """Evidence-gated pruning: drop features below a normalised-importance
        threshold and re-run the champion's CV on the kept set (CV-only —
        the test set is not read). apply=True trains the pruned configuration
        as a NEW sealed run. Near-zero importance can mean redundant-with-a-
        twin, not useless — the CV comparison is the referee."""
        from app.services.ml_service import prune_features
        with _DbScope() as db:
            return prune_features(run_id, threshold, db, apply=apply)

    def save_template(self, spec: dict) -> dict:
        """Save a deliverable template (validated against the current data).

            session.save_template({
                "name": "sldc", "aggregation": "raw",
                "block_column": {"as": "block"},
                "columns": [
                    {"source": "avc_kw", "as": "avcmwh", "scale": 0.00025,
                     "scale_note": "kW mean over 15 min → MWh"},
                    {"source": "inj_kw", "as": "injmwh", "scale": 0.00025},
                    {"source": "forecast:latest", "as": "predicted_inj_mwh",
                     "scale": 0.00025},
                ]})

        Forecast-sourced columns are always marked PREDICTED in the manifest.
        """
        from app.services.template_service import save_template
        with _DbScope() as db:
            return save_template(self.job_id, spec, db)

    def templates(self) -> dict:
        """The job's saved deliverable templates."""
        from app.services.template_service import list_templates
        with _DbScope() as db:
            return list_templates(self.job_id, db)

    def template_presets(self) -> dict:
        """Starting-point specs generated from THIS job's columns."""
        from app.services.template_service import preset_templates
        with _DbScope() as db:
            return preset_templates(self.job_id, db)

    def render_template(self, name_or_spec, *, path: str | None = None):
        """Render a deliverable. Returns (frame, manifest); with `path`,
        also writes the CSV (manifest embedded as '#' comment lines —
        pandas reads it back with comment='#')."""
        from app.services.template_service import render_template
        with _DbScope() as db:
            out = render_template(self.job_id, name_or_spec, db)
        if path:
            with open(path, "wb") as f:
                f.write(out["csv_bytes"])
        return out["frame"], out["manifest"]

    def physics(self, domain: str, *, apply: bool = False, **site) -> dict:
        """
        Run the renewables physics stage (time-series jobs only).

            session.physics("wind", hub_height=120, rated_kw=2000,
                            wind_speeds=[{"column": "ws10", "height_m": 10},
                                         {"column": "ws100", "height_m": 100}])
            session.physics("solar", latitude=28.6, longitude=77.2,
                            utc_offset_hours=5.5, rated_kw=5000, apply=True)

        Site facts (hub height, coordinates, rated power, the timestamps'
        UTC offset) cannot be read from the data — pass them here; column
        mapping is detected from name + plausible-range evidence and can be
        overridden with columns={"wind_speed": "my_col", ...}.

        apply=False (default) creates the decision cards for review in the
        workbench; apply=True additionally approves every pending card and
        executes the stage (features are additive — values are never altered;
        the QC card only flags).
        """
        from datetime import datetime, timezone as _tzz
        from sqlalchemy import select
        from app.models.decision import DecisionCard, DecisionStatus
        from app.services.ts_physics_service import run_ts_physics_stage
        from app.services.execution_service import execute_stage

        config = {"domain": domain, **site}
        with _DbScope() as db:
            cards = run_ts_physics_stage(self.job_id, db, config)
            report: dict = {
                "cards": [{"column": c.column_name,
                           "recommendation": c.recommendation,
                           "confidence": c.confidence,
                           "status": c.status.value,
                           "finding": c.finding} for c in cards],
            }
            if apply:
                for c in db.scalars(
                    select(DecisionCard).where(
                        DecisionCard.job_id == self.job_id,
                        DecisionCard.stage_name == "ts_physics",
                        DecisionCard.status == DecisionStatus.PENDING)
                ).all():
                    c.status = DecisionStatus.APPROVED
                    c.human_decision = {
                        "action": c.recommendation, "params": c.params,
                        "reason": "session.physics(apply=True)",
                        "decided_at": datetime.now(_tzz.utc).isoformat(),
                    }
                    c.resolved_at = datetime.now(_tzz.utc)
                db.commit()
                summary = execute_stage(self.job_id, "ts_physics", db)
                report["applied"] = summary["applied"]
                report["added_columns"] = [
                    n for t in summary["transformations"]
                    for n in (t["after"] or {}).get("added", [])
                ]
        return report

    @property
    def df(self):
        """
        The live dataset — re-read every time you touch it.

            session.df.head()      # always current, even after UI edits
            session.df.shape

        This exists because of a Python fact that surprises people:

            df = session.current()   # a snapshot, taken right now
            ...clean some more in the browser...
            df.head()                # STILL the old data

        Your local `df` is an ordinary DataFrame. Nothing that happens in the
        browser can reach into a variable you already assigned and change it.
        Call `session.current()` again for a fresh snapshot, or use
        `session.df` (this live property, not your local variable), which
        fetches on every access so `session.df.head()` is never stale.

        Assign it and you are back to holding a snapshot — that is the point of
        the distinction, not a limitation to work around.
        """
        return self.current(quiet=True)

    def state(self) -> dict:
        """
        Everything the UI and the notebook agree on right now: active version,
        its label, shape, undo/redo availability, and the decision counts.
        Cheap — it reads small DB rows, never the dataset.
        """
        from app.services.versioning_service import sync_state
        from app.models.decision import DecisionCard, DecisionStatus
        from sqlalchemy import select

        with _DbScope() as db:
            job = self._job(db)
            st = sync_state(job, db)
            rows = db.execute(
                select(DecisionCard.stage_name, DecisionCard.status)
                .where(DecisionCard.job_id == self.job_id)
            ).all()
            st["pending_decisions"] = sum(
                1 for _, s in rows if s == DecisionStatus.PENDING
            )
            st["awaiting_execution"] = _stages_awaiting_execution(self.job_id, job, db)
            st["url"] = self.url
            return st

    def status(self) -> dict:
        """Print a short human summary of the live session; also returns state()."""
        st = self.state()
        moves = " ".join(
            m for m, ok in (("undo", st["can_undo"]), ("redo", st["can_redo"])) if ok
        ) or "—"
        print(
            f"PrePro Auto session {self.job_id[:8]}\n"
            f"  live version:   {st['version_label']} "
            f"({st['row_count']} rows x {st['column_count']} cols)\n"
            f"  available:      {moves}\n"
            f"  open decisions: {st['pending_decisions']} awaiting review in the UI\n"
            f"  workbench:      {self.url}"
        )
        awaiting = st["awaiting_execution"]
        if awaiting:
            listed = ", ".join(f"{stage} ({n})" for stage, n in sorted(awaiting.items()))
            print(
                f"  not yet in the data: {listed} — settled in the UI but the stage "
                f"has not been executed."
            )
        return st

    def current(self, *, quiet: bool = False):
        """
        Return the CURRENT (active-version) dataframe, including everything done
        in the browser since the last call.

        The result is a SNAPSHOT. `df = session.current()` gives you an ordinary
        DataFrame; later edits in the browser cannot reach into that variable.
        Call this again for fresh data, or use `session.df`, which re-reads on
        every access.

        Only EXECUTED work is in the data. Decisions that are approved in the UI
        but whose stage has not been executed yet are still pending, so this
        warns rather than quietly returning a frame that looks unchanged.
        `quiet=True` suppresses that warning (used by `session.df`, which would
        otherwise print on every attribute access).
        """
        from app.services.versioning_service import load_active_dataframe, data_revision

        with _DbScope() as db:
            job = self._job(db)
            df = load_active_dataframe(job, db)
            unexecuted = _stages_awaiting_execution(self.job_id, job, db)
            df.attrs["_prepro_auto_source"] = {
                "job_id": self.job_id, "revision": data_revision(job, db),
            }

        if unexecuted and not quiet:
            n = sum(unexecuted.values())
            print(
                f"PrePro Auto: {n} decision(s) in {', '.join(sorted(unexecuted))} are "
                f"settled in the UI but have not been executed, so they are NOT in "
                f"this dataframe. Click 'Execute stage' in the workbench, then call "
                f"current() again."
            )
        return df

    def evidence(self, decision_id: str) -> dict:
        """Up to five real rows saved when a cleaning card was analysed."""
        from app.models.decision import DecisionCard
        from app.services.decision_evidence import get_card_evidence
        with _DbScope() as db:
            card = db.get(DecisionCard, decision_id)
            if card is None or card.job_id != self.job_id:
                raise ValueError("Decision does not belong to this session.")
            return get_card_evidence(card, self._job(db))


    def update(self, df, *, label: str = "notebook_edit", reanalyze: bool = True):
        """
        Push a notebook-edited dataframe to the UI as a new committed version.

        An open workbench tab picks this up on its next sync (a second or two)
        and refreshes whatever section is on screen — no reload needed.

        Because the new frame may have different columns, types or statistics,
        the stored profile is refreshed against it and the decision cards from
        the previous version are cleared (`reanalyze=False` keeps them): a card
        that was computed against the old data would otherwise be applied to the
        new data. The transformation audit log is untouched.
        """
        import pandas as pd
        from app.services.versioning_service import commit_dataframe, load_active_dataframe, data_revision
        from app.services.profiling_service import sync_profile_to_dataframe
        from app.models.decision import DecisionCard
        from app.models.snapshot import TransformationLog
        from sqlalchemy import select

        if df is None or not isinstance(df, pd.DataFrame):
            raise TypeError("update(df) needs a pandas DataFrame.")
        if df.empty:
            raise ValueError("update(df) needs a non-empty DataFrame.")

        with _DbScope() as db:
            job = self._job(db)
            source = df.attrs.get("_prepro_auto_source")
            if source and (source.get("job_id") != self.job_id
                           or source.get("revision") != data_revision(job, db)):
                raise ValueError(
                    "This dataframe was pulled from another job or an older version. "
                    "Pull df = session.current(), make your edits on that fresh frame, "
                    "then call session.update(df). Open session.url to edit the same job in the UI."
                )
            # Describe the edit against the version it replaces, so the audit
            # trail and the exported pipeline can both say what happened here.
            try:
                previous = load_active_dataframe(job, db)
                delta = _describe_edit(previous, df)
            except Exception:  # noqa: BLE001 - never block a push on the summary
                delta = {"note": "could not diff against the previous version"}

            if reanalyze:
                stale = db.scalars(
                    select(DecisionCard).where(DecisionCard.job_id == self.job_id)
                ).all()
                from app.services.decision_evidence import delete_card_evidence
                for card in stale:
                    delete_card_evidence(card)
                    db.delete(card)
                if stale:
                    db.commit()
            new_version = commit_dataframe(job, df, label, db).version

            # A notebook edit is arbitrary user code, so it cannot be replayed
            # from a recipe the way a preset or a stage decision can. Recording
            # it anyway is what stops the exported pipeline from SILENTLY
            # skipping it: the export can now place a clearly-marked gap at the
            # right point in the sequence instead of producing a different
            # dataset than the workbench holds.
            db.add(TransformationLog(
                job_id=self.job_id, stage_name="notebook",
                column_name=None, action="notebook_edit",
                params={"label": label},
                before_stats={"shape": delta.get("before_shape")},
                after_stats=delta,
                decided_by="notebook",
                snapshot_version=new_version,
            ))
            db.commit()

            # Keep the working profile in step so the UI's stages analyse the
            # frame that was just pushed, not the one it replaced.
            sync_profile_to_dataframe(job, df, db)
            # Allow another edit to this same notebook frame after a successful
            # push, while still detecting intervening UI commits.
            df.attrs["_prepro_auto_source"] = {
                "job_id": self.job_id, "revision": data_revision(job, db),
            }
        print(
            f"PrePro Auto: pushed v{new_version} "
            f"({df.shape[0]} rows x {df.shape[1]} cols) — the open workbench tab "
            f"will refresh automatically."
        )
        return self

    def __repr__(self):
        return f"<PrePro Auto session job={self.job_id[:8]} url={self.url}>"


class TimesFMRun:
    """A finished zero-shot run. `.result` is the full payload the tab shows;
    the helpers below hand it out in notebook shapes."""

    def __init__(self, session: "Session", payload: dict):
        self._session = session
        self.run_id = payload["run_id"]
        self.result = payload["result"]

    @property
    def backtest(self) -> dict:
        """Scores on the held-back windows: TimesFM, persistence,
        seasonal-naive, skill, q10–q90 coverage, error by lead."""
        return self.result["backtest"]

    def forecast(self):
        """The forecast beyond the data as a DataFrame — every value column
        is a prediction (p50, q10, q90), none is a measurement."""
        import pandas as pd
        f = self.result["series"]["final"]
        return pd.DataFrame({"target_time": pd.to_datetime(f["t"]),
                             "lead": range(1, len(f["t"]) + 1),
                             "p50_PREDICTED": f["p50"], "q10_PREDICTED": f["q10"],
                             "q90_PREDICTED": f["q90"], "persistence": f["persistence"]})

    def export(self, path: str, fmt: str | None = None) -> str:
        """Write the forecast as CSV (manifest as '#' header lines) or the
        chart as one offline .html; fmt is taken from the extension."""
        from app.services.foundation_forecast_service import export_csv, export_html
        fmt = fmt or ("html" if str(path).lower().endswith(".html") else "csv")
        with _DbScope() as db:
            data, _ = (export_html if fmt == "html" else export_csv)(self.run_id, db)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def issue(self) -> dict:
        """Put the forecast into the forecast store (one record per lead), so
        reconcile/accuracy and the comparison chart treat it like any run."""
        from app.services.foundation_forecast_service import issue_run
        with _DbScope() as db:
            return issue_run(self.run_id, db)

    def discard(self) -> dict:
        from app.services.foundation_forecast_service import discard_run
        with _DbScope() as db:
            return discard_run(self.run_id, db)

    def __repr__(self) -> str:
        bt = self.backtest
        sk = bt["skill"]["persistence"].get("rmse")
        return (f"<TimesFMRun {self.run_id[:12]} {self.result['target']} "
                f"h={self.result['horizon_steps']} MAE={bt['timesfm']['mae']} "
                f"skill_vs_persistence={sk}>")


def launch(df, *, domain: str = "general", dataset_type: str = "tabular",
           port: int | None = None, open_browser: bool = False) -> Session:
    """
    Register a DataFrame, or reopen a Session's existing job with
    its history. Start the local workbench and return a Session.

    Pass dataset_type="time_series" for time-ordered data — the workbench then
    starts with the time-index stage (timestamp parsing, sorting, duplicate
    timestamps, frequency + gap detection) before the usual cleaning stages.
    """
    if isinstance(df, Session):
        # Reopen the existing job, including its cleaning recipe and history.
        with _DbScope() as db:
            from app.models.job import PipelineJob
            if db.get(PipelineJob, df.job_id) is None:
                raise ValueError(f"Job {df.job_id} not found.")
        chosen = ensure_server(port if port is not None else getattr(df, "port", None))
        job_id = df.job_id
    else:
        if df is None or getattr(df, "empty", True):
            raise ValueError("launch(df) needs a non-empty pandas DataFrame.")
        chosen = ensure_server(port)
        job_id = register_dataframe(df, domain=domain, dataset_type=dataset_type)
    session = Session(job_id, chosen)
    print(f"PrePro Auto workbench ready (your dataset is already loaded):\n  {session.url}")
    print("Use this exact URL for notebook sync. Each launch_file() call or UI upload creates a separate job.")
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(session.url)
        except Exception:  # noqa: BLE001
            pass
    return session


def connect(workbench_url: str, *, open_browser: bool = False) -> Session:
    """Attach to an existing local UI job without uploading or resetting it.

    Copy the full browser URL including ?job=... . The UI and notebook must use
    the same database/storage configuration. An unrelated server is rejected.
    """
    import json
    from urllib.parse import urlsplit, parse_qs
    from urllib.request import urlopen
    from urllib.error import URLError
    from app.services.versioning_service import data_revision

    parsed = urlsplit(str(workbench_url))
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username or parsed.password or parsed.path.rstrip("/") != "/workbench"):
        raise ValueError("connect() needs a local workbench URL such as http://127.0.0.1:8721/workbench?job=...")
    job_ids = parse_qs(parsed.query).get("job", [])
    if len(job_ids) != 1:
        raise ValueError("Copy the full UI URL including its ?job=... dataset id.")
    try:
        job_id = str(uuid.UUID(job_ids[0]))
    except ValueError as exc:
        raise ValueError("The URL contains an invalid job id.") from exc
    session = Session(job_id, parsed.port or 80)
    with _DbScope() as db:
        job = session._job(db)
        revision = data_revision(job, db)
    from app.core.config import settings
    def server_state():
        with urlopen(f"{session.base}{settings.API_PREFIX}/datasets/{job_id}/state", timeout=5) as response:
            return json.load(response)
    try:
        try:
            remote = server_state()
        except URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError):
                raise
            # A kernel restart stops its background server, but the dataset and
            # history remain on disk. Reopen that same job on a new server.
            session = Session(job_id, ensure_server(session.port))
            remote = server_state()
    except Exception as exc:
        raise RuntimeError("Cannot reach this UI job. Start its server and copy the full current browser URL.") from exc
    if remote.get("revision") != revision:
        raise RuntimeError("The UI server uses a different dataset revision or database/storage configuration. Refresh and reconnect from the same project configuration.")
    print(f"Connected to existing dataset {job_id[:8]}:\n  {session.url}")
    if open_browser:
        import webbrowser
        webbrowser.open(session.url)
    return session


# Formats the engine can read. Anything pandas can read tabularly, basically.
# Explicitly NOT included: PDF, DOCX, HTML — these aren't reliably tabular and
# need a dedicated extraction tool first (Camelot, pdfplumber, etc.).
_SUPPORTED_EXTENSIONS = {
    "csv", "tsv", "txt",       # CSV-family (auto-detected encoding + delimiter)
    "parquet", "pq",           # Parquet
    "xlsx", "xls", "xlsm",     # Excel
    "json", "jsonl", "ndjson", # JSON / JSON-lines
    "feather",                 # Apache Arrow Feather
}






def launch_file(file_path, *, domain: str = "general",
                dataset_type: str = "tabular", port: int | None = None,
                open_browser: bool = False) -> Session:
    """
    Read a file from disk using PrePro Auto's encoding/delimiter-detecting reader,
    then launch the workbench against it. This avoids the common pitfall of
    pd.read_csv() failing on non-UTF-8 files (e.g. UnicodeDecodeError on Latin-1
    data like the Zomato dataset).

    Example:
        import prepro_auto
        session = prepro_auto.launch_file(r"C:\\Users\\me\\Downloads\\zomato.csv")
        # No encoding= argument needed — the engine tries utf-8, utf-8-sig,
        # latin-1, and cp1252 in order and uses whichever works.

    Supported formats: CSV, TSV, TXT, Parquet, Excel (xlsx/xls/xlsm), JSON,
    JSON-lines, Feather. PDFs are intentionally NOT supported — they're not
    reliably tabular; use a dedicated tool (Camelot, pdfplumber, Tabula) to
    extract the table first, then pass the resulting CSV here.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the file. Windows raw strings (r"C:\\...") and forward-slash
        paths both work.
    domain, dataset_type, port, open_browser : same as launch()

    Raises
    ------
    FileNotFoundError : the path doesn't exist.
    ValueError : the extension is not a supported tabular format (e.g. PDF, DOCX).
    Other parsing errors are wrapped in a clear message naming the file.
    """
    from pathlib import Path
    from app.services.file_reader import read_dataframe, FileReadError

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file (is it a directory?): {path}")

    ext = path.suffix.lstrip(".").lower()
    if ext == "pdf":
        raise ValueError(
            "PDF is not a supported format for PrePro Auto. PDFs are not "
            "reliably tabular and need dedicated extraction. Use a tool like "
            "Camelot, pdfplumber, or Tabula to extract the table first, save "
            "it as CSV, then call prepro_auto.launch_file() on the CSV."
        )
    if ext not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '.{ext}'. PrePro Auto reads tabular "
            f"files only: {sorted(_SUPPORTED_EXTENSIONS)}. If your file is "
            f"actually tabular, rename it to a supported extension and try again."
        )

    data = path.read_bytes()
    try:
        df = read_dataframe(data, ext)
    except FileReadError as e:
        raise ValueError(f"Could not parse '{path.name}': {e}") from e
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Unexpected error reading '{path.name}': {e}") from e

    print(f"Read {path.name}: shape={df.shape}, dtypes={dict(df.dtypes.astype(str).head())}, ...")
    return launch(df, domain=domain, dataset_type=dataset_type, port=port,
                  open_browser=open_browser)



# ── Step 7: attach model training to the notebook objects ───────────────────
# Adds Session.train(...) (one-shot: CV winner
# auto-selected, evaluated once; mode="trusted" trains the prepared frame,
# mode="strict" replays the recipe from raw inside every fold), plus the phased
# workflow — plan_split / candidates / plan_tuning / compare(+select) / ai_plan
# — which calls the same service layer the web workbench calls.
try:
    from prepro_auto._ml import register_chaining as _register_ml_chaining
    from prepro_auto._phases import register_phases as _register_phases
    _register_ml_chaining(Session)
    _register_phases(Session)
except Exception:  # noqa: BLE001 - training is optional; never break the bridge
    pass
