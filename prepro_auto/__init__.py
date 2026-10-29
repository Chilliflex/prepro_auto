"""
prepro_auto — notebook-native entry point.

    import pandas as pd, prepro_auto
    df = pd.read_csv("data.csv")
    session = prepro_auto.launch(df)     # opens the local workbench, no upload
    df = session.current()          # pull the UI-edited dataframe back
    session.update(df)              # push a notebook-edited dataframe to the UI
    session.status()                # which version is live, what's still open

The notebook and the browser tab are two views of ONE dataset and stay in step
in both directions: current() reflects what the UI just executed, and update()
reaches an open tab within a couple of seconds.

This thin wrapper re-exports the in-process bridge from app.notebook, so the
notebook, the SDK, and the web UI all share ONE preprocessing engine (identical
results everywhere). Requires the PrePro Auto app package to be importable (install
the project, or run from its root).
"""

from __future__ import annotations


def launch(df, *, domain: str = "general", dataset_type: str = "tabular",
           port=None, open_browser: bool = False):
    """Open a DataFrame or existing Session in the workbench.

    Session inputs reopen their existing job and cleaning history.

    Pass dataset_type="time_series" for time-ordered data: the workbench then
    starts with the time-index stage (timestamp parsing, sorting, duplicate
    timestamps, frequency + gap detection) before the usual cleaning stages.
    See app.notebook.launch.
    """
    from app.notebook import launch as _launch
    return _launch(df, domain=domain, dataset_type=dataset_type, port=port,
                   open_browser=open_browser)


def launch_file(file_path, *, domain: str = "general",
                dataset_type: str = "tabular", port=None,
                open_browser: bool = False):
    """
    Read a file from disk with auto-encoding-detection, then open the workbench.

    This is the no-fuss way to start a session — avoids UnicodeDecodeError
    crashes that hit pd.read_csv() on Latin-1 / cp1252 / BOM-prefixed files.
    Supported formats: CSV, TSV, TXT, Parquet, Excel, JSON, JSON-lines, Feather.

    Example:
        import prepro_auto
        session = prepro_auto.launch_file(r"C:\\path\\to\\zomato.csv")

    See app.notebook.launch_file for full docs.
    """
    from app.notebook import launch_file as _launch_file
    return _launch_file(file_path, domain=domain, dataset_type=dataset_type,
                        port=port, open_browser=open_browser)


def connect(workbench_url: str, *, open_browser: bool = False):
    """Reconnect to an existing local UI dataset using its full ?job=... URL."""
    from app.notebook import connect as _connect
    return _connect(workbench_url, open_browser=open_browser)




def train(data, target, **kwargs):
    """Train a model on top of your cleaning pipeline (one-shot: candidates are
    compared on CV, the winner is evaluated once on the held-out test rows).

    `data` may be a Session, a prepared DataFrame, or a file
    path. Job-backed inputs train on the CURRENT prepared frame by default
    (``mode="trusted"``: engineered columns kept, finishing steps re-fit per
    fold, leakage scan warns); pass ``mode="strict"`` to replay the cleaning
    recipe from the RAW upload inside every fold — leakage-free by
    construction, but Transform-created columns do not exist there. Bare
    frames/paths are always trusted. For the step-by-step workflow (split
    preview, scored candidates, tuning plan, CV-only comparison with YOUR
    champion pick), use the session methods: ``session.plan_split(...)``,
    ``.candidates(...)``, ``.plan_tuning(...)``, ``.compare(...)`` and
    ``.ai_plan("goal")``.
    """
    from prepro_auto._ml import train as _train
    return _train(data, target, **kwargs)


def train_horizons(data, target, horizons, **kwargs):
    """Skill-vs-lead-time: one SEALED training run per horizon, returning a
    DataFrame of the champion's holdout metrics and its skill against the
    persistence baseline at each horizon (each run reads its own test
    partition exactly once).

        curve = prepro_auto.train_horizons(df, "power_kw",
                                           horizons=[1, 4, 16, 96],
                                           time_column="ts")
    """
    from prepro_auto._ml import train_horizons as _train_horizons
    return _train_horizons(data, target, horizons, **kwargs)


def list_models(task="classification"):
    """List every model id you can pass to ``train(..., models=[...])``.

    Returns a DataFrame (id, name, category, recommended, needs_install,
    available). Pass ``"regression"`` for regressors.
    """
    from prepro_auto._ml import list_models as _list_models
    return _list_models(task)


def Session(*args, **kwargs):  # convenience re-export
    from app.notebook import Session as _Session
    return _Session(*args, **kwargs)


__all__ = ["launch", "launch_file", "connect", "Session", "set_api_key",
           "train", "train_horizons", "list_models"]


def set_api_key(provider: str, api_key: str, *, model: str | None = None) -> dict:
    """
    Configure the AI provider AND key for this notebook session.

    Example:
        prepro_auto.set_api_key("openai", "sk-...")
        session = prepro_auto.launch(df)

    Provider must be one of: "groq", "openai", "anthropic", "gemini", "mistral".
    The key is held in the running process's memory only — it is not written to
    disk. Returns a dict with ok/provider/model/verified so the caller knows
    immediately whether the key actually works (a tiny test call is made).
    """
    from app.services.llm_client import llm
    r = llm.reconfigure(provider=provider, api_key=api_key, model=model)
    if not r["ok"]:
        return r | {"verified": False}
    if provider == "":
        return r | {"verified": True}
    v = llm.verify()
    r["verified"] = bool(v.get("ok"))
    if not v.get("ok"):
        r["ok"] = False
        r["reason"] = v.get("reason", "Verification call failed.")
    return r
