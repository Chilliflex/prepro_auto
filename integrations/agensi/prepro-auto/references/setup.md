# Local setup

Use an installed Python 3.10 or newer. Commands below are run from the extracted skill directory. Replace example paths; quote paths containing spaces. Runtime files belong in a separate persistent workspace, not in the skill directory.

Windows CMD or PowerShell:

```text
python scripts/setup.py --workspace "C:\data\prepro-workspace"
python scripts/prepro_auto_agent.py --workspace "C:\data\prepro-workspace" start
python scripts/prepro_auto_agent.py --workspace "C:\data\prepro-workspace" doctor
python scripts/prepro_auto_agent.py --workspace "C:\data\prepro-workspace" upload --file "C:\data\homes.xlsx"
python scripts/prepro_auto_agent.py --workspace "C:\data\prepro-workspace" inspect
```

macOS/Linux: use `python3` and an absolute workspace such as `/home/me/data/prepro-workspace`. Some Linux distributions require their Python venv package before setup can create an environment.

Default setup creates `.venv`, installs `requirements.txt` from public PyPI and writes `config.json` with the interpreter, workspace UUID and `http://127.0.0.1:8765`. It can take several minutes. Rerunning setup reuses that environment. `--port 8766` selects another port; stop an existing workspace server before changing its port. `--python "ABSOLUTE_PYTHON_EXECUTABLE"` instead uses an explicitly selected environment and may install the pinned package into it. Prefer the default isolated environment.

The templates `config.example.json` and `.env.example` document local configuration; they are not credentials and need not be copied for normal setup. Do not overwrite a live `config.json` with the example. Setup does not install agent plugins, edit agent settings or create a marketplace account.

`start` launches a background process on loopback. It writes `server.log` and `server.json`; it refuses to reuse a port without this workspace's matching runtime marker. It explicitly uses this workspace's SQLite database and local storage. Its startup settings override inherited database/storage/provider/debug settings. API keys are not collected by the helper. The process starts with PrePro Auto AI disabled on every restart, including after an earlier UI configuration.

Optional PrePro Auto AI: install the chosen provider extra into the workspace interpreter (for example `"C:\data\prepro-workspace\.venv\Scripts\python.exe" -m pip install "prepro-auto[groq]==4.0.0"` in CMD), then enter provider/model/key through **Configure API key** in the UI. Keep keys out of chat, checked-in files and the skill ZIP. This optional path makes provider requests; the host agent also has its own data policy independently of PrePro Auto AI.

`stop` terminates only the matching workspace process recorded by `start`:

```text
python scripts/prepro_auto_agent.py --workspace "C:\data\prepro-workspace" stop
```

The database, snapshots, session/job IDs, proposals and finished training artifacts remain. Restart with `start`, then `inspect`; no second upload is needed. Pending CV comparisons live in server memory and must be recomputed after restart.

To avoid oversubscribing a laptop, the helper defaults to two joblib CPUs and one BLAS/OpenMP thread per worker. Host process settings do not override these fixed limits. More parallelism can increase peak memory as well as speed.

Keep the workspace private: it contains uploaded values, evidence, fitted models and logs. Local clients bypass HTTP proxies and reject redirects. The HTTP service is not authenticated and must remain on loopback on a trusted machine. Model bundles use Python serialization; load only bundles you trust. The client limits uploads to 128 MiB; the server's memory limit can be lower. Real Excel content is required, not CSV renamed to `.xlsx`.

If startup fails, inspect `server.log`. If a port belongs to another app, choose another port instead of killing it. A request timeout reports an uncertain write outcome: inspect state/history before creating another proposal. `--timeout 300` before the subcommand increases the request/startup allowance.

## Updating from an earlier skill

Stop the workspace with the previous helper before updating it. Run the new setup script in the same workspace, then start and inspect. Preserve the database, storage and config. Reanalyse stages and recreate previews after upgrading. Pending CV comparisons require another run after server restart.

The child server receives only fixed local settings described in SKILL.md; inherited provider keys and database settings are not copied. Thread limits are fixed for this runtime.
