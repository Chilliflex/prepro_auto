# Cleaning, transforms and exports

The examples use `python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE"` as the command prefix. Substitute actual paths/UUIDs. Global options must precede the subcommand. Every upload creates an independent dataset job. Later commands use the active job in `session.json`; `--job JOB_UUID` overrides it for one call, or `--job JOB_UUID use-job` changes the saved active job.

## Evidence-based cleaning

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" profile
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" analyze --stage missing_values
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" cards
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" evidence --card CARD_UUID
```

`profile` describes the raw upload. Use `inspect` to see current committed values. Stages are `missing_values`, `outliers`, `scaling`, `correlation`, `encoding`. Analysis uses an auto-approval threshold of 1.0; any card at exactly that confidence may already be approved. Analysis creates cards, not dataset changes. Evidence contains up to five real source rows with dataset positions/index labels and the source version. Whole-column findings may show context rather than rows asserted to be invalid. Positions after earlier transforms are not original CSV line numbers.

Explain recommendation, reason, evidence and alternatives. Inspect **all** stage cards before execution. Set unwanted recommendations to `skip`; approve only those covered by the user's goal. An override body is a JSON object with `action`, optional `params`, and optional `reason`; use the action/parameters offered by that card. Pass its file with `--params PATH.json --action override`.

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" decide --card CARD_UUID --action approve
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" decide --card OTHER_CARD_UUID --action skip
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" execute --stage missing_values --approve
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" inspect
```

Approval settles a card; execution applies all approved/auto-approved cards in that stage as one version. Inspect the real result and reanalyse the next stage against that version. No blind apply-all step is included in this agent client. Existing UI decisions can be inspected, but the helper requires a fresh helper-tracked analysis before settling/executing them.

## Exact transforms

Example for inspected numeric `bath` and `size`:

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" preview --expression "df[df['bath'] <= df['size'] + 1]"
```

Preview returns a proposal `id`, its source job/revision, and real full-data shape effects and samples. With `size=2`, bath=3 stays and bath=4 is removed. Missing values fail this simple keep condition; discuss that consequence if present. Text such as `2 BHK` needs extraction rather than an automatic integer cast. The expression editor exposes `df`, `pd`, `np` and restricts operations; Python statements/imports are not expressions.

After the concrete change is authorized:

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" apply --proposal PROPOSAL_UUID --approve
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" inspect
```

Preview never commits dataset changes. Apply refuses another job, changed revision or previously attempted proposal. If the UI/notebook changed the dataset, inspect and preview again. A stale check is not atomic with the commit; use one editor at a time during application. Do not automatically resend a timed-out write.

## Export and version history

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export --format csv --output "PATH_TO_OUTPUT/cleaned.csv"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export --format parquet --output "PATH_TO_OUTPUT/cleaned.parquet"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export --format audit --output "PATH_TO_OUTPUT/audit.pdf"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export --format pipeline --output "PATH_TO_OUTPUT/cleaning.py"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" history
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" undo --approve
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" redo --approve
```

Exports refuse existing destinations unless `--overwrite` is explicit. Cleaning scripts can report unsupported-operation gaps; inspect them before claiming complete reproduction. Exports describe the active version, while evidence remains tied to its analysed version. Report shape, affected columns, version, remaining issues and actual output paths; do not claim better model performance from a higher quality score.

## Notebook/UI bridge

The helper's printed URL points to its own local storage. A separately launched notebook server normally has another database. To share this workspace with a notebook, set its `DATABASE_URL`, `LOCAL_STORAGE_DIR` and `STORAGE_BACKEND` to the helper workspace's absolute SQLite/local-storage settings **before importing PrePro Auto**, then `prepro_auto.connect(FULL_WORKBENCH_URL)`. Environment configuration is cached per process; restart an already configured kernel before changing stores. Never call `launch_file()` to resume an edited job.

Within a correctly connected notebook, `df = session.current()` pulls a snapshot; `session.update(df)` pushes a new committed version. Later UI changes require another pull. After any external commit, helper proposals/analyses against older revisions require fresh previews/analysis. This integration does not automatically attach to other workbench instances.
