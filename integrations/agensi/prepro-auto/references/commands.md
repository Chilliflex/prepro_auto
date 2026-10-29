# Client command reference

Prefix every command with `python ABSOLUTE_SKILL_PATH/scripts/prepro_auto_agent.py --workspace ABSOLUTE_WORKSPACE`. Global `--job UUID` and `--timeout SECONDS` go before the command. UUIDs come from actual API responses. Successful commands emit JSON to stdout; failures emit a JSON error to stderr and exit nonzero. Installation progress goes to stderr. No write is automatically retried.

| Command | Arguments | Effect |
|---|---|---|
| `setup` | `--port PORT`, `--python EXECUTABLE` optional | Creates/reuses the environment and workspace configuration |
| `start`, `stop`, `doctor` | None | Start/stop matching local server; inspect health |
| `upload` | `--file PATH` | Creates and selects a tabular job |
| `use-job` | Global `--job UUID` | Selects an existing job in this workspace |
| `inspect` | `--rows 1..200` optional, default 5 | Current shape, real rows, revision and UI URL |
| `state`, `history`, `cards` | None | Current revision, history or all decision cards |
| `profile` | None | Profile raw upload |
| `analyze` | `--stage NAME` | Generate cards from current data |
| `evidence` | `--card UUID` | Read saved real-row evidence |
| `decide` | `--card UUID --action approve\|skip\|drop-column\|override`, optional `--params JSON_PATH` | Settle a card; does not commit its operation |
| `execute` | `--stage NAME --approve` | Commit all approved cards in a tracked analysed stage |
| `preview` | `--expression EXPR`, optional `--target-column NAME` | Save a dry-run proposal without a dataset commit |
| `apply` | `--proposal UUID --approve` | Commit a pending proposal against its unchanged revision |
| `undo`, `redo` | `--approve` | Move the active version pointer |
| `export` | `--format csv\|parquet\|audit\|pipeline --output PATH` | Download the active data or audit/script |
| `train-plan` | `--spec JSON_PATH` | Preview split/candidates/tuning without fitting |
| `compare` | `--spec JSON_PATH --approve` | CV comparison; no test evaluation |
| `select` | `--run UUID --approve`, optional `--model ID` | One champion test evaluation |
| `report`, `contract` | `--run UUID` | Finished report or model input contract |
| `predict` | `--run UUID --records JSON_PATH` | Predict a list of feature dictionaries |
| `export-model` | `--run UUID --format joblib\|onnx\|train_script\|forecast_html --output PATH` | Download a finished artifact |

Both export commands accept `--overwrite` explicitly. `serve` runs the internal foreground process used by `start`; normal agent workflows should use `start`. For accepted decision payloads and training fields, use the installed version's local `/docs`. This client covers tabular workflows and the commands above, not every PrePro Auto REST endpoint.
