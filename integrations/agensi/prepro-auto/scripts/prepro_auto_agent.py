#!/usr/bin/env python3
"""Local, persistent PrePro Auto workflows for shell-capable agents.

The client uses only Python's standard library. Dataset requests go exclusively
to the workspace's loopback server. PyPI is contacted only during explicit setup.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid
import venv
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PACKAGE_VERSION = "4.0.0"
SKILL_VERSION = "1.1.1"
API = "/api/v1"
STAGES = ("missing_values", "outliers", "scaling", "correlation", "encoding")
MAX_UPLOAD = 128 * 1024 * 1024


class SkillError(Exception):
    pass


def identifier(value):
    try:
        value = str(value)
        parsed = uuid.UUID(value)
        if value not in (str(parsed), parsed.hex):
            raise ValueError("Unexpected UUID serialization")
        # Dataset/card IDs use hyphens; training IDs use UUID hex. These
        # strings are database keys, so validation must not rewrite them.
        return value
    except ValueError as exc:
        raise SkillError("Expected a UUID job, card, proposal or run id.") from exc


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SkillError("Unexpected HTTP redirect refused; dataset traffic stays on loopback.")


def local_base(value):
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("", "/") or not parsed.port):
        raise SkillError("Expected loopback HTTP with a numeric port and no user info, path, query or fragment.")
    return value.rstrip("/")


class Client:
    def __init__(self, base, timeout=120):
        self.base = local_base(base)
        self.timeout = timeout
        # A machine-wide HTTP proxy must not receive local dataset requests.
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, body=None, *, method=None, raw=False, content_type="application/json"):
        if not path.startswith("/") or path.startswith("//"):
            raise SkillError("Expected a local API path.")
        data = body if isinstance(body, bytes) else (json.dumps(body).encode() if body is not None else None)
        request = Request(self.base + path, data=data, method=method,
                          headers={"Content-Type": content_type} if data is not None else {})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                result = response.read()
                return result if raw else json.loads(result)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise SkillError(f"HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise SkillError("Local request failed. Check server/state before retrying a write; its outcome may be uncertain.") from exc


def workspace(path):
    return Path(path).expanduser().resolve()


def settings(root):
    path = root / "config.json"
    if not path.is_file():
        raise SkillError("Run scripts/setup.py --workspace PATH first.")
    config = read_json(path)
    local_base(config["base_url"])
    identifier(config["workspace_id"])
    return config


def state(root):
    path = root / "session.json"
    return read_json(path) if path.exists() else {"job_id": None, "analyses": {}, "runs": {}}


def client_for(root, timeout=120):
    config = settings(root)
    client = Client(config["base_url"], timeout)
    runtime = client.request(API + "/skill/runtime")
    if runtime.get("workspace_id") != config["workspace_id"] or runtime.get("package_version") != PACKAGE_VERSION:
        raise SkillError("This port belongs to another workspace or package version.")
    return client


def current_job(root, selected=None):
    value = selected or state(root).get("job_id")
    if not value:
        raise SkillError("Upload a dataset or select one with use-job first.")
    return identifier(value)


def job_path(job, suffix=""):
    return f"{API}/datasets/{identifier(job)}{suffix}"


def require_approval(args):
    if not args.approve:
        raise SkillError("This step needs --approve after approval of the concrete change or training run.")


def check_revision(client, job, expected):
    live = client.request(job_path(job, "/state"))
    if live["revision"] != expected:
        raise SkillError("Dataset changed since analysis/preview. Inspect it and create a fresh proposal.")
    return live


def setup(root, python=None, port=None):
    if sys.version_info < (3, 10):
        raise SkillError("Python 3.10 or newer is required.")
    root.mkdir(parents=True, exist_ok=True)
    existing = settings(root) if (root / "config.json").exists() else None
    if existing:
        if port and port != urlsplit(existing["base_url"]).port:
            try:
                client_for(root, 1)
            except SkillError:
                pass
            else:
                raise SkillError("Stop this workspace's server before changing its port.")
    if python:
        interpreter = Path(python).expanduser().resolve()
        if not interpreter.is_file():
            raise SkillError("--python must name an existing Python executable.")
    elif existing:
        interpreter = Path(existing["python"])
    else:
        environment = root / ".venv"
        interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not environment.exists():
            venv.EnvBuilder(with_pip=True).create(environment)
    if not interpreter.is_file():
        raise SkillError("Workspace interpreter is missing; choose a working interpreter with --python.")
    probe = "import sys; from importlib.metadata import version; assert sys.version_info >= (3,10); print(version('prepro-auto'))"
    result = subprocess.run([str(interpreter), "-I", "-c", probe], cwd=root, capture_output=True, text=True)
    if result.returncode or result.stdout.strip() != PACKAGE_VERSION:
        requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
        subprocess.run([str(interpreter), "-I", "-m", "pip", "--isolated", "install", "--index-url",
                        "https://pypi.org/simple/", "-r", str(requirements)], cwd=root, check=True,
                       stdout=sys.stderr)
        result = subprocess.run([str(interpreter), "-I", "-c", probe], cwd=root, capture_output=True, text=True)
        if result.returncode or result.stdout.strip() != PACKAGE_VERSION:
            raise SkillError("Installation did not produce the required PrePro Auto version.")
    selected_port = port or (urlsplit(existing["base_url"]).port if existing else 8765)
    if not 1024 <= selected_port <= 65535:
        raise SkillError("Choose a port from 1024 to 65535.")
    config = {"workspace_id": existing["workspace_id"] if existing else str(uuid.uuid4()),
              "base_url": f"http://127.0.0.1:{selected_port}", "python": str(interpreter)}
    save_json(root / "config.json", config)
    return {"workspace": str(root), "package_version": PACKAGE_VERSION, **config}


def serve(root):
    config = settings(root)
    from importlib.metadata import version
    if version("prepro-auto") != PACKAGE_VERSION:
        raise SkillError("Run setup with the required package version before starting.")
    import uvicorn
    from app.main import app
    @app.get(API + "/skill/runtime", include_in_schema=False)
    def runtime():
        return {"workspace_id": config["workspace_id"], "pid": os.getpid(),
                "package_version": PACKAGE_VERSION, "skill_version": SKILL_VERSION}
    uvicorn.run(app, host="127.0.0.1", port=urlsplit(config["base_url"]).port, log_level="warning")


def server_environment(root):
    """Fixed child-process settings; do not read or copy the host environment.

    DATABASE_URL is a credential-free SQLite file in the selected workspace.
    No user tokens, external database URLs or provider settings are inherited.
    """
    child = {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "LOKY_MAX_CPU_COUNT": "2",
        "DATABASE_URL": "sqlite:///" + (root / "prepro_auto.db").as_posix(),
        "LOCAL_STORAGE_DIR": str(root / "storage"), "STORAGE_BACKEND": "local",
        "APP_ENV": "local", "API_PREFIX": API, "PREPRO_AUTO_DEBUG": "false",
        "LLM_PROVIDER": "", "LLM_SEND_VALUES": "false", "LLM_MASK_PII": "true",
    }
    if os.name == "nt":
        # Windows socket providers need SystemRoot. Ask the OS for its install
        # directory instead of reading or copying the caller's environment.
        import ctypes
        windows_dir = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetWindowsDirectoryW(windows_dir, len(windows_dir))
        if not 0 < length < len(windows_dir):
            raise SkillError("Could not determine the Windows system directory.")
        child["SystemRoot"] = windows_dir.value
    return child


def start(root, timeout):
    config = settings(root)
    try:
        with socket.create_connection(("127.0.0.1", urlsplit(config["base_url"]).port), timeout=1):
            pass
    except OSError:
        pass
    else:
        client = client_for(root, 2)
        runtime = client.request(API + "/skill/runtime")
        save_json(root / "server.json", {"pid": runtime["pid"]})
        return {"started": False, "base_url": config["base_url"], "note": "This workspace is already running."}
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with (root / "server.log").open("ab") as log:
        process = subprocess.Popen([config["python"], "-I", str(Path(__file__).resolve()),
                                    "--workspace", str(root), "serve"], cwd=root,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   env=server_environment(root), **flags)
    save_json(root / "server.json", {"launcher_pid": process.pid})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SkillError("The local server exited. Inspect the workspace's server.log.")
        try:
            client = client_for(root, 1)
            runtime = client.request(API + "/skill/runtime")
            # Windows venv launchers can create a child Python process. Record
            # the verified serving PID, rather than assuming Popen.pid serves.
            save_json(root / "server.json", {"pid": runtime["pid"], "launcher_pid": process.pid})
            return {"started": True, "pid": runtime["pid"], "base_url": config["base_url"]}
        except SkillError:
            time.sleep(.25)
    raise SkillError("Startup is still unconfirmed. Inspect server.log and run doctor; do not start duplicate servers.")


def stop(root):
    client = client_for(root, 2)
    runtime = client.request(API + "/skill/runtime")
    record = read_json(root / "server.json")
    if runtime["pid"] != record["pid"] or runtime["pid"] == os.getpid():
        raise SkillError("Server PID does not match this workspace; refusing to stop it.")
    os.kill(runtime["pid"], signal.SIGTERM)
    return {"stop_requested": True, "pid": runtime["pid"]}


def upload(client, root, args):
    file = Path(args.file).expanduser().resolve()
    if not file.is_file() or file.stat().st_size > MAX_UPLOAD:
        raise SkillError("Choose a file no larger than 128 MiB for this client; use the UI for larger files.")
    if file.suffix.lower().lstrip(".") not in {"csv", "tsv", "txt", "xlsx", "xls", "xlsm", "parquet", "pq", "json", "jsonl", "ndjson", "feather"}:
        raise SkillError("Unsupported input extension.")
    if any(c in file.name for c in ('"', '\r', '\n')):
        raise SkillError("Rename the file to remove quotes or line breaks before upload.")
    boundary = "prepro-" + uuid.uuid4().hex
    with file.open("rb") as source:
        data = source.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise SkillError("File exceeds the client upload limit.")
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + data
    body += f"\r\n--{boundary}--\r\n".encode()
    result = client.request(API + "/datasets/upload", body,
                            content_type=f"multipart/form-data; boundary={boundary}")
    local = state(root)
    local["job_id"] = result["job_id"]
    local["analyses"] = {}
    save_json(root / "session.json", local)
    result["workbench_url"] = client.base + "/workbench?job=" + result["job_id"]
    return result


def preview(client, root, job, args):
    before = client.request(job_path(job, "/state"))
    payload = {"expression": args.expression, "target_column": args.target_column}
    result = client.request(job_path(job, "/transform/expression/preview"), payload)
    check_revision(client, job, before["revision"])
    proposal = {"id": str(uuid.uuid4()), "job_id": job, "revision": before["revision"],
                "payload": payload, "preview": result, "status": "pending"}
    save_json(root / "proposals" / (proposal["id"] + ".json"), proposal)
    return proposal


def apply_proposal(client, root, job, args):
    require_approval(args)
    path = root / "proposals" / (identifier(args.proposal) + ".json")
    proposal = read_json(path)
    if proposal["job_id"] != job or proposal["status"] != "pending":
        raise SkillError("Proposal belongs to another job or was already attempted. Create a fresh preview.")
    check_revision(client, job, proposal["revision"])
    # Record the attempt before sending it. On ambiguous network failures a
    # rerun cannot silently apply a non-idempotent expression a second time.
    proposal["status"] = "attempted"
    save_json(path, proposal)
    result = client.request(job_path(job, "/transform/expression"), proposal["payload"])
    proposal["status"] = "applied"
    proposal["result"] = result
    save_json(path, proposal)
    return result


def analysis(client, root, job, stage):
    revision = client.request(job_path(job, "/state"))["revision"]
    result = client.request(job_path(job, f"/stages/{stage}?auto_approve_threshold=1.0"), {})
    check_revision(client, job, revision)
    local = state(root)
    local["analyses"][stage] = {"job_id": job, "revision": revision}
    save_json(root / "session.json", local)
    return result


def check_analysis(client, root, job, stage):
    record = state(root)["analyses"].get(stage)
    if not record or record["job_id"] != job:
        raise SkillError("Analyse this stage in this job first.")
    check_revision(client, job, record["revision"])


def card_for(client, job, card_id):
    card_id = identifier(card_id)
    cards = client.request(job_path(job, "/decisions"))
    card = next((c for c in cards if c["id"] == card_id), None)
    if not card:
        raise SkillError("Decision card does not belong to the active job.")
    return card


def download(client, endpoint, output, overwrite):
    destination = Path(output).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise SkillError("Output already exists. Choose another filename or explicitly use --overwrite.")
    data = client.request(endpoint, raw=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb" if overwrite else "xb") as stream:
        stream.write(data)
    return {"output": str(destination), "bytes": len(data)}


def spec_from(path):
    spec = read_json(path)
    if not isinstance(spec, dict) or not spec.get("target"):
        raise SkillError("A training spec must be a JSON object with an exact target column.")
    spec.setdefault("training_mode", "trusted")
    return spec


def dispatch(args):
    root = workspace(args.workspace)
    command = args.command
    if command == "setup":
        return setup(root, args.python, args.port)
    if command == "serve":
        return serve(root)
    if command == "start":
        return start(root, args.timeout)
    if command == "stop":
        return stop(root)
    config = settings(root)
    client = client_for(root, args.timeout)
    if command == "doctor":
        return {"workspace": str(root), "base_url": config["base_url"],
                "runtime": client.request(API + "/skill/runtime"),
                "health": client.request(API + "/health"), "session": state(root)}
    if command == "upload":
        return upload(client, root, args)
    job = current_job(root, args.job)
    if command == "use-job":
        result = client.request(job_path(job, "/state"))
        local = state(root)
        local.update(job_id=job, analyses={})
        save_json(root / "session.json", local)
        return result
    if command == "inspect":
        return {"state": client.request(job_path(job, "/state")),
                "data": client.request(job_path(job, "/view?" + urlencode({"rows": args.rows}))),
                "workbench_url": client.base + "/workbench?job=" + job}
    if command in ("state", "history", "cards"):
        return client.request(job_path(job, "/decisions" if command == "cards" else "/" + command))
    if command == "profile":
        return client.request(job_path(job, "/profile"), {})
    if command == "analyze":
        return analysis(client, root, job, args.stage)
    if command == "evidence":
        card = card_for(client, job, args.card)
        return client.request(f"{API}/decisions/{card['id']}/evidence")
    if command == "decide":
        card = card_for(client, job, args.card)
        check_analysis(client, root, job, card["stage_name"])
        payload = read_json(args.params) if args.params else {}
        if not isinstance(payload, dict):
            raise SkillError("Decision payload must be a JSON object.")
        return client.request(f"{API}/decisions/{card['id']}/{args.action}", payload)
    if command == "execute":
        require_approval(args)
        check_analysis(client, root, job, args.stage)
        # Consume this analysis before execution; a timeout needs inspection
        # and a fresh analysis, rather than an automatic repeated execution.
        local = state(root)
        del local["analyses"][args.stage]
        save_json(root / "session.json", local)
        return client.request(job_path(job, f"/stages/{args.stage}/execute"), {})
    if command == "preview":
        return preview(client, root, job, args)
    if command == "apply":
        return apply_proposal(client, root, job, args)
    if command in ("undo", "redo"):
        require_approval(args)
        return client.request(job_path(job, "/" + command), {})
    if command == "export":
        suffix = "/export/data?format=" + args.format if args.format in ("csv", "parquet") else "/export/" + args.format
        return download(client, job_path(job, suffix), args.output, args.overwrite)
    if command in ("train-plan", "compare"):
        spec = spec_from(args.spec)
        before = client.request(job_path(job, "/state"))["revision"]
        if command == "train-plan":
            result = {phase: client.request(f"{API}/ml/{phase}/{job}", spec)
                      for phase in ("split", "candidates", "tuning")}
            check_revision(client, job, before)
            return result
        require_approval(args)
        spec["selection"] = "manual"
        result = client.request(f"{API}/ml/train/session/{job}", spec)
        local = state(root)
        local["runs"][result["run_id"]] = {"job_id": job, "revision": before}
        save_json(root / "session.json", local)
        return result
    run = identifier(args.run)
    record = state(root)["runs"].get(run)
    if not record or record["job_id"] != job:
        raise SkillError("Run was not created by this workspace for the active job.")
    endpoint = f"{API}/ml/runs/{run}"
    if command == "select":
        require_approval(args)
        check_revision(client, job, record["revision"])
        return client.request(endpoint + "/select", {"model_id": args.model})
    if command in ("report", "contract"):
        return client.request(endpoint + ("/contract" if command == "contract" else ""))
    if command == "predict":
        records = read_json(args.records)
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise SkillError("Prediction input must be a JSON list of row objects.")
        return client.request(endpoint + "/predict", {"records": records})
    if command == "export-model":
        return download(client, endpoint + "/export?fmt=" + args.format, args.output, args.overwrite)
    raise SkillError("Unknown command.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, help="Persistent local runtime directory, separate from the skill ZIP.")
    p.add_argument("--job", help="Optional job UUID; otherwise use the workspace's active job.")
    p.add_argument("--timeout", type=float, default=120, help="Request/startup timeout in seconds; writes are never automatically retried.")
    commands = p.add_subparsers(dest="command", required=True)
    setup_p = commands.add_parser("setup", help="Create an environment and install the pinned package from PyPI.")
    setup_p.add_argument("--python", help="Use this interpreter instead of creating a workspace venv; may install into it.")
    setup_p.add_argument("--port", type=int)
    for name in ("start", "stop", "serve", "doctor", "use-job", "state", "history", "cards", "profile"):
        commands.add_parser(name)
    inspect_p = commands.add_parser("inspect")
    inspect_p.add_argument("--rows", type=int, default=5, choices=range(1, 201))
    upload_p = commands.add_parser("upload")
    upload_p.add_argument("--file", required=True)
    analyze_p = commands.add_parser("analyze")
    analyze_p.add_argument("--stage", required=True, choices=STAGES)
    evidence_p = commands.add_parser("evidence")
    evidence_p.add_argument("--card", required=True)
    decide_p = commands.add_parser("decide")
    decide_p.add_argument("--card", required=True)
    decide_p.add_argument("--action", required=True, choices=("approve", "skip", "drop-column", "override"))
    decide_p.add_argument("--params", help="Optional path to a JSON API decision body, e.g. action/params/reason for an override.")
    preview_p = commands.add_parser("preview")
    preview_p.add_argument("--expression", required=True)
    preview_p.add_argument("--target-column")
    apply_p = commands.add_parser("apply")
    apply_p.add_argument("--proposal", required=True)
    apply_p.add_argument("--approve", action="store_true")
    for name in ("execute", "undo", "redo"):
        q = commands.add_parser(name)
        q.add_argument("--approve", action="store_true")
        if name == "execute":
            q.add_argument("--stage", required=True, choices=STAGES)
    for name in ("train-plan", "compare"):
        q = commands.add_parser(name)
        q.add_argument("--spec", required=True, help="Path to a JSON API training specification.")
        if name == "compare":
            q.add_argument("--approve", action="store_true")
    for name in ("select", "report", "contract", "predict"):
        q = commands.add_parser(name)
        q.add_argument("--run", required=True)
        if name == "select":
            q.add_argument("--model")
            q.add_argument("--approve", action="store_true")
        if name == "predict":
            q.add_argument("--records", required=True, help="Path to a JSON list of prediction rows.")
    for name, formats in (("export", ("csv", "parquet", "audit", "pipeline")),
                          ("export-model", ("joblib", "onnx", "train_script", "forecast_html"))):
        q = commands.add_parser(name)
        q.add_argument("--format", required=True, choices=formats)
        q.add_argument("--output", required=True)
        q.add_argument("--overwrite", action="store_true")
        if name == "export-model":
            q.add_argument("--run", required=True)
    return p


def main():
    args = parser().parse_args()
    try:
        if args.timeout <= 0:
            raise SkillError("--timeout must be positive.")
        result = dispatch(args)
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (SkillError, ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
