"""Build docs/PROJECT_REFERENCE.md from the checked-in Python source.

Run from the repository root:
    python scripts/generate_project_reference.py

The generated function inventory intentionally includes private helpers: they
are part of the maintenance surface even though they are not public API.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "PROJECT_REFERENCE.md"
SOURCE_DIRS = (
    ROOT / "app", ROOT / "prepro_auto", ROOT / "scripts",
    ROOT / "sdk" / "prepro_auto_client", ROOT / "tests",
)

MODULE_PURPOSES = {
    "app.api.routes": "HTTP endpoint modules: validate request bodies, map errors to HTTP responses, and call services.",
    "app.api": "HTTP boundary: validates requests and delegates to services.",
    "app.core": "Application configuration, logging, and resource limits.",
    "app.db": "SQLAlchemy engine/session lifecycle.",
    "app.models": "Persistent database entities and their relationships.",
    "app.preprocessing": "Pure data profiling, cleaning, type, and time-series algorithms.",
    "app.services": "Application workflows: storage, versions, decisions, exports, and integrations.",
    "app.ml": "Leakage-safe training, forecasting, evaluation, and model export.",
    "app.web": "Browser workbench assets; workbench.html is the complete UI.",
    "app.workers": "Optional Celery background-task entry points.",
    "app.main": "FastAPI application assembly, lifecycle, and web-asset routes.",
    "prepro_auto": "Public Python package: CLI, notebook session and ML wrappers.",
    "scripts": "Maintenance and documentation-generation utilities, not runtime package code.",
    "sdk.prepro_auto_client": "Small Python client SDK for calling the REST API.",
    "tests": "Automated regression and safety tests; test methods specify expected behaviour.",
}

NON_PYTHON_FOLDERS = {
    "docs": "User and developer documentation, reference data, screenshots, and guides.",
    "examples": "Runnable examples and demonstration notebooks/media.",
    "app/web": "Browser UI assets. `workbench.html` contains the browser controller and `vendor/` contains the offline Plotly bundle.",
    "sdk": "SDK packaging metadata and example caller.",
}

TOP_LEVEL_FILES = {
    "README.md": "Public installation, quickstart, and product guide.",
    "ROADMAP.md": "Delivered and planned product work.",
    "CHANGELOG.md": "User-visible change history.",
    "pyproject.toml": "Package metadata, dependencies, extras, console command, and bundled assets.",
    "requirements.txt": "Compatibility dependency list for local development.",
    "Dockerfile": "Container image build instructions.",
    "docker-compose.yml": "Optional multi-container local deployment.",
    "pytest.ini": "Pytest discovery and test settings.",
    "MANIFEST.in": "Files included in source distributions.",
    "examples/notebook_example.py": "Runnable notebook-style usage example.",
}


def annotation(node: ast.AST | None) -> str:
    return ast.unparse(node) if node is not None else "Any"


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = []
    positional = [*node.args.posonlyargs, *node.args.args]
    defaults = [None] * (len(positional) - len(node.args.defaults)) + list(node.args.defaults)
    for arg, default in zip(positional, defaults):
        text = f"{arg.arg}: {annotation(arg.annotation)}"
        if default is not None:
            text += f" = {ast.unparse(default)}"
        args.append(text)
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}: {annotation(node.args.vararg.annotation)}")
    elif node.args.kwonlyargs:
        args.append("*")
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        text = f"{arg.arg}: {annotation(arg.annotation)}"
        if default is not None:
            text += f" = {ast.unparse(default)}"
        args.append(text)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}: {annotation(node.args.kwarg.annotation)}")
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return f"{prefix}{node.name}({', '.join(args)}) -> {annotation(node.returns)}"


def inferred_output(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if node.returns is not None:
        return annotation(node.returns)
    returns = [n for n in ast.walk(node) if isinstance(n, ast.Return) and n.value is not None]
    if not returns:
        return "None / side effect"
    kinds = set()
    for item in returns:
        value = item.value
        if isinstance(value, ast.Dict): kinds.add("dict payload")
        elif isinstance(value, (ast.List, ast.Tuple, ast.Set)): kinds.add(type(value).__name__.lower())
        elif isinstance(value, ast.Constant): kinds.add(type(value.value).__name__)
        elif isinstance(value, ast.Call): kinds.add("constructed/called value")
        else: kinds.add("computed value")
    return ", ".join(sorted(kinds))


def process_summary(node: ast.AST, fallback: str) -> str:
    doc = ast.get_docstring(node, clean=True)
    if doc:
        return re.sub(r"\s+", " ", doc).split(". ")[0].strip() + "."
    return fallback


def role_from_name(name: str, *, private: bool = False) -> str:
    """Give undocumented helpers a useful, intentionally conservative role."""
    bare = name.split(".")[-1].lstrip("_")
    lowered = bare.lower()
    prefixes = (
        ("load", "Loads the required data or persisted state for this workflow."),
        ("read", "Reads and normalizes input data or persisted state."),
        ("get", "Retrieves a computed or stored value for the caller."),
        ("list", "Collects and returns the available records or options."),
        ("build", "Builds the payload, transformer, chart, or artifact used by the next layer."),
        ("make", "Constructs a configured value for the surrounding workflow."),
        ("create", "Creates and persists or returns a new domain object."),
        ("save", "Persists the supplied value or artifact."),
        ("write", "Writes the supplied content to its destination."),
        ("delete", "Removes the requested persisted object or record."),
        ("apply", "Applies the requested transformation or state change."),
        ("execute", "Runs the requested workflow stage and returns its result."),
        ("validate", "Checks inputs and raises or returns a clear validation result."),
        ("detect", "Analyzes data for the named condition and reports measured evidence."),
        ("scan", "Analyzes the input and returns detected candidates or warnings."),
        ("profile", "Computes descriptive statistics and quality signals from the data."),
        ("plan", "Derives a data-informed plan without applying it."),
        ("suggest", "Derives data-informed recommendations without changing data."),
        ("train", "Fits the requested model workflow on the supplied training data."),
        ("predict", "Runs the fitted pipeline and returns predictions."),
        ("evaluate", "Computes evaluation results from predictions and held-out data."),
        ("score", "Computes the named score from measured inputs."),
        ("render", "Builds presentation-ready content or a response payload."),
        ("draw", "Builds chart-ready data or a visual representation."),
        ("export", "Serializes the selected data or model into an export format."),
        ("emit", "Generates output code or text for an export."),
        ("parse", "Parses external input into an internal representation."),
        ("normalize", "Normalizes input into the representation expected downstream."),
        ("resolve", "Resolves configuration or a reference to its concrete value."),
        ("is_", "Answers the named yes/no condition."),
        ("has_", "Answers whether the named condition is present."),
    )
    for prefix, summary in prefixes:
        if lowered.startswith(prefix):
            return summary
    scope = "Private helper used by this module's workflow." if private else "Supporting operation used by this module's workflow."
    return scope


def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__": parts.pop()
    return ".".join(parts)


def input_summary(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = [a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs] if a.arg not in {"self", "cls"}]
    return ", ".join(names) if names else "No external arguments"


def walk_defs(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield "function", node.name, node
        elif isinstance(node, ast.ClassDef):
            yield "class", node.name, node
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield "method", f"{node.name}.{child.name}", child


def route_lines(tree: ast.Module) -> list[str]:
    found = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            call = dec if isinstance(dec, ast.Call) else None
            func = call.func if call else dec
            if isinstance(func, ast.Attribute) and func.attr.lower() in {"get", "post", "put", "patch", "delete"}:
                path = ast.unparse(call.args[0]) if call and call.args else '"?"'
                found.append(f"`{func.attr.upper()} {path}` → `{node.name}`")
    return found


def main() -> None:
    files = sorted(p for base in SOURCE_DIRS for p in base.rglob("*.py") if "__pycache__" not in p.parts)
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        name = module_name(path)
        group = next((key for key in MODULE_PURPOSES if name == key or name.startswith(key + ".")), name)
        grouped[group].append(path)

    lines = [
        "# PrePro Auto — Project Reference",
        "",
        "> Generated from the checked-in source. Refresh after changing Python code with `python scripts/generate_project_reference.py`.",
        "",
        "## How the project works",
        "",
        "```text",
        "Browser / notebook / CLI",
        "        |",
        "FastAPI routes (app/api/routes) -> services (app/services) -> preprocessing / ML engines",
        "        |                                  |",
        "SQLite metadata + local storage       versioned Parquet snapshots + exported artifacts",
        "```",
        "",
        "### Core data contracts",
        "",
        "- **Raw upload**: the original file, retained so strict training and reproducible exports can start from source data.",
        "- **Active snapshot**: the current DataFrame version; the UI and `Session.df` both read this.",
        "- **Decision / transformation log**: an approved action with its parameters and source snapshot version.",
        "- **Recipe**: an unfitted, leakage-safe transformation plan rebuilt from the log for model training.",
        "- **Model artifact**: one fitted sklearn pipeline plus metadata, so inference receives raw feature records and applies identical preprocessing.",
        "",
        "## Folder map",
        "",
        "### Repository root",
        "",
        *[f"- `{path}` — {purpose}" for path, purpose in TOP_LEVEL_FILES.items() if (ROOT / path).exists()],
        "",
    ]
    for group, paths in grouped.items():
        lines.extend([f"### `{group.replace('.', '/')}/`", "", MODULE_PURPOSES.get(group, "Supporting package."), ""])
        for path in paths:
            lines.append(f"- `{path.relative_to(ROOT).as_posix()}`")
        lines.append("")

    lines.extend(["### Supporting files and assets", ""])
    for folder, purpose in NON_PYTHON_FOLDERS.items():
        folder_path = ROOT / folder
        if not folder_path.exists():
            continue
        lines.extend([f"#### `{folder}/`", "", purpose, ""])
        for item in sorted(p for p in folder_path.rglob("*") if p.is_file() and p.suffix != ".py"):
            lines.append(f"- `{item.relative_to(ROOT).as_posix()}`")
        lines.append("")

    lines.extend(["## Module and callable reference", ""])
    for group, paths in grouped.items():
        lines.extend([f"### {group}", "", MODULE_PURPOSES.get(group, "Supporting package."), ""])
        for path in paths:
            text = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                lines.extend([
                    f"#### `{path.relative_to(ROOT).as_posix()}`", "",
                    f"**Maintenance warning:** this file could not be parsed as Python: `{exc.msg}` at line {exc.lineno}. Its callable inventory is unavailable until that syntax error is fixed.",
                    "",
                ])
                continue
            lines.extend([f"#### `{path.relative_to(ROOT).as_posix()}`", "", process_summary(tree, "Module implementation."), ""])
            routes = route_lines(tree)
            if routes:
                lines.extend(["**HTTP endpoints**", "", *[f"- {r}" for r in routes], ""])
            definitions = list(walk_defs(tree))
            if not definitions:
                lines.extend(["No functions or classes; package marker or constants only.", ""])
                continue
            lines.extend(["| Callable | Inputs | Output | Processing responsibility |", "|---|---|---|---|"])
            for kind, name, node in definitions:
                if kind == "class":
                    role = process_summary(node, "Groups related data and behaviour.")
                    lines.append(f"| `{name}` (class) | Constructor fields / methods below | Instance | {role} |")
                else:
                    role = process_summary(node, role_from_name(name, private=name.split(".")[-1].startswith("_")))
                    lines.append(f"| `{name}` | `{input_summary(node)}` | `{inferred_output(node)}` | {role} |")
            lines.extend(["", "**Signatures**", ""])
            for kind, name, node in definitions:
                if kind != "class":
                    lines.append(f"- `{signature(node)}`")
            lines.append("")
    lines.extend([
        "## Updating safely",
        "",
        "1. Keep routes thin: validation and HTTP status codes belong in `app/api/routes`; workflows belong in `app/services`; algorithms belong in `app/preprocessing` or `app/ml`.",
        "2. Write a new active snapshot after any DataFrame mutation. Do not mutate an old snapshot in place.",
        "3. Record every executable UI action in the transformation log; strict training and pipeline export depend on its order.",
        "4. For model work, derive all decisions from the training partition. Keep preprocessing inside the sklearn pipeline and touch the held-out test partition only for the selected champion.",
        "5. Add or update tests beside the affected behaviour under `tests/`, then regenerate this reference.",
        "",
    ])
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} for {len(files)} modules.")


if __name__ == "__main__":
    main()
