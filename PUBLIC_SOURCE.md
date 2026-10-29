# Public source archive

This archive contains the full PrePro Auto 4.0.0 application source, tests,
developer scripts, SDK, Agensi skill source, documentation and curated examples.
It has no Git history, credentials, local sessions, private runtime data,
virtual environments, generated model files or prebuilt distribution archives.
Notebook outputs and execution counts are cleared in this copy.

## Development setup

Use Python 3.10 or newer. From the extracted project directory:

```text
python -m venv .venv
```

Activate .venv (Windows CMD: `.venv\Scripts\activate`; macOS/Linux:
`source .venv/bin/activate`), then run:

```text
python -m pip install -e ".[dev]"
prepro_auto
```

Open the printed workbench URL. The local SQLite workflow needs no AI key.
Run `python -m pytest` for Python tests. Frontend tests use Node's test runner;
see PUBLISHING.md for the explicit commands. Optional-model tests may require
extra dependencies. See integrations/agensi/README.md for its separate tests.

## Building

```text
python -m build
python integrations/agensi/build_skill.py
```

Building does not publish anything. The included publishing guide uses example
paths under C:\projects; adapt them to your checkout. Published PyPI filenames
cannot be replaced with changed files under the same version.

## Optional Docker configuration

The public copy requires POSTGRES_PASSWORD and MINIO_ROOT_PASSWORD to be set
locally before using Docker Compose. Choose a URL-safe database password because
it is included in the database connection URL. These values are not provided
in the archive. The .env.example contains placeholders only.

Documentation generators write to outputs/guides rather than a personal path.
Historical guide content and demo media may show earlier UI versions. The
existing SECURITY.md describes the application's local single-user boundary.

The legacy SDK identifiers with embedded spaces were corrected to PreProAuto
and PreProAutoError in this archive copy so its Python modules parse.
