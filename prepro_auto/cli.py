"""
Command-line entry point for PrePro Auto.

After `pip install prepro_auto`, users can start the web workbench with:

    prepro_auto            # starts the server on http://127.0.0.1:8000
    prepro_auto --port 9000
    prepro_auto --host 0.0.0.0 --port 8000

For notebook use, no CLI is needed — just `import prepro_auto; prepro_auto.launch(df)`.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="prepro_auto",
        description="Start the PrePro Auto web workbench (local data-preprocessing UI).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes (dev)")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        raise SystemExit("uvicorn is required to run the web workbench. Install with: pip install prepro_auto")

    print(f"Starting PrePro Auto workbench at http://{args.host}:{args.port}/workbench")
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
