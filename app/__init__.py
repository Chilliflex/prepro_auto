"""
PrePro Auto application package.

The one thing that runs here, before any submodule, is a Windows-only
work-around for a DLL clash. pyarrow ships its own copy of the Microsoft C++
runtime (msvcp140.dll 14.28, 2020) and pandas loads pyarrow at import; once
that old copy is in the process, PyTorch's c10.dll — built against a newer
runtime — cannot initialise (`WinError 1114`). Windows resolves a DLL by
name against what is already loaded, so loading the system's own, newer
msvcp140.dll FIRST lets both libraries share it. That is a single ctypes
call, and it runs only when PyTorch is installed (the TimesFM extra). If it
cannot (no C++ redistributable), importing torch before pandas is the
fallback. PREPRO_NO_TORCH_PRELOAD=1 turns both off — then upgrade pyarrow.

It cannot help a process that imported pandas BEFORE this package (a
notebook that does `import pandas as pd, prepro_auto`); the model status
message says what to do in that case.
"""

from __future__ import annotations


def _preload_msvc_runtime() -> str:
    """Returns what was done: 'runtime' | 'torch' | 'skipped' | 'failed'."""
    import importlib.util
    import os
    import sys

    if sys.platform != "win32" or os.environ.get("PREPRO_NO_TORCH_PRELOAD"):
        return "skipped"
    if importlib.util.find_spec("torch") is None:
        return "skipped"
    try:
        import ctypes
        root = os.environ.get("SystemRoot", r"C:\Windows")
        ctypes.WinDLL(os.path.join(root, "System32", "msvcp140.dll"))
        return "runtime"
    except OSError:
        pass
    try:
        import torch  # noqa: F401  (the import itself is the fallback)
        return "torch"
    except Exception:  # noqa: BLE001 - status() reports the real reason later
        return "failed"


PRELOAD = _preload_msvc_runtime()
