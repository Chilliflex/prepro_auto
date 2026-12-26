"""
PrePro Auto application package.

The one thing that runs here, before any submodule, is a Windows-only
work-around for a DLL clash. pyarrow ships its own copy of the Microsoft C++
runtime (msvcp140.dll 14.28, 2020) and pandas loads pyarrow at import; once
that old copy is in the process, PyTorch's c10.dll — built against a newer
runtime — cannot initialise (`WinError 1114`). Windows resolves a DLL by
name against what is already loaded, so loading the system's own, newer
msvcp140.dll FIRST lets both libraries share it. That is a single ctypes
call, and it runs only when PyTorch is installed (the TimesFM extra) or
LightGBM is (the ml extra): LightGBM built against the newer runtime fails the
same way, with an access violation on its first training call. If the call
cannot run (no C++ redistributable), importing the library before pandas is
the fallback. PREPRO_NO_TORCH_PRELOAD=1 turns both off — then upgrade pyarrow.

It cannot help a process that imported pandas BEFORE this package (a
notebook that does `import pandas as pd, prepro_auto`); the model status
message says what to do in that case.
"""

from __future__ import annotations


# Libraries that need the newer C++ runtime loaded before pyarrow's copy.
_NEEDS_NEW_RUNTIME = ("torch", "lightgbm")


def _preload_msvc_runtime() -> str:
    """Returns what was done: 'runtime' | 'torch' | 'lightgbm' | 'skipped' | 'failed'."""
    import importlib.util
    import os
    import sys

    if sys.platform != "win32" or os.environ.get("PREPRO_NO_TORCH_PRELOAD"):
        return "skipped"
    present = [m for m in _NEEDS_NEW_RUNTIME if importlib.util.find_spec(m) is not None]
    if not present:
        return "skipped"
    try:
        import ctypes
        root = os.environ.get("SystemRoot", r"C:\Windows")
        ctypes.WinDLL(os.path.join(root, "System32", "msvcp140.dll"))
        return "runtime"
    except OSError:
        pass
    try:
        importlib.import_module(present[0])   # the import itself is the fallback
        return present[0]
    except Exception:  # noqa: BLE001 - status() reports the real reason later
        return "failed"


PRELOAD = _preload_msvc_runtime()
