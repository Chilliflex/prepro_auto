"""
The Windows DLL clash between pyarrow's bundled msvcp140.dll (14.28) and
PyTorch's c10.dll (WinError 1114): the package loads the system's newer C++
runtime before pandas can pull pyarrow in, and the adapter's status names
the clash and the fix instead of "reinstall the package".
"""

import importlib.util
import os
import sys

import pytest

import app as app_pkg
from app.foundation import timesfm_adapter as A


class TestPreload:
    def test_guards(self, monkeypatch):
        """Nothing happens off Windows, without torch, or when switched off."""
        monkeypatch.setenv("PREPRO_NO_TORCH_PRELOAD", "1")
        assert app_pkg._preload_msvc_runtime() == "skipped"
        monkeypatch.delenv("PREPRO_NO_TORCH_PRELOAD")
        monkeypatch.setattr(sys, "platform", "linux")
        assert app_pkg._preload_msvc_runtime() == "skipped"
        monkeypatch.setattr(sys, "platform", "win32")
        real = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda n, *a, **k: None if n in app_pkg._NEEDS_NEW_RUNTIME
                            else real(n, *a, **k))
        assert app_pkg._preload_msvc_runtime() == "skipped"

    def test_loads_the_system_runtime_by_name_first(self, monkeypatch):
        """On Windows with torch present, the FIRST thing loaded is the
        system's msvcp140.dll — not torch, which would cost ~250 MB."""
        import ctypes
        loaded = []
        monkeypatch.setattr(sys, "platform", "win32")
        real = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda n, *a, **k: object() if n == "torch" else real(n, *a, **k))
        monkeypatch.setenv("SystemRoot", r"C:\Windows")
        monkeypatch.setattr(ctypes, "WinDLL", lambda p: loaded.append(p), raising=False)
        assert app_pkg._preload_msvc_runtime() == "runtime"
        assert loaded == [os.path.join(r"C:\Windows", "System32", "msvcp140.dll")]

    def test_falls_back_to_importing_torch_when_the_runtime_is_missing(self, monkeypatch):
        import ctypes
        monkeypatch.setattr(sys, "platform", "win32")
        real = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda n, *a, **k: object() if n == "torch" else real(n, *a, **k))

        def no_dll(p):
            raise OSError("not found")
        monkeypatch.setattr(ctypes, "WinDLL", no_dll, raising=False)
        out = app_pkg._preload_msvc_runtime()
        # imported the library, or reported that it could not
        assert out in (*app_pkg._NEEDS_NEW_RUNTIME, "failed")

    def test_preload_runs_before_any_submodule(self):
        import re
        src = open(app_pkg.__file__, encoding="utf-8").read()
        assert src.rstrip().endswith("PRELOAD = _preload_msvc_runtime()")
        # no real import of pandas/pyarrow may precede the preload (the docstring
        # may mention them; a statement may not)
        assert not re.search(r"^\s*(import|from)\s+(pandas|pyarrow)\b", src, re.M)
        assert app_pkg.PRELOAD in ("runtime", "skipped", "failed", *app_pkg._NEEDS_NEW_RUNTIME)

    @pytest.mark.skipif(sys.platform != "win32" or importlib.util.find_spec("torch") is None,
                        reason="the clash is Windows + torch only")
    def test_on_this_machine_the_runtime_path_was_taken(self):
        assert app_pkg.PRELOAD == "runtime"


class TestStatusExplainsTheClash:
    def test_winerror_1114_names_pyarrow_and_the_fix(self, monkeypatch):
        def boom():
            raise OSError('[WinError 1114] A dynamic link library (DLL) initialization '
                          'routine failed. Error loading "...\\torch\\lib\\c10.dll" or one '
                          'of its dependencies.')
        monkeypatch.setattr(A, "_have", lambda mod: True)
        monkeypatch.setattr(A, "_import_timesfm", boom)
        st = A.status()
        assert st["installed"] is False
        assert "pyarrow" in st["reason"] and "pip install -U pyarrow" in st["reason"]
        assert "before pandas" in st["reason"] and "WinError 1114" in st["reason"]

    def test_other_import_errors_stay_plain(self, monkeypatch):
        def boom():
            raise ImportError("No module named 'einshape'")
        monkeypatch.setattr(A, "_have", lambda mod: True)
        monkeypatch.setattr(A, "_import_timesfm", boom)
        st = A.status()
        assert st["reason"] == "timesfm failed to import: No module named 'einshape'"
