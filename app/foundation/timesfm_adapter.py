"""
The one file that imports TimesFM.

TimesFM 2.5 (google/timesfm-2.5-200m-pytorch, 200M parameters, Apache-2.0)
behind the ForecastModel port. Everything the library does silently is made
explicit here or refused before the call:

  * the checkpoint REVISION is pinned in settings and recorded on every
    result, so an upstream update can never change a forecast unnoticed;
  * the horizon is checked against the compiled maximum (the library raises
    a bare ValueError deep in decode; the message here says what to change);
  * the quantile layout is translated: TimesFM returns 10 slots per step with
    index 0 = the mean and 1..9 = q10..q90 — the port's nine QUANTILES are
    slots 1..9, and the point forecast is the model's median;
  * one model per process, loaded once behind a lock; loading needs
    ~1.5 GB of RAM and is refused, with both numbers, when free RAM is short.

TimesFM 3.0 is NOT wired in: its weights are released under the TimesFM
Non-Commercial License (non-commercial, non-production use only), and a
forecast that feeds a plant's schedule is production use.
"""

from __future__ import annotations

import importlib.util
import math
import threading
import time

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from .port import MIN_CONTEXT, ModelInfo, ModelUnavailable

log = get_logger(__name__)

LICENCE = "Apache-2.0 (weights: google/timesfm-2.5-200m-pytorch)"
INSTALL_HINT = 'pip install "prepro-auto[timesfm]"'
RAM_NEEDED_GB = 2.5              # ~1.5 GB for the model + headroom
_PATCH_IN, _PATCH_OUT = 32, 128  # TimesFM 2.5 input / output patch lengths

_LOCK = threading.Lock()
_MODEL: "TimesFMModel | None" = None


def _have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def status() -> dict:
    """Installed or not, and why; versions, device, cached weights, licence.
    Never loads the model."""
    out: dict = {
        "model_id": settings.TIMESFM_MODEL_ID,
        "revision": settings.TIMESFM_REVISION or None,
        "licence": LICENCE,
        "installed": False, "reason": None,
        "timesfm_version": None, "torch_version": None,
        "device": None, "weights_cached": None,
        "offline": bool(settings.TIMESFM_OFFLINE),
        "max_context_setting": settings.TIMESFM_MAX_CONTEXT or None,
        "install_hint": INSTALL_HINT,
    }
    if not _have("timesfm"):
        out["reason"] = "the timesfm package is not installed in the Python this server runs from"
        return out
    if not _have("torch"):
        out["reason"] = "PyTorch is not installed in the Python this server runs from"
        return out
    try:
        import importlib.metadata as md
        out["timesfm_version"] = md.version("timesfm")
        out["torch_version"] = md.version("torch")
    except Exception:  # noqa: BLE001 - versions are informational
        pass
    try:
        timesfm = _import_timesfm()
        if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
            out["reason"] = ("this timesfm release does not export the 2.5 "
                             "model class (TimesFM_2p5_200M_torch) — pin "
                             "timesfm>=2.0.2,<4")
            return out
    except Exception as e:  # noqa: BLE001 - report, never crash the status
        out["reason"] = _explain_import_error("timesfm", e)
        return out
    try:
        torch = _import_torch()
        out["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception as e:  # noqa: BLE001
        out["reason"] = _explain_import_error("torch", e)
        return out
    out["weights_cached"] = _weights_cached()
    out["installed"] = True
    out["loaded"] = _MODEL is not None
    if out["offline"] and out["weights_cached"] is False:
        out["reason"] = ("TIMESFM_OFFLINE is set but the pinned weights are "
                         "not in the Hugging Face cache — download them on a "
                         "connected machine first")
        out["installed"] = False
    return out


def _import_timesfm():
    import timesfm
    return timesfm


def _import_torch():
    import torch
    return torch


def _explain_import_error(what: str, e: Exception) -> str:
    """A failed import, in words that say what to do. The Windows DLL clash
    gets its own message because the generic one ("DLL initialization
    routine failed") sends people to reinstall the package, which does not
    help: the clash is with pyarrow's bundled msvcp140.dll loaded before
    PyTorch (pandas imports pyarrow)."""
    text = str(e)
    if "1114" in text or "c10.dll" in text:
        return (f"{what} imported, but PyTorch's c10.dll failed to initialise "
                f"(WinError 1114). On Windows this happens when pyarrow's bundled "
                f"msvcp140.dll was loaded before PyTorch — pandas loads pyarrow. "
                f"PrePro Auto loads the system's newer runtime first when it is "
                f"imported before pandas (the server does; a notebook must "
                f"`import prepro_auto` before `import pandas`). Otherwise upgrade "
                f"pyarrow: `pip install -U pyarrow`. Detail: {text}")
    return f"{what} failed to import: {text}"


def _weights_cached() -> bool | None:
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir(settings.TIMESFM_CACHE_DIR or None)
    except Exception:  # noqa: BLE001 - no cache dir yet, or the API moved
        return None
    for repo in info.repos:
        if repo.repo_id != settings.TIMESFM_MODEL_ID:
            continue
        want = settings.TIMESFM_REVISION
        if not want:
            return True
        return any(rev.commit_hash.startswith(want) for rev in repo.revisions)
    return False


def default_max_context() -> int:
    """Fixed per installation: 16,384 on a GPU, 4,096 on a CPU (a judgement
    call — 4,096 points at 15 min is 42.7 days and keeps a CPU pass in
    minutes, not hours). Overridable with TIMESFM_MAX_CONTEXT."""
    if settings.TIMESFM_MAX_CONTEXT:
        return int(settings.TIMESFM_MAX_CONTEXT)
    try:
        import torch
        return 16_384 if torch.cuda.is_available() else 4_096
    except Exception:  # noqa: BLE001
        return 4_096


class TimesFMModel:
    """ForecastModel over TimesFM 2.5. Construct through get_model()."""

    def __init__(self):
        st = status()
        if not st["installed"]:
            raise ModelUnavailable(st["reason"])
        try:
            import psutil
            free_gb = psutil.virtual_memory().available / 2 ** 30
            if free_gb < RAM_NEEDED_GB:
                raise ModelUnavailable(
                    f"{free_gb:.1f} GB of RAM is free; loading TimesFM needs "
                    f"about {RAM_NEEDED_GB:.1f} GB (the model alone is ~1.5 GB)")
        except ImportError:
            pass
        import timesfm
        import torch

        self._timesfm = timesfm
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.perf_counter()
        kw = {"torch_compile": bool(settings.TIMESFM_COMPILE)}
        if settings.TIMESFM_REVISION:
            kw["revision"] = settings.TIMESFM_REVISION
        if settings.TIMESFM_CACHE_DIR:
            kw["cache_dir"] = settings.TIMESFM_CACHE_DIR
        if settings.TIMESFM_OFFLINE:
            kw["local_files_only"] = True
        try:
            self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                settings.TIMESFM_MODEL_ID, **kw)
        except Exception as e:  # noqa: BLE001 - every load failure is one message
            raise ModelUnavailable(
                f"could not load {settings.TIMESFM_MODEL_ID}"
                f"{' @ ' + settings.TIMESFM_REVISION if settings.TIMESFM_REVISION else ''}: "
                f"{e}") from e
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self._revision = self._resolve_revision()
        self._compiled: tuple[int, int] | None = None   # (max_context, max_horizon)
        self._max_context = default_max_context()
        self._max_horizon = 0
        log.info(f"TimesFM 2.5 loaded on {self._device} in {self.load_seconds}s "
                 f"(revision {self._revision})")

    def _resolve_revision(self) -> str:
        """The commit that actually loaded — the pin if one is set, else the
        cached snapshot's hash, so the result names a real checkpoint."""
        if settings.TIMESFM_REVISION:
            return settings.TIMESFM_REVISION
        try:
            from huggingface_hub import scan_cache_dir
            for repo in scan_cache_dir(settings.TIMESFM_CACHE_DIR or None).repos:
                if repo.repo_id == settings.TIMESFM_MODEL_ID and repo.revisions:
                    revs = sorted(repo.revisions, key=lambda r: r.last_modified)
                    return revs[-1].commit_hash
        except Exception:  # noqa: BLE001
            pass
        return "unpinned"

    def _ensure_compiled(self, horizon: int) -> None:
        # max_horizon must be a multiple of the output patch; grow it to the
        # request and recompile only when a bigger horizon than before comes.
        want_h = max(_PATCH_OUT, math.ceil(horizon / _PATCH_OUT) * _PATCH_OUT)
        ctx = math.ceil(self._max_context / _PATCH_IN) * _PATCH_IN
        if self._compiled == (ctx, want_h):
            return
        fc = self._timesfm.ForecastConfig(
            max_context=ctx, max_horizon=want_h,
            normalize_inputs=True,
            per_core_batch_size=int(settings.TIMESFM_BATCH_SIZE or 8),
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
        self._model.compile(fc)
        self._compiled = (ctx, want_h)
        self._max_horizon = want_h

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id=settings.TIMESFM_MODEL_ID, revision=self._revision,
            device=self._device, max_context=self._max_context,
            max_horizon=self._max_horizon or _PATCH_OUT, licence=LICENCE,
            config={"normalize_inputs": True, "use_continuous_quantile_head": True,
                    "force_flip_invariance": True, "infer_is_positive": True,
                    "fix_quantile_crossing": True,
                    "torch_compile": bool(settings.TIMESFM_COMPILE),
                    "per_core_batch_size": int(settings.TIMESFM_BATCH_SIZE or 8),
                    "load_seconds": self.load_seconds})

    def forecast(self, contexts, horizon):
        if horizon < 1:
            raise ValueError("horizon must be at least 1 step.")
        if horizon > 1024:
            raise ValueError("TimesFM 2.5's continuous quantile head supports "
                             "horizons up to 1,024 steps.")
        clean = []
        for i, c in enumerate(contexts):
            a = np.asarray(c, dtype=float)
            if len(a) < MIN_CONTEXT:
                raise ValueError(f"context {i} has {len(a)} points; TimesFM "
                                 f"needs at least {MIN_CONTEXT}.")
            if not np.isfinite(a).all():
                # The library would interpolate silently. The service masks
                # or refuses before we get here; this is the last guard.
                raise ValueError(f"context {i} contains missing values.")
            clean.append(a[-self._max_context:])
        with _LOCK:
            self._ensure_compiled(horizon)
            # forecast() pads ITS OWN inputs list to the batch size in place —
            # hand it a copy so the caller's list is not mutated.
            point, quant = self._model.forecast(horizon=horizon, inputs=list(clean))
        point = np.asarray(point, dtype=float)[:, :horizon]
        quant = np.asarray(quant, dtype=float)[:, :horizon, :]
        if quant.shape[-1] != 10:
            raise RuntimeError(f"unexpected quantile layout {quant.shape} — "
                               f"expected 10 slots (mean + q10..q90)")
        return quant[:, :, 5], quant[:, :, 1:10]     # median as the point


def get_model() -> TimesFMModel:
    """One model per process. The first call loads (and may download)."""
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            _MODEL = TimesFMModel()
        return _MODEL
