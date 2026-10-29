"""
The model port. Everything in app.foundation and the forecast service talks to
a ForecastModel; only timesfm_adapter.py knows what TimesFM is. That is what
lets the whole pipeline — readiness, windows, scoring, storage, export, the
tab — run and be tested on a machine with no PyTorch and no 800 MB checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

# Quantile levels a model returns, in this order. TimesFM 2.5 emits deciles;
# any other implementation must map onto the same nine so coverage and the
# q10–q90 band mean one thing everywhere.
QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MIN_CONTEXT = 32       # TimesFM's input patch: fewer points than this is not a context


class ModelUnavailable(RuntimeError):
    """The model cannot be used on this machine, and the message says why —
    the optional extra is not installed, the weights are not cached in offline
    mode, RAM is short. Callers show the reason; they never guess."""


@dataclass(frozen=True)
class ModelInfo:
    model_id: str                 # e.g. google/timesfm-2.5-200m-pytorch
    revision: str                 # the exact checkpoint commit that ran
    device: str                   # cpu | cuda
    max_context: int
    max_horizon: int
    licence: str
    config: dict = field(default_factory=dict)


@runtime_checkable
class ForecastModel(Protocol):
    @property
    def info(self) -> ModelInfo: ...

    def forecast(self, contexts: list[np.ndarray], horizon: int
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast every context `horizon` steps ahead in ONE call.

        contexts: each a 1-D float array of the most recent history, oldest
                  first, at least MIN_CONTEXT long and free of NaN — the
                  caller has already refused or masked anything else.
        returns:  (point, quantiles) with point.shape == (n, horizon) and
                  quantiles.shape == (n, horizon, 9), the nine QUANTILES in
                  order. point is the model's median forecast.
        """
        ...
