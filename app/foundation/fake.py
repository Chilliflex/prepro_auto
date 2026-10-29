"""
A stand-in ForecastModel with no dependencies: seasonal-naive point forecasts
and a symmetric band around them. It exists so the service, the routes, the
store integration and the tab can be exercised end to end — and so a test can
record exactly which contexts it was handed and prove that none of them
reached past its window's origin.

It is never offered to a user as a forecaster.
"""

from __future__ import annotations

import numpy as np

from .port import ModelInfo, QUANTILES


class FakeModel:
    def __init__(self, season: int = 96, max_context: int = 4096,
                 max_horizon: int = 1024):
        self.season = season
        self.calls: list[dict] = []       # what forecast() was asked for
        self._info = ModelInfo(
            model_id="fake/seasonal-naive", revision="none", device="cpu",
            max_context=max_context, max_horizon=max_horizon,
            licence="test double — not a forecaster",
            config={"season": season})

    @property
    def info(self) -> ModelInfo:
        return self._info

    def forecast(self, contexts, horizon):
        self.calls.append({"n": len(contexts), "horizon": horizon,
                           "lengths": [int(len(c)) for c in contexts],
                           "contexts": [np.array(c, dtype=float) for c in contexts]})
        n = len(contexts)
        point = np.zeros((n, horizon))
        for i, c in enumerate(contexts):
            c = np.asarray(c, dtype=float)
            m = self.season if len(c) >= self.season else len(c)
            for h in range(horizon):
                point[i, h] = c[len(c) - m + (h % m)]
            point[i] = np.nan_to_num(point[i], nan=float(np.nanmean(c)))
        spread = np.maximum(np.nanstd(np.array([np.nanstd(c) for c in contexts])), 1e-6)
        q = np.zeros((n, horizon, len(QUANTILES)))
        for j, qq in enumerate(QUANTILES):
            q[:, :, j] = point + (qq - 0.5) * 2 * spread
        return point, q
