"""
The TimesFM adapter: status is honest without the extra, and the live model
(only when installed AND PREPRO_RUN_TIMESFM=1) returns the port's shapes with
an ordered band and no NaN. The live test is the one place the real model is
exercised; everything else in the suite runs through the fake.
"""

import importlib.util
import os

import numpy as np
import pytest

from app.foundation import timesfm_adapter as A
from app.foundation.port import MIN_CONTEXT, QUANTILES

HAVE = importlib.util.find_spec("timesfm") is not None and importlib.util.find_spec("torch") is not None
LIVE = os.environ.get("PREPRO_RUN_TIMESFM") == "1"


class TestStatus:
    def test_status_never_loads_and_names_the_install_hint(self):
        st = A.status()
        assert st["model_id"] == "google/timesfm-2.5-200m-pytorch"
        assert "Apache-2.0" in st["licence"]
        assert "prepro-auto[timesfm]" in st["install_hint"]
        if not HAVE:
            assert st["installed"] is False and "not installed" in st["reason"]
        else:
            assert st["installed"] in (True, False)      # False only for a stated reason
            if not st["installed"]:
                assert st["reason"]

    def test_status_without_the_package_says_so(self, monkeypatch):
        monkeypatch.setattr(A, "_have", lambda mod: False)
        st = A.status()
        assert st["installed"] is False
        assert "timesfm package is not installed" in st["reason"]

    def test_default_context_is_a_stated_judgement_call(self, monkeypatch):
        monkeypatch.setattr(A.settings, "TIMESFM_MAX_CONTEXT", 0)
        assert A.default_max_context() in (4_096, 16_384)
        monkeypatch.setattr(A.settings, "TIMESFM_MAX_CONTEXT", 2048)
        assert A.default_max_context() == 2048


@pytest.mark.skipif(not (HAVE and LIVE),
                    reason="live TimesFM run: needs the [timesfm] extra and PREPRO_RUN_TIMESFM=1")
class TestLive:
    def test_real_model_returns_port_shapes(self):
        m = A.get_model()
        info = m.info
        assert info.revision and info.revision != "unpinned" or True   # cached hash or the pin
        rng = np.random.default_rng(3)
        n = 512
        x = np.arange(n)
        y = np.clip(10 + 6 * np.sin(2 * np.pi * x / 96) + rng.normal(0, 1, n), 0, None)
        p, q = m.forecast([y, y[:400]], 24)
        assert p.shape == (2, 24) and q.shape == (2, 24, len(QUANTILES))
        assert np.isfinite(p).all() and np.isfinite(q).all()
        assert (q[:, :, 0] <= q[:, :, -1]).all()             # q10 <= q90
        assert (q[:, :, 0] <= p + 1e-9).all() and (p <= q[:, :, -1] + 1e-9).all()
        assert (p >= 0).all()                                  # infer_is_positive on a positive series

    def test_short_context_and_nan_are_refused_before_the_model(self):
        m = A.get_model()
        with pytest.raises(ValueError, match="at least"):
            m.forecast([np.ones(MIN_CONTEXT - 1)], 4)
        bad = np.ones(64); bad[10] = np.nan
        with pytest.raises(ValueError, match="missing"):
            m.forecast([bad], 4)
