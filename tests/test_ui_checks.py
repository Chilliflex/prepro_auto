"""
Run the Node-based workbench UI checks as part of the suite.

The checks (tests/ui/ts_ui_checks.js) execute the page's real stage-list JS
under Node and structurally assert the time-series panels; they need no
browser and no server. Skipped — visibly, not silently — when Node is not
installed.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_UI = Path(__file__).parent / "ui"


def _run(script: Path):
    p = subprocess.run(["node", str(script)], capture_output=True,
                       text=True, timeout=120)
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.stdout.write(p.stderr)
    assert p.returncode == 0, f"{script.name} failed — output above"
    assert "0 failed" in p.stdout


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not installed — UI checks not run")
def test_workbench_ui_checks():
    """Time-series panels + the expression tab's inspect→approve flow."""
    _run(_UI / "ts_ui_checks.js")


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not installed — UI checks not run")
def test_visualize_chart_checks():
    """The Visualize/metrics chart code, executed against a stubbed Plotly —
    plus a parse check over the whole page script."""
    _run(_UI / "viz_plotly_checks.js")


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not installed — UI checks not run")
def test_theme_contrast_checks():
    """WCAG contrast for every token pair the page paints, in both themes,
    plus adjacent-pair separation for the two categorical chart palettes."""
    _run(_UI / "theme_contrast.js")


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not installed — UI checks not run")
def test_expression_decision_checks():
    """The Expression tab's real renderers: every result ends with an explicit
    approve-or-decline, and approval only sits next to a visible before/after."""
    _run(_UI / "expr_decision_checks.js")


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not installed — UI checks not run")
def test_timesfm_ui_checks():
    """The Forecast · TimesFM tab and the store comparison chart: real
    renderers against fixtures — every result ends with export/issue/discard,
    the dataset is never a destination, negative skill stays negative."""
    _run(_UI / "timesfm_ui_checks.js")
