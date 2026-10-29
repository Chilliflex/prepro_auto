"""
Standalone, offline chart files.

A chart the workbench draws can also leave as ONE .html file that opens in
any browser with no server and no network: the vendored Plotly bundle is
inlined, the data is embedded, and a manifest of where every number came
from sits under the chart. The same figure builder draws the chart in the
notebook path, so the file and the page cannot disagree about a series.

The palette is the workbench's light theme, exactly the values the contrast
checks signed off on — a file has no theme toggle, so it commits to one.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

_VENDOR = Path(__file__).resolve().parent.parent / "web" / "vendor" / "plotly-basic.min.js"

PALETTE = {
    "actual": "#475569", "data": "#0d9488", "ref": "#6b7280",
    "series": ["#0d9488", "#b45309", "#4f46e5", "#be123c", "#7c3aed", "#4d7c0f"],
    "band": "rgba(13,148,136,0.16)",
    "grid": "#e1e6ec", "ink": "#111620", "muted": "#667085",
    "paper": "#f5f7f9", "card": "#ffffff",
}
FONT = "'IBM Plex Sans','Segoe UI',system-ui,sans-serif"


def _axis(title: str) -> dict:
    return {"gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"],
            "linecolor": PALETTE["grid"],
            "title": {"text": title, "font": {"size": 12, "color": PALETTE["muted"]}},
            "tickfont": {"size": 11, "color": PALETTE["muted"]}}


def actual_vs_predicted_figure(t: list, actual: list, series: list[dict],
                               persistence: list | None, y_title: str,
                               headline: str, band: dict | None = None,
                               open_last_share: float = 0.25) -> tuple[list, dict]:
    """The operations chart: actual in slate, each prediction in its own
    fixed hue, persistence dotted underneath, one unified hover, a
    rangeslider that opens on the most recent stretch, and the headline
    numbers as an annotation — never recomputed from the drawn points.

    series: [{name, y, [hue_index], [dash]}]
    band:   {name, lo, hi} drawn as a filled ribbon under the lines (q10–q90)
    """
    traces: list = []
    if band and band.get("lo") is not None:
        traces.append({"x": t, "y": band["hi"], "mode": "lines", "name": band.get("name", "q10–q90"),
                       "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False})
        traces.append({"x": t, "y": band["lo"], "mode": "lines", "fill": "tonexty",
                       "fillcolor": PALETTE["band"], "line": {"width": 0},
                       "name": band.get("name", "q10–q90"),
                       "hovertemplate": "band %{y:.3f}<extra></extra>"})
    if persistence is not None:
        traces.append({"x": t, "y": persistence, "mode": "lines", "name": "persistence",
                       "line": {"color": PALETTE["ref"], "width": 1.5, "dash": "dot"},
                       "connectgaps": False,
                       "hovertemplate": "persistence %{y:.3f}<extra></extra>"})
    traces.append({"x": t, "y": actual, "mode": "lines", "name": "actual",
                   "line": {"color": PALETTE["actual"], "width": 2}, "connectgaps": False,
                   "hovertemplate": "actual %{y:.3f}<extra></extra>"})
    for i, s in enumerate(series):
        hue = PALETTE["series"][s.get("hue_index", i) % len(PALETTE["series"])]
        traces.append({"x": t, "y": s["y"], "mode": "lines", "name": s["name"],
                       "line": {"color": hue, "width": 2, "dash": s.get("dash", "solid")},
                       "connectgaps": False,
                       "hovertemplate": f"{html.escape(s['name'])} %{{y:.3f}}<extra></extra>"})
    n = len(t)
    layout = {
        "height": 420, "margin": {"l": 64, "r": 18, "t": 64, "b": 56},
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT, "size": 12, "color": PALETTE["ink"]},
        "xaxis": dict(_axis(""), rangeslider={"visible": True, "thickness": 0.07},
                      type="category"),
        "yaxis": _axis(y_title),
        "showlegend": True,
        "legend": {"orientation": "h", "y": 1.04, "x": 0, "yanchor": "bottom",
                   "bgcolor": "rgba(0,0,0,0)"},
        "hovermode": "x unified",
        "annotations": [{"text": headline, "x": 0, "y": 1.2, "xref": "paper",
                         "yref": "paper", "showarrow": False, "xanchor": "left",
                         "font": {"size": 12, "color": PALETTE["muted"]}}],
    }
    if n > 40 and 0 < open_last_share < 1:
        layout["xaxis"]["range"] = [int(n * (1 - open_last_share)), n - 1]
    return traces, layout


def standalone_html(title: str, subtitle: str, traces: list, layout: dict,
                    manifest: dict | None = None) -> bytes:
    """One self-contained page: inline Plotly, the figure, and its provenance."""
    if not _VENDOR.exists():
        raise FileNotFoundError(f"vendored Plotly bundle missing at {_VENDOR}")
    plotly_js = _VENDOR.read_text(encoding="utf-8")
    # "</script>" inside the embedded JSON would end the script tag early.
    # The page is UTF-8, so the embedded JSON stays readable (R², arrows)
    # instead of being escaped to \\u sequences.
    fig = json.dumps({"data": traces, "layout": layout}, ensure_ascii=False).replace("</", "<\\/")
    man = json.dumps(manifest or {}, indent=1, ensure_ascii=False).replace("</", "<\\/")
    rows = ""
    for k, v in (manifest or {}).items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v)
        rows += (f"<tr><th>{html.escape(str(k))}</th>"
                 f"<td>{html.escape(str(v))}</td></tr>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  body{{margin:0;background:{PALETTE['paper']};color:{PALETTE['ink']};font-family:{FONT};
       padding:28px 24px 48px}}
  .wrap{{max-width:1180px;margin:0 auto}}
  h1{{font-size:20px;margin:0 0 4px;font-weight:600}}
  .sub{{color:{PALETTE['muted']};font-size:13px;margin:0 0 16px}}
  .card{{background:{PALETTE['card']};border:1px solid {PALETTE['grid']};border-radius:10px;padding:14px}}
  table{{border-collapse:collapse;font-size:12.5px;margin-top:16px;width:100%}}
  th,td{{text-align:left;vertical-align:top;padding:6px 10px;border-bottom:1px solid {PALETTE['grid']}}}
  th{{color:{PALETTE['muted']};font-weight:500;white-space:nowrap;width:220px}}
  .foot{{color:{PALETTE['muted']};font-size:12px;margin-top:14px}}
</style></head>
<body><div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="sub">{html.escape(subtitle)}</p>
<div class="card"><div id="plot" style="width:100%;height:{int(layout.get('height', 420))}px"></div></div>
<table><tbody>{rows}</tbody></table>
<p class="foot">Self-contained: Plotly is embedded, the data is embedded, nothing is fetched. Made by PrePro Auto.</p>
</div>
<script>{plotly_js}</script>
<script id="fig" type="application/json">{fig}</script>
<script>
  var fig = JSON.parse(document.getElementById("fig").textContent);
  Plotly.newPlot("plot", fig.data, fig.layout, {{displayModeBar: true, responsive: true}});
</script>
</body></html>"""
    return page.encode("utf-8")
