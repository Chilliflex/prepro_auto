// Visualize/metrics chart checks: the page's REAL chart JS is extracted from
// workbench.html and executed under Node against a stubbed Plotly + DOM, so a
// broken trace spec fails here instead of silently in a browser.
const fs = require("fs");
const path = require("path");
const html = fs.readFileSync(
  path.join(__dirname, "..", "..", "app", "web", "workbench.html"), "utf8");

let pass = 0, fail = 0;
function ok(cond, name) {
  if (cond) { pass++; console.log("  ok -", name); }
  else { fail++; console.log("  FAIL -", name); }
}

// ── 1 · the whole page script must parse ──
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const pageJs = scripts.join("\n;\n");
let parsed = true, parseErr = "";
try { new Function(pageJs); } catch (e) { parsed = false; parseErr = e.message; }
ok(parsed, "the page's JavaScript parses" + (parsed ? "" : ` — ${parseErr}`));

// ── 2 · run the chart renderers against a stubbed Plotly ──
const block = pageJs.slice(pageJs.indexOf("let VIZ_SEQ = 0;"),
                           pageJs.indexOf("function fmtNum("));
const plots = [];
const env = `
  const EVAL_C = {data:"#0d9488", ref:"#98a2b3", grid:"#e5e7eb", muted:"#667085", ink:"#111827",
                  actual:"#475569",
                  series:["#0d9488","#b45309","#4f46e5","#be123c","#7c3aed","#4d7c0f"]};
  const EVAL_FONT = "sans-serif";
  const EVAL_CFG = {displayModeBar:false};
  const Plotly = { newPlot:(id,traces,layout,cfg)=>{ __plots.push({id,traces,layout}); } };
  // mirrors the page's evalLayout closely enough that a layout override which
  // REPLACES an axis (instead of merging) loses the theme colours here too.
  function evalLayout(x,y){
    const ax = t => ({gridcolor:'#e5e7eb', zerolinecolor:'#e5e7eb', linecolor:'#e5e7eb',
                      title:{text:t}, tickfont:{size:10.5}});
    return {margin:{}, height:300, xaxis:ax(x), yaxis:ax(y), showlegend:false};
  }
  function escapeHtml(s){ return String(s); }
  function chartStats(){ return ""; }
  function renderChart(d){ __fellBack.push(d.kind); return "<svg/>"; }
  function fmtNum(v){ return String(v); }
  function withPlotly(fn, onErr){ fn(); }
  // page-level helpers the chart code leans on (defined elsewhere in the page)
  function plotDraw(id, fn){ __redraws.set(id, fn); fn(); }
  function cssVar(name, fallback){ return fallback; }
`;
const factory = new Function("__plots", "__fellBack", "__redraws", env + block +
  "; return {mountChart, drawVizPlotly, vizTitle, VIZ_PLOTLY_KINDS};");
const fellBack = [];
const redraws = new Map();
const M = factory(plots, fellBack, redraws);

// A minimal host element: mountChart only sets innerHTML and looks nothing up.
const host = { innerHTML: "" };
global.document = { getElementById: () => ({ innerHTML: "", outerHTML: "" }) };

const payloads = {
  histogram: {kind:"histogram", column:"price", labels:["0-1","1-2"], values:[3,5], stats:{}},
  bar: {kind:"bar", column:"city", labels:["A","B"], values:[7,2], stats:{}},
  grouped_bar: {kind:"grouped_bar", group_by:"city", value:"price", agg:"mean",
                labels:["A","B"], values:[10,20], stats:{}},
  missing: {kind:"missing", labels:["a","b"], values:[10.5,0], counts:[21,0], stats:{}},
  scatter: {kind:"scatter", x:"price", y:"size", points:[[1,2],[3,4]], stats:{corr:0.9}},
  line: {kind:"line", agg:"mean", y:"price", period:"day", labels:["d1","d2"],
         values:[1,null], stats:{}},
  box: {kind:"box", column:"price", group_by:"city",
        boxes:[{label:"A", q1:1, median:2, q3:3, whisker_low:0, whisker_high:4, outliers:2}],
        stats:{}},
  multi_line: {kind:"multi_line", x:"ts", ys:["a","b"], agg:"mean", period:"day",
              labels:["d1","d2"], series:[{name:"a",values:[1,2]},{name:"b",values:[3,4]}],
              scale_note:null, stats:{}},
  share: {kind:"share", column:"plant", labels:["A","B","other (3 categories)"],
          values:[5,3,2], percentages:[50,30,20], stats:{}},
  cdf: {kind:"cdf", column:"inj", x:[1,2,3], y:[0,50,100], stats:{}},
  corr: {kind:"corr", columns:["a","b"], matrix:[[1,0.2],[0.2,1]], stats:{}},
};

for (const [kind, d] of Object.entries(payloads)) {
  plots.length = 0; fellBack.length = 0;
  let threw = "";
  try { M.mountChart(host, d); } catch (e) { threw = e.message; }
  const supported = M.VIZ_PLOTLY_KINDS.includes(kind);
  if (supported) {
    ok(!threw && plots.length === 1,
       `${kind}: drawn with Plotly` + (threw ? ` — threw ${threw}` : ""));
    if (plots.length === 1) {
      const t = plots[0].traces[0];
      ok(["bar", "pie", "scatter"].includes(t.type),
         `${kind}: uses a trace type the vendored basic bundle registers (${t.type})`);
      ok(!!(t.hovertemplate || t.hoverinfo || t.hovertext),
         `${kind}: has a hover layer`);
    }
  } else {
    ok(fellBack[0] === kind, `${kind}: falls back to the inline SVG renderer`);
  }
}

// box: the five-number summary must be drawn as shapes, with hover text
plots.length = 0;
M.mountChart(host, payloads.box);
const boxLayout = plots[0].layout;
ok((boxLayout.shapes || []).length >= 5, "box: median/IQR/whiskers drawn as shapes");
ok(/median/.test(plots[0].traces[0].hovertext[0]), "box: hover carries the numbers");

// missing: horizontal bars, sorted worst-first
plots.length = 0;
M.mountChart(host, payloads.missing);
ok(plots[0].traces[0].orientation === "h", "missing: horizontal bars");
ok(plots[0].traces[0].y[0] === "a", "missing: sorted worst-first");

// line: gaps stay gaps (a null must not be bridged), slider reaches the rest
plots.length = 0;
M.mountChart(host, payloads.line);
ok(plots[0].traces[0].connectgaps === false, "line: null values stay holes, not bridged");
ok(plots[0].layout.xaxis.rangeslider.visible === true, "line: has a rangeslider");
ok(plots[0].layout.hovermode === "x unified", "line: one unified hover readout");

// every interactive chart registers a redraw closure, so a theme switch repaints it
plots.length = 0; redraws.clear();
M.mountChart(host, payloads.histogram);
ok(redraws.size === 1, "charts register a redraw closure (theme switch repaints them)");

// titles mirror the SVG ones
ok(M.vizTitle(payloads.scatter) === "price vs size", "scatter title");
ok(M.vizTitle(payloads.grouped_bar) === "mean(price) by city", "grouped-bar title");

// ── 3 · structural: the other chart surfaces are wired ──
ok(/mountChart\(wrap, d,/.test(html), "chart builder mounts through the interactive renderer");
ok(/id="\$\{mid\}"/.test(html) && /metricPlot/.test(html), "metric counter renders a chart");
ok(/barmode:"group", showlegend:true/.test(html), "raw-vs-current overlay is a grouped bar WITH a legend");
ok(/withPlotly\(fn, onError\)/.test(html), "the loader supports a per-caller fallback");
ok(/fallback\(\)/.test(html), "chart failures fall back to SVG rather than blanking");
// forecast chart: reference-grade readout
ok(/hovermode = "x unified"/.test(html), "forecast chart: one unified hover for all three series");
ok(/rangeslider:\{visible:true, thickness:0\.07\}/.test(html), "forecast chart: rangeslider");
ok(/model MAE <b>/.test(html), "forecast chart: MAE annotation");
ok(/never recomputed from the thinned chart points/.test(html),
   "the annotation uses the run's single-test-read numbers, not thinned-line arithmetic");

// new chart kinds
plots.length = 0;
M.mountChart(host, payloads.multi_line);
ok(plots[0].traces.length === 2, "multi_line: one trace per series");
ok(plots[0].layout.showlegend === true, "multi_line: legend present for 2+ series");
ok(!plots[0].layout.yaxis2, "multi_line: ONE y-axis, never a second scale");
ok(plots[0].traces.every(t => t.connectgaps === false), "multi_line: gaps stay gaps");
plots.length = 0;
M.mountChart(host, payloads.share);
ok(plots[0].traces[0].type === "pie", "share: donut uses the pie trace");
ok(plots[0].traces[0].hole > 0, "share: it is a donut, not a full pie");
ok(plots[0].traces[0].sort === false, "share: slice order follows the data, not size-reshuffling");
plots.length = 0;
M.mountChart(host, payloads.cdf);
ok(plots[0].traces[0].line.shape === "hv", "cdf: step line (a CDF is a step function)");
ok(plots[0].layout.yaxis.range[1] === 100, "cdf: y axis pinned to 0-100%");
ok(M.vizTitle(payloads.share) === "Share of plant", "share title");

// -- 4 . the raw-vs-current dashboard charts, run for real --
const dashBlock = pageJs.slice(pageJs.indexOf("function dashLayout("),
                               pageJs.indexOf("// \u2500\u2500 data drift \u2500\u2500"));
const dashFactory = new Function("__plots", "__redraws", `
  let VIZ_SEQ = 0;
  ${env}
  function vizLayout(x, y, extra){ return Object.assign(evalLayout(x, y), extra||{}); }
  function svgHBars(){ return "<svg data-fallback='hbars'/>"; }
  function svgPairedBars(){ return "<svg data-fallback='paired'/>"; }
` + dashBlock + "; return {dashDrawCharts};");
const dashPlots = [];
const dashRedraws = new Map();
const D = dashFactory(dashPlots, dashRedraws);

// duplicate_rows is 0 on the raw side on purpose: a percent change of it has
// no denominator, and the chart must say so rather than draw a zero bar.
const dashPayload = {
  kpis: {
    raw:     {rows:1000, columns:12, missing_cells:400, duplicate_rows:0},
    current: {rows:940,  columns:15, missing_cells:0,   duplicate_rows:0},
  },
  columns: [
    {name:"a", raw:{missing_pct:22.5}, current:{missing_pct:0}},
    {name:"b", raw:{missing_pct:5},    current:{missing_pct:5}},
    {name:"c", raw:{missing_pct:0},    current:{missing_pct:0}},
    {name:"new_col", raw:null, current:{missing_pct:0}},
  ],
};
const dashHost = {innerHTML:""};
D.dashDrawCharts(dashPayload, dashHost);
ok(dashPlots.length === 2, `dashboard: both raw-vs-current charts drawn (${dashPlots.length})`);
const delta = dashPlots[0] || {traces:[{}], layout:{}};
const miss  = dashPlots[1] || {traces:[{}], layout:{}};
ok(delta.traces[0].orientation === "h", "change chart: horizontal bars");
ok((delta.traces[0].y || []).length === 3,
   "change chart: the KPI whose raw was 0 is not drawn as a bar");
ok(/Not drawable as a percentage/.test(dashHost.innerHTML),
   "change chart: that KPI is named underneath with its real numbers, not dropped");
ok((delta.traces[0].text || []).some(t => /1,000 \u2192 940/.test(t)),
   "change chart: hover carries the absolute before-to-after counts");
ok(!delta.layout.xaxis2 && !delta.layout.yaxis2, "change chart: ONE axis");
ok(delta.layout.xaxis && delta.layout.xaxis.title.text === "% change vs raw",
   "change chart: the axis states the unit that lets four KPIs share one scale");
ok(miss.traces.length === 2 && miss.traces[0].name === "raw" && miss.traces[1].name === "current",
   "missing chart: raw and current as two traces");
ok(miss.layout.barmode === "group" && miss.layout.showlegend === true,
   "missing chart: grouped bars WITH a legend");
ok(!miss.layout.xaxis2 && !miss.layout.yaxis2, "missing chart: ONE axis, no second scale");
ok((miss.traces[0].y || []).length === 2,
   "missing chart: only columns with a missing value on either side are drawn");
ok(/present on one side only/.test(dashHost.innerHTML),
   "missing chart: a column with no pair to compare is disclosed, not ignored");
ok(miss.layout.yaxis && miss.layout.yaxis.gridcolor === "#e5e7eb",
   "missing chart: axis overrides MERGE onto the themed axis (grid colour survives)");
ok(dashRedraws.size === 2, "both dashboard charts register a redraw closure for theme switches");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
