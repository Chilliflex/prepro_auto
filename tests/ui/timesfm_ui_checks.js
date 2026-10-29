// Forecast · TimesFM tab and the store comparison chart: the page's REAL
// renderers run under Node against fixture payloads and a stubbed Plotly.
//
// What these defend: every result ends with export / issue / discard and the
// dataset is never a destination; negative skill renders as negative; the
// chart keeps ONE y-axis with a legend and a q10–q90 band; the comparison
// chart's headline carries the common-row MAE from the payload, never a
// number recomputed from drawn points; every chart has an offline-HTML link.
const fs = require("fs");
const path = require("path");
const html = fs.readFileSync(
  path.join(__dirname, "..", "..", "app", "web", "workbench.html"), "utf8");

let pass = 0, fail = 0;
function ok(cond, name) {
  if (cond) { pass++; console.log("  ok -", name); }
  else { fail++; console.log("  FAIL -", name); }
}

const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const pageJs = scripts.join("\n;\n");
const block = pageJs.slice(pageJs.indexOf("// ── Forecast · TimesFM (zero-shot)"),
                           pageJs.indexOf("// ── operational forecasts: store · accuracy · scheduler ──"));

const plots = [];
const els = {};
const env = `
  const API="/api/v1", JOB="job1", DATASET_TYPE="time_series";
  const EVAL_C = {data:"#0d9488", ref:"#98a2b3", grid:"#e5e7eb", muted:"#667085", ink:"#111827",
                  actual:"#475569", series:["#0d9488","#b45309","#4f46e5","#be123c","#7c3aed","#4d7c0f"]};
  const EVAL_CFG = {displayModeBar:false};
  const Plotly = { newPlot:(id,traces,layout)=>{ __plots.push({id,traces,layout}); } };
  function evalLayout(x,y){ return {margin:{}, height:300, xaxis:{title:{text:x}}, yaxis:{title:{text:y}}, showlegend:false}; }
  function evalShell(id, title, height){ const h=height?' style="height:'+height+'px"':""; return '<div class="eval-chart"><div class="ct">'+title+'</div><div class="plot" id="'+id+'"'+h+'></div></div>'; }
  function mlEsc(s){ return String(s==null?"":s); }
  function attrEsc(s){ return String(s); }
  function cssVar(n, f){ return f; }
  function withPlotly(fn){ fn(); }
  function plotDraw(id, fn){ fn(); }
  function toast(){}
  function setInterval(){ return 1; } function clearInterval(){}
  async function fetch(){ throw new Error("no network"); }
  const window = {};
  const document = { getElementById: id => (__els[id] ||= {innerHTML:"", value:"", disabled:false, textContent:"", selectedOptions:[], options:[]}) };
`;
const M = new Function("__plots", "__els", env + block +
  "; return {renderTfmChecks, renderTfmResult, drawTfmLeadChart, drawTfmSeriesChart, drawForecastSeries, tfmPct};")(plots, els);

// ── fixtures ──
const ts = n => Array.from({length:n}, (_, i) => `2024-03-0${1 + Math.floor(i / 96)}T00:${String(i % 60).padStart(2, "0")}:00`);
const win = k => ({k, origin_t:"o", t:ts(4), actual:[1,2,3,4], p50:[1.1,2.1,2.9,4.2], q10:[0.5,1.5,2.5,3.5],
                   q90:[1.6,2.6,3.6,4.6], persistence:[1,1,1,1], scored:[true,true,true,true]});
const result = {
  run_id:"tfm_abc123456789", status:"done",
  result:{
    target:"power", horizon_steps:4, horizon_label:"1 h", data_version:3, units_note:null, fill_note:null,
    model:{model_id:"google/timesfm-2.5-200m-pytorch", revision:"1d952420fba8", device:"cpu",
           licence:"Apache-2.0", zero_shot:true, config:{}},
    timing:{forecast_seconds:9.5, model_ready_seconds:6.0},
    backtest:{
      timesfm:{mae:1.2, rmse:1.5, n:32}, persistence:{mae:1.0, rmse:1.3, n:32},
      seasonal_naive:{mae:1.4, rmse:1.9, n:32, season_steps:96},
      skill:{persistence:{mae:-0.2, rmse:-0.1538}, seasonal_naive:{mae:0.1429, rmse:0.2105}},
      skill_note:"skill = 1 − error_model/error_baseline", coverage:{nominal:0.8, measured:0.72, n:32},
      by_lead:[{lead:1,timesfm:1,persistence:0.8,seasonal_naive:1.2,n:8},{lead:2,timesfm:1.2,persistence:1.1,seasonal_naive:1.3,n:8},
               {lead:3,timesfm:1.3,persistence:1.3,seasonal_naive:1.5,n:8},{lead:4,timesfm:1.3,persistence:1.5,seasonal_naive:1.6,n:8}],
      n_windows:8, n_scored:32, n_left_out_flagged:0, n_left_out_missing:0,
    },
    series:{history:{t:ts(20), y:Array(20).fill(2)}, windows:[win(1), win(2)],
            final:{origin_t:"f", t:["2024-03-09T00:00:00","2024-03-09T00:15:00","2024-03-09T00:30:00","2024-03-09T00:45:00"],
                   p50:[4,4,4,4], q10:[3,3,3,3], q90:[5,5,5,5], persistence:[4,4,4,4]}},
    note:"zero-shot",
  },
};

console.log("readiness card:");
const blocked = M.renderTfmChecks({ok:false, can_run:false, warnings:[],
  checks:[{name:"history", ok:false, level:"block", detail:"need at least 320 points"},
          {name:"gaps in the context", ok:true, level:"ok", detail:"0.4% missing"}],
  judgement_calls:["held-back windows: 8"]});
ok(/cannot run/.test(blocked) && /need at least 320 points/.test(blocked), "a blocking check shows its number");
ok(/>blocks</.test(blocked) && /warnings alone never stop a run/.test(blocked), "a block is named as a block, and the rule is stated");
ok(/Judgement calls/.test(blocked), "the judgement calls are printed with the checks");
const warned = M.renderTfmChecks({ok:true, can_run:true, n_windows:8, horizon_steps:96,
  warnings:["time column: Time Index stage not executed"],
  checks:[{name:"time column", ok:true, level:"warn", detail:"Time Index stage not executed - using detected column 'ts'"},
          {name:"gaps in the context", ok:true, level:"warn", detail:"12% missing - straight-line filled"}],
  judgement_calls:[]});
ok(/can run with 1 warning/.test(warned) && />warning</.test(warned), "warnings are shown and the run stays allowed");
ok(!/cannot run/.test(warned), "a warning is never rendered as a block");

console.log("result card:");
plots.length = 0;
M.renderTfmResult(result);
const card = els.tfmResult.innerHTML;
ok(/zero-shot · nothing fit/.test(card), "the result says nothing was fit");
ok(/1d952420fba8/.test(card) && /Apache-2\.0/.test(card), "model revision and licence are on the card");
ok(/class="expr-decide"/.test(card), "the result ends with a decision row");
ok(/export\?fmt=csv/.test(card) && /marked PREDICTED/.test(card), "CSV export is offered and marked PREDICTED");
ok(/export\?fmt=html/.test(card) && /Open chart as HTML/.test(card), "an offline HTML chart is offered");
ok(/tfmIssue\(/.test(card) && /tfmDiscard\(/.test(card), "issue-to-store and discard are the other exits");
ok(!/apply to the dataset|applyExpr|transform\/expression/.test(card), "the dataset is never offered as a destination");
ok(/-20\.0%/.test(card) && /var\(--crit\)/.test(card), "negative skill renders as negative, in the critical colour");
ok(/\+14\.3%/.test(card), "positive skill renders as positive");
ok(/72\.0% of 32 scored actuals inside q10–q90 \(nominal 80%\)/.test(card), "coverage is the measured number beside the nominal one");
ok(plots.length === 2, `both charts drawn (${plots.length})`);

const lead = plots.find(p => p.id === "tfmLeadChart"), ser = plots.find(p => p.id === "tfmSeriesChart");
ok(lead.traces.length === 3 && lead.layout.showlegend === true, "lead chart: TimesFM + persistence + seasonal-naive with a legend");
ok(lead.traces.map(t => t.name).includes("TimesFM"), "lead chart: the model trace is named");
ok(ser.traces.some(t => t.fill === "tonexty"), "series chart: a q10–q90 band is drawn");
ok(!ser.layout.yaxis2, "series chart: ONE y-axis, never a second scale");
ok(ser.traces.filter(t => t.name !== "q90").every(t => t.connectgaps === false || t.fill === "tonexty"), "series chart: gaps stay gaps");
ok(ser.layout.xaxis.rangeslider.visible === true && ser.layout.hovermode === "x unified", "series chart: rangeslider + unified hover");
ok(/TimesFM MAE <b>1\.2<\/b>/.test(ser.layout.annotations[0].text) && /skill -15\.4%/.test(ser.layout.annotations[0].text),
   "series chart headline carries the payload's MAE and (negative) skill, not a recomputed number");
ok((ser.layout.shapes || []).length === 1, "series chart marks where the forecast beyond the data starts");
ok(new RegExp('id="tfmSeriesChart" style="height:' + ser.layout.height + 'px"').test(card),
   "series chart: the shell is as tall as the layout (a taller plot would overflow onto the table)");
ok(card.indexOf("Scores on the held-back windows") > card.indexOf('id="tfmSeriesChart"'),
   "the scores table has its own heading below the chart");
ok(ser.traces.every(t => ["bar","pie","scatter",undefined].includes(t.type)), "only trace types the basic bundle registers");

console.log("store comparison chart:");
plots.length = 0;
M.drawForecastSeries("fxSeriesPlot", {
  target:"power", t:ts(60), actual:Array(60).fill(3), persistence:Array(60).fill(2.5),
  runs:[{run_id:"ml1", label:"lightgbm (trained)", kind:"ml", hue_index:0, predicted:Array(60).fill(3.1), mae_common:0.11},
        {run_id:"tfm1", label:"TimesFM 2.5 (zero-shot)", kind:"timesfm", hue_index:1, predicted:Array(60).fill(3.3), mae_common:0.29}],
  n_common:48, persistence_mae_common:0.5,
});
const cmp = plots[0];
ok(cmp.traces.length === 4, "comparison: persistence + actual + one trace per run");
ok(cmp.traces[0].line.dash === "dot", "comparison: persistence dotted under the real series");
ok(cmp.traces[2].line.color !== cmp.traces[3].line.color, "comparison: runs take different fixed hues");
ok(/lightgbm \(trained\) MAE <b>0\.11<\/b>/.test(cmp.layout.annotations[0].text) && /on 48 common row\(s\)/.test(cmp.layout.annotations[0].text),
   "comparison headline: each run's common-row MAE and the row count, from the payload");
ok(cmp.layout.showlegend === true && !cmp.layout.yaxis2, "comparison: legend on, one axis");

console.log("structural:");
ok(/id="mlTfmPanel"/.test(html) && !/id="txTfm"/.test(html) && !/txtab-tfm/.test(html),
   "the card lives in Step 7, not in Transform");
ok(html.indexOf('id="mlTfmPanel"') < html.indexOf("<h2>Custom model"), "the card sits before the custom-model card");
ok(/tfmPanel\.classList\.toggle\("hidden", DATASET_TYPE!=="time_series"\)/.test(html) && /initTfm\(\)/.test(html),
   "Step 7 boots the card for time-series jobs and hides it otherwise");
ok(/class="stats" style="margin:10px 0 4px">/.test(card) && /class="k">MAE</.test(card) && /class="k">RMSE</.test(card),
   "the result opens with the metric tiles");
ok(card.indexOf('id="tfmSeriesChart"') < card.indexOf('class="board"'), "the actual-vs-predicted chart comes before the table");
ok(/Actual vs predicted/.test(card), "the chart is titled actual vs predicted");
ok(/evalDrawOverRows/.test(html) && /"over_rows"/.test(html) === false || /ev\.over_rows/.test(html),
   "every regression evaluation draws actual vs predicted over the test rows");
ok(/id="mlEvalStats"/.test(html) && /tile\("R²",hold\.r2,4\)/.test(html), "the evaluation panel opens with MAE / RMSE / R² / MAPE tiles");
ok(/id="fxSeriesRuns"/.test(html) && /id="fxSeriesJoin"/.test(html) && /As issued \(latest run\)/.test(html),
   "the store chart has a run picker and the join dropdown");
ok(/forecasts\/series\/export\.html/.test(html), "the store chart offers its offline HTML file");
ok(/export\?fmt=forecast_html/.test(html), "the Step-7 forecast chart offers its offline HTML file");
ok(/Runs only when every readiness check passes/.test(html), "the run button explains why it is disabled");
ok(M.tfmPct(-0.05) === "-5.0%" && M.tfmPct(0.05) === "+5.0%" && M.tfmPct(null) === "—", "skill formatting keeps the sign");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
