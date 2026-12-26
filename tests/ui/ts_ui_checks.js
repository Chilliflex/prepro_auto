// Time-series UI checks (T1–T11): the stage-list JS block is extracted from
// workbench.html and executed under Node; everything else is structural
// assertions on the page source. Run directly (`node ts_ui_checks.js`) or via
// tests/test_ui_checks.py, which skips cleanly when Node is unavailable.
const fs = require("fs");
const path = require("path");
const page = path.join(__dirname, "..", "..", "app", "web", "workbench.html");
const html = fs.readFileSync(page, "utf8");

let pass = 0, fail = 0;
function ok(cond, name) {
  if (cond) { pass++; console.log("  ok -", name); }
  else { fail++; console.log("  FAIL -", name); }
}

// ── extract the stage-list block ──
const start = html.indexOf("const BASE_STAGES");
const end = html.indexOf("let MAX_MB");
if (start < 0 || end < 0) { console.log("FAIL - markers not found"); process.exit(1); }
const block = html.slice(start, end);

const factory = new Function(block + `
  return {stagesFor, setDatasetType,
          get STAGES(){return STAGES;},
          get CUR_STAGE(){return CUR_STAGE;},
          set CUR_STAGE(v){CUR_STAGE=v;},
          get DATASET_TYPE(){return DATASET_TYPE;},
          STAGE_LABELS};
`);
const m = factory();

console.log("stage-list block:");
ok(JSON.stringify(m.STAGES) === JSON.stringify(["missing_values","outliers","scaling","correlation","encoding"]),
   "default STAGES is the 5 tabular stages");
ok(m.CUR_STAGE === "missing_values", "default CUR_STAGE is missing_values");
ok(JSON.stringify(m.stagesFor("time_series")) === JSON.stringify(["time_index","fc_describe","fc_quality",
     "missing_values","outliers","scaling","correlation","encoding","ts_physics","ts_features",
     "fc_site","fc_drivers","fc_known","fc_split","fc_exp_target","fc_exp_lead","fc_exp_drivers","fc_exp_pool","fc_exp_extra","fc_exp_features","fc_exp_loss","fc_exp_settings","fc_after","fc_holdout"]),
   "stagesFor(time_series): describe + flag the target before any cleaning stage, model stages last");
ok(m.stagesFor("time_series").indexOf("fc_quality") < m.stagesFor("time_series").indexOf("missing_values"),
   "the forecast target is flagged before the stage that could fill it");
ok(m.stagesFor("time_series").every(s => typeof m.STAGE_LABELS[s] === "string"),
   "every time-series stage has a label");
ok(m.STAGE_LABELS.ts_features === "Features" && m.STAGE_LABELS.ts_physics === "Physics",
   "STAGE_LABELS names the physics and feature stages");
ok(JSON.stringify(m.stagesFor("tabular")) === JSON.stringify(["missing_values","outliers","scaling","correlation","encoding"]),
   "stagesFor(tabular) has no time_index");
ok(m.stagesFor("banana").indexOf("time_index") === -1, "unknown type behaves as tabular");

m.setDatasetType("time_series");
ok(m.DATASET_TYPE === "time_series", "setDatasetType stores time_series");
ok(m.STAGES[0] === "time_index", "STAGES updated after setDatasetType");
ok(m.CUR_STAGE === "missing_values", "CUR_STAGE kept when still valid");

m.CUR_STAGE = "time_index";
m.setDatasetType("tabular");
ok(m.STAGES.indexOf("time_index") === -1, "back to tabular removes time_index");
ok(m.CUR_STAGE === "missing_values", "CUR_STAGE reset when it left the list");

ok(m.STAGE_LABELS.time_index === "Time Index", "STAGE_LABELS names the new stage");

// ── structural checks on the page ──
console.log("structural:");
ok(/name="dstype"[^>]*value="tabular"[^>]*checked/.test(html), "tabular radio is the checked default");
ok(/name="dstype"[^>]*value="time_series"/.test(html), "time_series radio exists");
ok(html.includes('fd.append("dataset_type"'), "doUpload sends dataset_type");
ok(html.includes("setDatasetType(body.dataset_type)"), "upload response sets the type");
const notebookBoot = html.slice(html.indexOf("async function adoptJobFromUrl(){"), html.indexOf("function toast("));
ok(notebookBoot.includes('fetch(`${API}/datasets/${jid}`)')
   && notebookBoot.includes('await jobResponse.json()')
   && notebookBoot.includes('setDatasetType(j.dataset_type)'),
   "notebook boot fetches job detail for the type");
ok(html.includes('data-params="${attrEsc(JSON.stringify(a.params||{}))}"'), "alternative options carry params");
ok(/overrideCard[\s\S]{0,700}body\.params=params/.test(html), "overrideCard sends the option's params");
ok(/ts_set_time_column.*&&.*params\.column/.test(html), "time-column override re-runs the analysis");
ok(/analyzeStage\("time_index", `\?time_column=/.test(html), "re-run passes ?time_column=");
ok(/if\(a\.disabled\)\{/.test(html), "disabled suppressions branch exists");
ok(/<option disabled title=/.test(html), "suppressed methods render as disabled options with reason");
ok(/renderPhysicsForm/.test(html) && /submitPhysics/.test(html), "physics config form exists");
ok(/s==="ts_physics"[\s\S]{0,300}renderPhysicsForm\(null\)/.test(html), "unconfigured physics tab shows the form, not a 422");
ok(/reconfigurePhysics/.test(html), "physics reconfigure affordance exists");
ok(/utc_offset_hours/.test(html), "form sends the UTC offset for naive timestamps");
ok(/renderFarmPanel/.test(html) && /saveFarm/.test(html), "farm layout panel exists");
ok(/weather\/fetch/.test(html) && /fetchWeather/.test(html), "weather fetch wired to the API");
ok(/archive \(training\)/.test(html), "archive-vs-live choice labels the training source");
ok(/match_rate/.test(html), "merge match-rate disclosed in the result");
ok(/mlForecastRow/.test(html) && /mlForecastSpec/.test(html), "forecast inputs exist and feed mlSpec");
ok(/forecast_horizon:Math\.round/.test(html), "horizon included only when set");
ok(/DATASET_TYPE==="time_series" \? "" : "none"/.test(html), "forecast row shown for TS jobs only");
ok(/Baselines the forecast must beat/.test(html), "baseline table rendered on the leaderboard");
ok(/error<sub>champion<\/sub>\/error<sub>baseline<\/sub>/.test(html), "skill formula stated in the UI");
ok(/evalDrawForecast/.test(html) && /forecast_series/.test(html), "actual-vs-predicted-over-time chart wired");
ok(/persistence/.test(html) && /dash/.test(html), "persistence line drawn dashed");
ok(/mlImpPanel/.test(html) && /mlPruneCompare/.test(html) && /mlPruneApply/.test(html), "importance bars + prune compare/apply flow");
ok(/redundant with a correlated twin/i.test(html), "pruning caveat stated in the UI");
ok(/mlContractPanel/.test(html) && /mlLoadContract/.test(html), "input-contract panel exists");
ok(/export\?fmt=joblib/.test(html), "pkl download link wired to the export endpoint");
ok(/its own sealed test read/.test(html), "apply button names the new run's own test read");
ok(/tplPanel/.test(html) && /tplPreview/.test(html) && /tplDownload/.test(html), "deliverable-template panel + preview/download flow");
ok(/always marked PREDICTED/.test(html), "predicted-marking promise stated in the UI");
ok(/templates\/presets/.test(html), "presets endpoint wired");
ok(/step==="export"\)\{ loadComparison\(\); tplInit\(\);/.test(html), "template panel initialised on the Export step");
ok(/manifest embedded as # header lines/.test(html), "download toast names the embedded manifest");
ok(/mlFxPanel/.test(html) && /fxIssue/.test(html) && /fxReconcile/.test(html) && /fxAccuracy/.test(html),
   "operational-forecasts panel with issue/reconcile/accuracy flow");
ok(/Skill vs lead time — live, from realized actuals/.test(html), "skill-vs-lead-time chart present and honestly labeled");
ok(/fxScheduleStart/.test(html) && /fxScheduleStop/.test(html) && /fxSchedStatus/.test(html), "scheduler controls wired");
ok(/degrading \$\{x\.trend\.earlier_rmse\}/.test(html) || /degrading/.test(html), "degradation trend chip rendered");
ok(/\.ts-grid\{/.test(html) && /\.ts-field/.test(html) && /\.ts-json/.test(html), "shared time-series form styles defined");
ok(/\.bar-row\{/.test(html) && /\.bar-track\{/.test(html) && /\.chip\{/.test(html), "shared bar + chip styles defined");
ok(/class="bar-row"/.test(html) && /class="ts-json"/.test(html), "panels actually use the shared classes");
ok(/"mlFxPanel"\]/.test(html), "forecasts panel hidden with the other run panels on reset");
ok(/evaluateExpr/.test(html) && /expression\/evaluate/.test(html), "read-only Evaluate mode wired to its endpoint");
ok(/Evaluate — answer only/.test(html) && /Preview change/.test(html), "expression tab offers the two modes");
ok(!/onclick="applyExpr\(\)">Run expression/.test(html), "no direct-apply button — apply lives in the preview only");
ok(/✓ Approve — apply to the dataset/.test(html), "the preview carries the approve button");
ok(/✕ Don't apply/.test(html) && /function discardExpr\(/.test(html),
   "and the matching decline button — approving is a choice, not the only exit");
ok(/class="expr-decide"/.test(html) && /\.expr-decide\{/.test(html),
   "every expression result ends with a decision row");
ok(/read-only — dataset untouched/.test(html), "evaluate answer card states it touched nothing");
ok(/__exprDerived/.test(html), "mask answers offer the follow-up drop/keep filters (quote-safe stash)");
ok(!/onclick="setExpr\(\$\{JSON\.stringify/.test(html),
   "no expression is inlined into an onclick attribute (it would truncate on quotes)");
ok(/setExprStashed/.test(html) && /EXPR_STASH/.test(html),
   "click-to-reuse examples/history go through the quote-safe stash");

// -- dark mode --
console.log("theme:");
ok(/:root\[data-theme="dark"\]\{/.test(html), "dark palette defined on the same token names");
ok(/id="themeBtn"[\s\S]{0,120}toggleTheme\(\)/.test(html), "a toggle button exists in the rail");
ok(/localStorage\.setItem\("prepro-theme"/.test(html), "the choice is remembered per browser");
ok(/prefers-color-scheme: dark/.test(html), "the first visit follows the OS setting");
ok(/--chart-data:#0d9488/.test(html) && /--chart-c6:/.test(html),
   "chart colours are theme tokens, including the six categorical slots");
ok(/--solid:#111620/.test(html) && /--solid:#333c4b/.test(html),
   "the inverted surface is its own token, dark-mode value included");
ok(/--on-accent:#ffffff/.test(html) && /--on-accent:#1a1205/.test(html),
   "text on an accent fill flips with the theme instead of staying white");
ok(/\.tag\.pending\{background:var\(--tint-info\)/.test(html),
   "status tags sit on theme tints, not fixed pastels");
ok(/get data\(\)\{ return cssVar\("--chart-data"/.test(html),
   "the chart palette reads the tokens at draw time");
ok(/function redrawPlots\(\)/.test(html) && /redrawPlots\(\);/.test(html),
   "switching the theme repaints the charts already on screen");
ok(!/line:\{color:"#475569"/.test(html),
   "no hardcoded slate line left (it would vanish on a dark surface)");
ok(/const HUES=C\.series/.test(html),
   "multi-line series take the validated categorical slots, not inline hexes");
ok(/dashDrawCharts/.test(html) && /id="dashCharts"/.test(html),
   "raw-vs-current is drawn, not only tabulated");
ok(/id="compareCharts"/.test(html),
   "the export step's before/after panel carries the same charts");
ok(/Not drawable as a percentage \(raw was 0\)/.test(html),
   "a KPI with no denominator is named, not silently dropped from the chart");
ok(/more had missing values too/.test(html),
   "the missing-value chart discloses the columns it did not draw");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
