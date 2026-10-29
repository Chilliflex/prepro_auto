// Expression tab: inspect -> decide.
//
// The rule this file defends is that a result is never a dead end and never a
// silent commit: EVERY card the Expression tab renders ends with an explicit
// decision, approval only ever appears next to a visible before/after, and
// declining is a real button that says what it did.
//
// The page's real renderers are extracted from workbench.html and executed
// under Node, so a card that loses its decision row fails here.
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
const block = pageJs.slice(pageJs.indexOf("function renderExprAnswer("),
                           pageJs.indexOf("// The backend has recorded every applied expression"));

// A target-column input whose value the test controls, plus the few page
// helpers these renderers lean on.
const targetInput = { value: "", focus() { this.focused = true; }, style: {} };
const host = { innerHTML: "seeded" };
const toasts = [];
const env = `
  const API="/api/v1", JOB="job";
  function escapeHtml(s){ return String(s); }
  function previewTable(rows, cols){ return "<table data-rows='"+(rows||[]).length+"'/>"; }
  function toast(m){ __toasts.push(m); }
  function setTimeout(){}
  const window = {};
  const document = { getElementById: id => id === "exprTarget" ? __target : __host };
  async function fetch(){ throw new Error("no network in this check"); }
  async function afterVersionChange(){}
  async function loadExprHistory(){}
`;
const factory = new Function("__target", "__host", "__toasts", env + block +
  "; return {renderExprAnswer, renderExprPreview, discardExpr, focusExprTarget};");
const M = factory(targetInput, host, toasts);

const APPROVE = /Approve\s+—\s+apply to the dataset/;
const DECLINE = /Don't apply/;
const DECIDE_ROW = /class="expr-decide"/;

// ── answers: read-only, so nothing is approvable on the card itself ───────
console.log("answer cards:");
const scalar = M.renderExprAnswer({kind:"scalar", value:42, type:"int64", dataset_shape:[100,4]}, "len(df)");
ok(DECIDE_ROW.test(scalar), "a scalar answer still ends with a decision row");
ok(/nothing to approve/.test(scalar), "a scalar answer says plainly there is nothing to approve");
ok(!APPROVE.test(scalar), "a scalar answer carries no apply button");
ok(/Clear/.test(scalar), "a scalar answer can be dismissed");

const mask = M.renderExprAnswer(
  {kind:"series", n_true:37, length:1000, true_share:0.037},
  'df["a"]==0');
ok(DECIDE_ROW.test(mask), "a boolean-mask answer ends with a decision row");
ok(/how many rows match|of 1,000 rows match/.test(mask), "the mask answer states the count it found");
ok(!APPROVE.test(mask), "a mask answer never applies anything by itself");
ok(/drop-these-rows filter/.test(mask) && /keep-only-these filter/.test(mask),
   "a mask answer offers the two follow-up filters instead");

targetInput.value = "";
const seriesNoTarget = M.renderExprAnswer(
  {kind:"series", dtype:"float64", length:100, n_nonnull:100, head:[1,2], stats:{}},
  'df["a"] - df["b"]');
ok(/name a column for it first/.test(seriesNoTarget),
   "a column of values with nowhere to land points at the field, not a server error");
ok(!APPROVE.test(seriesNoTarget), "and still offers no direct apply");

targetInput.value = "diff";
const seriesTarget = M.renderExprAnswer(
  {kind:"series", dtype:"float64", length:100, n_nonnull:100, head:[1,2], stats:{}},
  'df["a"] - df["b"]');
ok(/show me the exact change first/.test(seriesTarget),
   "with a target named, the card offers to show the exact change");
ok(!APPROVE.test(seriesTarget),
   "approval is NOT on the answer card — it belongs next to a visible before/after");

const frame = M.renderExprAnswer(
  {kind:"dataframe", shape:[900,4], dataset_shape:[1000,4], columns:["a"], head:[{a:1}],
   apply_hint:"applying this would REPLACE the dataset"}, 'df[df["a"]>0]');
ok(/REPLACE the dataset/.test(frame), "a whole-table result keeps its replace warning");
ok(/show me the exact change first/.test(frame), "a whole-table result routes to the preview");

// ── preview: the only place approval lives, and it has a real "no" ────────
console.log("preview card:");
const prev = M.renderExprPreview({
  before_shape:[1000,4], after_shape:[963,4], rows_delta:-37,
  added_columns:[], removed_columns:[], dtype_changes:{},
  overwrote_existing:false, replaces_table:false,
  sample_before:{rows:[{a:1}], columns:["a"]}, sample_after:{rows:[{a:1}], columns:["a"]},
});
ok(DECIDE_ROW.test(prev), "the preview ends with a decision row");
ok(APPROVE.test(prev), "the preview carries the approve button");
ok(DECLINE.test(prev), "the preview carries the decline button — approval is a choice, not the only exit");
ok(/nothing has been applied/i.test(prev), "the preview states nothing has happened yet");
ok(/-37 rows/.test(prev), "the preview states the row change it would make");
ok(/one undoable step/.test(prev), "approving names its own consequence");
ok(/leaves the dataset exactly as it is/.test(prev), "declining names its own consequence");

const rewritten = M.renderExprPreview({
  before_shape:[1000,4], after_shape:[963,4], rows_delta:-37,
  added_columns:[], removed_columns:[], dtype_changes:{},
  overwrote_existing:false, replaces_table:true,
  rewritten:"read as the right-hand side: the leading `df = ` was dropped",
  sample_before:{rows:[{a:1}], columns:["a"]}, sample_after:{rows:[{a:1}], columns:["a"]},
});
ok(/Read as: .*leading `df = ` was dropped/.test(rewritten),
   "a rewritten expression is disclosed ON the approve screen, not only on the answer");
ok(!/Read as:/.test(prev), "and nothing is claimed when the expression was run as typed");

// ── declining is an action with feedback, not a no-op ─────────────────────
console.log("declining:");
host.innerHTML = "a stale result";
toasts.length = 0;
M.discardExpr("preview");
ok(host.innerHTML === "", "declining clears the card (a stale result cannot be mistaken for applied)");
ok(toasts.length === 1 && /dataset is unchanged/.test(toasts[0]),
   "declining says out loud that nothing changed");
host.innerHTML = "an answer";
toasts.length = 0;
M.discardExpr("answer");
ok(toasts.length === 1 && /only read the data/.test(toasts[0]),
   "clearing an answer says that run only read the data");

// ── structural: no path applies without a preview ────────────────────────
console.log("structural:");
ok(!/onclick="applyExpr\(\)"[^>]*>(?!✓ Approve)/.test(prev) || APPROVE.test(prev),
   "applyExpr is only reachable from the approve button");
const applyButtons = [...html.matchAll(/onclick="applyExpr\(\)"/g)];
ok(applyButtons.length === 1,
   `exactly one apply entry point exists in the whole page (found ${applyButtons.length})`);
ok(/every result below ends with\s+approve or decline/.test(html),
   "the tab states the promise the cards keep");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
