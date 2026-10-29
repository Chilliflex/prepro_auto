// Run: node --test tests/test_chat_expression.js
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../app/web/workbench.html'), 'utf8');
const functions = html.slice(html.indexOf('function renderChatProposal(a){'), html.indexOf('// Button that jumps to the Visualize tab'));
const escapeFunction = html.match(/function escapeHtml\(s\)\{[^\n]+/)[0];

function setup(proposal) {
  const elements = {exprBox: {value: ''}, exprTarget: {value: 'old_target'}};
  const copied = [], toasts = [], rendered = [], modes = [];
  const context = vm.createContext({
    JOB: 'job', CHAT_MSG_SEQ: 0, CHAT_PROPOSALS: {example: proposal},
    document: {getElementById: id => elements[id]},
    navigator: {clipboard: {writeText: async code => copied.push(code)}},
    toast: msg => toasts.push(msg), appendMsg: html => rendered.push(html),
    setTxMode: mode => modes.push(mode), previewTable: () => '',
  });
  vm.runInContext(escapeFunction + '\n' + functions, context);
  return {context, elements, copied, toasts, rendered, modes};
}

function response() {
  return {confirm: 'Remove rows', code: 'filter_expr(...)',
    proposal: {kind: 'batch', steps: []},
    code_pandas: "df = df[df['bath'] <= df['size'] + 1]",
    code_expression: "df[df['bath'] <= df['size'] + 1]",
    preview: {error: null, columns: []}};
}

test('preset filter sends only its validated expression and clears stale target', () => {
  const ui = setup(response());
  ui.context.chatCopyExpr('example');
  assert.equal(ui.elements.exprBox.value, response().code_expression);
  assert.equal(ui.elements.exprTarget.value, '');
  assert.deepEqual(ui.modes, ['expr']);
});

test('Copy expression and Copy notebook code use different formats', async () => {
  const ui = setup(response());
  await ui.context.chatCopyExpression('example');
  await ui.context.chatCopyCode('example');
  assert.deepEqual(ui.copied, [response().code_expression, response().code_pandas]);
});

test('proposal displays the copyable Expression code block and handoff controls', () => {
  const ui = setup(response());
  ui.context.renderChatProposal(response());
  assert.ok(ui.rendered[0].includes('Expression code (paste into Expression tab)'));
  assert.ok(ui.rendered[0].includes('Copy expression'));
  assert.ok(ui.rendered[0].includes('Send to Expression tab'));
});

test('failed preview cannot be copied, sent, or applied', async () => {
  const bad = response();
  bad.preview.error = "Missing required parameter: 'to_type'";
  const ui = setup(bad);
  await ui.context.chatCopyCode('example');
  await ui.context.chatCopyExpression('example');
  ui.context.chatCopyExpr('example');
  await ui.context.chatApprove('example');
  assert.deepEqual(ui.copied, []);
  assert.deepEqual(ui.modes, []);
  ui.context.renderChatProposal(bad);
  assert.ok(ui.rendered[0].includes('disabled'));
  assert.ok(!ui.rendered[0].includes('Send to Expression tab'));
});

test('unconvertible preset does not display a broken expression action', () => {
  const proposal = response();
  proposal.code_expression = null;
  const ui = setup(proposal);
  ui.context.renderChatProposal(proposal);
  assert.ok(!ui.rendered[0].includes('Send to Expression tab'));
});

test('column expressions retain their assignment target', () => {
  const proposal = response();
  proposal.proposal = {kind: 'expression', expression: "df['bath'] + 1", target_column: 'new_col'};
  proposal.code_expression = null;
  const ui = setup(proposal);
  ui.context.chatCopyExpr('example');
  assert.equal(ui.elements.exprTarget.value, 'new_col');
  assert.equal(ui.elements.exprBox.value, "df['bath'] + 1");
});
