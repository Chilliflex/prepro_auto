// Run: node --test tests/test_ai_settings.js
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../app/web/workbench.html'), 'utf8');
const functions = html.slice(html.indexOf('let AI_OPTIONS ='), html.indexOf('async function disableAi(){'));
const escapeFunction = html.match(/function escapeHtml\(s\)\{[^\n]+/)[0];
const options = ['groq', 'openai', 'anthropic', 'gemini', 'mistral'].map(id => ({
  id, label: id, default_model: `${id}-default`, configured_model: `${id}-configured`,
  install: `pip install ${id}`, signup: 'https://example.com',
}));

function ui(provider = 'groq') {
  const elements = Object.fromEntries(['aiSettingsBg', 'aiResult', 'aiSavingNote', 'aiProvider',
    'aiModelInput', 'aiActiveBadge', 'aiProviderHint', 'aiKeyInput', 'aiPersist'].map(id =>
    [id, {style: {}, value: '', innerHTML: '', textContent: '', checked: false}]));
  elements.aiProvider.value = provider;
  elements.aiKeyInput.value = 'test-key';
  const sent = [];
  const context = vm.createContext({
    API: '/api/v1', document: {getElementById: id => elements[id]},
    setTimeout: () => {}, refreshAiStatusInline: () => {},
    fetch: async (url, init) => {
      if (!init) return {json: async () => ({options, active_provider: provider, active_model: 'active-model'})};
      const body = JSON.parse(init.body);
      sent.push(body);
      return {json: async () => ({ok: true, verified: true, provider: body.provider,
        model: body.model || `${body.provider}-configured`, persisted: body.persist})};
    },
  });
  vm.runInContext(escapeFunction + '\n' + functions, context);
  return {context, elements, sent};
}

test('opening settings prefills the active model and keeps provider drafts separate', async () => {
  const {context, elements} = ui();
  await context.openAiSettings();
  assert.equal(elements.aiModelInput.value, 'active-model');
  elements.aiProvider.value = 'openai';
  context.updateAiProviderHint();
  assert.equal(elements.aiModelInput.value, '');
  assert.equal(elements.aiModelInput.placeholder, 'openai-configured');
  elements.aiModelInput.value = 'custom-openai';
  elements.aiProvider.value = 'groq';
  context.updateAiProviderHint();
  assert.equal(elements.aiModelInput.value, 'active-model');
  elements.aiProvider.value = 'openai';
  context.updateAiProviderHint();
  assert.equal(elements.aiModelInput.value, 'custom-openai');
});

for (const provider of options.map(o => o.id)) {
  test(`${provider} sends the custom model with Test & apply`, async () => {
    const {context, elements, sent} = ui(provider);
    await context.openAiSettings();
    elements.aiModelInput.value = '  exact-model-id  ';
    await context.saveAiSettings();
    assert.equal(sent[0].model, 'exact-model-id');
    assert.equal(sent[0].provider, provider);
    assert.equal(sent[0].persist, false);
    assert.ok(elements.aiResult.innerHTML.includes('exact-model-id'));
  });
}

test('blank model requests the provider default and persistence is explicit', async () => {
  const {context, elements, sent} = ui();
  await context.openAiSettings();
  elements.aiModelInput.value = '   ';
  elements.aiPersist.checked = true;
  await context.saveAiSettings();
  assert.equal(sent[0].model, null);
  assert.equal(sent[0].persist, true);
  assert.ok(elements.aiResult.innerHTML.includes('model, and key saved'));
});

test('model names returned by the provider are displayed as text', async () => {
  const {context, elements} = ui();
  await context.openAiSettings();
  elements.aiModelInput.value = '<img src=x onerror=alert(1)>';
  await context.saveAiSettings();
  assert.ok(elements.aiResult.innerHTML.includes('&lt;img'));
  assert.ok(!elements.aiResult.innerHTML.includes('<img'));
});
