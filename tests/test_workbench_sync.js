// Exercise the workbench's actual sync functions without a browser dependency.
// Run: node --test tests/test_workbench_sync.js
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../app/web/workbench.html'), 'utf8');

function section(start, end) {
  const first = html.indexOf(start);
  const last = html.indexOf(end, first);
  assert.ok(first >= 0 && last > first, 'workbench function boundaries exist');
  return html.slice(first, last);
}

test('polling retries a revision when refreshing the view failed', async () => {
  let attempts = 0;
  const context = vm.createContext({
    JOB: 'job-1', API: '/api/v1', SYNC_BUSY: false, LAST_REVISION: 'v0',
    ownWriteInFlight: () => false, setSyncLabel: () => {},
    fetch: async () => ({ok: true, json: async () => ({revision: 'v1'})}),
    applyExternalChange: async () => {
      attempts++;
      if (attempts === 1) throw new Error('temporary network failure');
    },
  });
  vm.runInContext(section('async function syncNow(){', 'function startSync(){'), context);
  await context.syncNow();
  assert.equal(context.LAST_REVISION, 'v0');
  await context.syncNow();
  assert.equal(context.LAST_REVISION, 'v1');
  assert.equal(attempts, 2);
  assert.equal(context.SYNC_BUSY, false);
});

test('sync waits for the current dataset view to finish refreshing', async () => {
  let release;
  let refreshed = false;
  const context = vm.createContext({
    invalidateDatasetCaches: () => {}, refreshUndoBar: async () => {},
    document: {getElementById: id => ({classList: {contains: () => id !== 'view-view'}})},
    loadView: () => new Promise(resolve => { release = resolve; }),
  });
  vm.runInContext(section('async function refreshVisibleSections(', '// A change we did not make'), context);
  const refresh = context.refreshVisibleSections().then(() => { refreshed = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(refreshed, false);
  release();
  await refresh;
  assert.equal(refreshed, true);
});

test('observing notebook cleaning only reads cards without rerunning a stage', async () => {
  let analyses = 0;
  let reads = 0;
  const context = vm.createContext({
    CUR_STAGE: 'missing_values',
    invalidateDatasetCaches: () => {}, refreshUndoBar: async () => {},
    document: {getElementById: id => ({classList: {contains: () => id !== 'view-stages'}})},
    renderStageTabs: () => {}, loadCards: async () => { reads++; },
    selectStage: async () => { analyses++; },
  });
  vm.runInContext(section('async function refreshVisibleSections(', '// A change we did not make'), context);
  await context.refreshVisibleSections({external: true});
  assert.equal(reads, 1);
  assert.equal(analyses, 0);
});

for (const version of [0, 5]) {
  test(`opening version ${version} chooses the correct dataset section`, async () => {
    const steps = [];
    let synced = false;
    const context = vm.createContext({
      JOB: null, LAST_REVISION: null, API: '/api/v1', URLSearchParams,
      window: {location: {search: '?job=job-1'}}, setTimeout: () => {},
      document: {getElementById: () => ({innerHTML: '', textContent: ''})},
      setStepState: () => {}, setDatasetType: () => {},
      goStep: step => steps.push(step), refreshUndoBar: async () => {},
      startSync: () => { synced = true; },
      rememberJobUrl: () => {},
      fetch: async url => ({ok: true, json: async () => url.endsWith('/state')
        ? {active_version: version, revision: `v${version}`}
        : {dataset_type: 'tabular'}}),
    });
    vm.runInContext(section('async function adoptJobFromUrl(){', 'function toast('), context);
    await context.adoptJobFromUrl();
    assert.equal(context.JOB, 'job-1');
    assert.equal(context.LAST_REVISION, `v${version}`);
    assert.deepEqual(steps, [version > 0 ? 'view' : 'profile']);
    assert.equal(synced, true);
  });
}

test('UI job URL persists and copied notebook code reconnects instead of uploading', async () => {
  let copied;
  const location = {href: 'http://127.0.0.1:8721/workbench?theme=dark'};
  const context = vm.createContext({
    JOB:'existing-job', URL,
    window:{location, history:{replaceState: (_,__,url) => {location.href=url;}}},
    document:{getElementById: () => ({style:{}})},
    navigator:{clipboard:{writeText: async code => {copied=code;}}}, toast: () => {},
  });
  vm.runInContext(section('function rememberJobUrl(){', '// If opened from the notebook bridge'), context);
  await context.copyNotebookConnection();
  assert.match(location.href, /theme=dark&job=existing-job/);
  assert.match(copied, /prepro_auto.connect\(/);
  assert.match(copied, /session.current\(\)/);
  assert.doesNotMatch(copied, /launch_file/);
});

test('a delayed state response cannot change the revision of a newly uploaded job', async () => {
  let release;
  const context=vm.createContext({
    JOB:'old-job', API:'/api/v1', SYNC_BUSY:false, LAST_REVISION:'old-v0',
    ownWriteInFlight:()=>false, setSyncLabel:()=>{},
    fetch:()=>new Promise(resolve=>{release=resolve;}),
    applyExternalChange:()=>{throw new Error('wrong job refreshed');},
  });
  vm.runInContext(section('async function syncNow(){', 'function startSync(){'),context);
  const pending=context.syncNow();
  context.JOB='new-job'; context.LAST_REVISION=null;
  release({ok:true,json:async()=>({revision:'old-v1'})});
  await pending;
  assert.equal(context.LAST_REVISION,null);
  assert.equal(context.SYNC_BUSY,false);
});
