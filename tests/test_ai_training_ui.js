const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('app/web/workbench.html', 'utf8');
function extract(name, next) { return html.slice(html.indexOf(`function ${name}(`), html.indexOf(`function ${next}(`)); }
const escape = s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

test('rich training plan shows tradeoffs, safe model reasons, and engine ranges', ()=>{
  const ctx=vm.createContext({mlEsc:escape});
  vm.runInContext(extract('aiGuidanceHtml', 'aiApply'), ctx);
  const rendered=ctx.aiGuidanceHtml({model_reasons:{linear:'<script>bad</script>'},
    setting_guidance:[{setting:'cv_folds',why:'variance',increase_when:'more data',decrease_when:'few events'}],
    preparation_advice:['review units'], derived:{tuning_plan:{models:[{model_id:'ridge', method:'grid', n_fits:12,
      method_reason:'small space', space:[{param:'model__alpha',values:[.1,1,10]}], notes:[]}]}}});
  assert.match(rendered,/Increase when/);
  assert.match(rendered,/more data/);
  assert.match(rendered,/model__alpha/);
  assert.match(rendered,/\[0.1,1,10\]/);
  assert.match(rendered,/&lt;script&gt;/);
  assert.ok(!rendered.includes('<script>'));
});

test('ordinary regression graph does not connect unordered samples', ()=>{
  let traces;
  const ctx=vm.createContext({mlEsc:escape,EVAL_C:{},EVAL_CFG:{},evalLayout:()=>({xaxis:{}}),
    Plotly:{newPlot:(id,t)=>{traces=t;}}});
  vm.runInContext(extract('evalDrawOverRows','evalDrawPvA'),ctx);
  ctx.evalDrawOverRows({t:[0,1],actual:[100,1],predicted:[90,2]}, {}, {});
  assert.equal(traces[0].mode,'markers');
  assert.equal(traces[1].mode,'markers');
});

test('AI request includes selected target and failed request hides approval', async()=>{
  let sent;
  const elements={aiGoal:{value:'Predict prices'},aiTarget:{value:'Price'},aiPlanOut:{},
    aiPlanActs:{classList:{add:()=>{},remove:()=>{}}}};
  const ctx=vm.createContext({JOB:'job',API:'/api',toast:()=>{},aiRender:()=>{},
    document:{getElementById:id=>elements[id]},
    fetch:async(url,opts)=>{sent=JSON.parse(opts.body);return {ok:true,json:async()=>({ok:false,reason:'retry'})};},
    mlEsc:escape});
  const code=html.slice(html.indexOf('let AI_PLAN ='),html.indexOf('function aiRender('));
  vm.runInContext(code,ctx);
  await ctx.aiPlan();
  assert.equal(sent.target,'Price');
  assert.equal(sent.instruction,'Predict prices');
  assert.match(elements.aiPlanOut.innerHTML,/retry/);
});
