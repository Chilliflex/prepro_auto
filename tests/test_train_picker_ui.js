const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync('app/web/workbench.html','utf8');
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function customUI(){
 const ids=['mlCustSearch','mlCustTask','mlCustSelect','mlCustHint','mlCustPath','mlCustParams','mlCustFam','mlCustList'];
 const els=Object.fromEntries(ids.map(id=>[id,{value:'',textContent:'',innerHTML:''}]));
 const sent=[],toasts=[];
 const ctx=vm.createContext({ML_CUSTOM:[],API:'/api',attrEsc:esc,escapeHtml:esc,mlEsc:esc,
   document:{getElementById:id=>els[id]},toast:(m)=>toasts.push(m),fetch:async(url,opts)=>{
     sent.push(JSON.parse(opts.body));return {ok:true,json:async()=>({ok:true})};}});
 const a=html.indexOf('/* ---- custom / advanced models ---- */'),b=html.indexOf('/* ---- suggest + model cards ---- */');
 vm.runInContext(html.slice(a,b),ctx);
 return {ctx,els,sent,toasts};
}
test('custom dropdown searches model/library and filters task',()=>{
 const {ctx,els}=customUI();
 vm.runInContext(`ML_ESTIMATORS=[{name:'SVR',path:'sklearn.svm.SVR',library:'scikit-learn',category:'svm',task:'regression',available:true},{name:'SVC',path:'sklearn.svm.SVC',library:'scikit-learn',category:'svm',task:'classification',available:true},{name:'XGBRegressor',path:'xgboost.XGBRegressor',library:'xgboost',category:'boosting',task:'regression',available:false}];`,ctx);
 els.mlCustTask.value='regression';els.mlCustSearch.value='sv';ctx.mlFilterEstimators();
 assert.match(els.mlCustSelect.innerHTML,/SVR/);assert.ok(!els.mlCustSelect.innerHTML.includes('SVC'));
 els.mlCustSearch.value='xgboost';ctx.mlFilterEstimators();
 assert.match(els.mlCustSelect.innerHTML,/disabled/);assert.match(els.mlCustSelect.innerHTML,/needs install/);
});
test('dropdown configuration is checked and IDs stay unique after removing a model',async()=>{
 const {ctx,els,sent}=customUI();
 els.mlCustSelect.value='sklearn.svm.SVR';els.mlCustParams.value='{"C":10}';els.mlCustFam.value='ml';
 await ctx.mlAddCustom();await ctx.mlAddCustom();ctx.mlDelCustom(0);await ctx.mlAddCustom();
 assert.equal(sent[0].estimator,'sklearn.svm.SVR');assert.equal(sent[0].params.C,10);
 assert.deepEqual(ctx.ML_CUSTOM.map(m=>m.id),['custom_2','custom_3']);
});
test('non-object init params are rejected before an API request',async()=>{
 const {ctx,els,sent}=customUI();els.mlCustSelect.value='sklearn.svm.SVR';els.mlCustParams.value='[1,2]';
 await ctx.mlAddCustom();assert.equal(sent.length,0);assert.equal(ctx.ML_CUSTOM.length,0);
});
test('training uses exactly the target, group split, size, folds and seed selected in Phase 1',()=>{
 const elements={mlModels:{value:'linear'},mlTarget:{value:'old_target'},mlGoal:{value:'predict price'},
   mlTest:{value:'.3'},mlCv:{value:'3'}};
 const ctx=vm.createContext({ML_CUSTOM:[],AI_EXTRAS:null,
   document:{getElementById:id=>elements[id],querySelector:()=>({value:'strict'})},
   mlTuningValue:()=> 'auto',mlTuningBudget:()=>25,mlForecastSpec:()=>({}),
   splitSpec:()=>({target:'Price',group_column:'property',time_column:null,test_size:.25,cv_folds:4,random_state:73,training_mode:'trusted'})});
 vm.runInContext(html.slice(html.indexOf('function mlSpec('),html.indexOf('// Forecast fields')),ctx);
 const spec=ctx.mlSpec();assert.equal(spec.target,'Price');assert.equal(spec.group_column,'property');
 assert.equal(spec.test_size,.25);assert.equal(spec.cv_folds,4);assert.equal(spec.random_state,73);
});
test('AI training waits for asynchronous target and split selection to finish',async()=>{
 let done,trained=false;const pending=new Promise(r=>{done=r;});
 const ctx=vm.createContext({AI_PLAN:{},toast:()=>{},aiApply:()=>pending,mlTrain:()=>{trained=true;}});
 vm.runInContext(html.slice(html.indexOf('async function aiApplyRun('),html.indexOf('/* ---- playground + export ---- */')),ctx);
 const run=ctx.aiApplyRun();await Promise.resolve();assert.equal(trained,false);
 done();await run;assert.equal(trained,true);
});
test('candidate search reaches outside the shortlist without clearing selected models',()=>{
 const elements={candSearch:{value:'support'},candFamily:{value:''},mlCards:{innerHTML:''},candMoreBtn:{},candCount:{}};
 const ctx=vm.createContext({CAND_ROWS:[
   {model_id:'linear',display_name:'Linear baseline',family:'linear',available:true,preselected:true},
   {model_id:'svr',display_name:'Support vector regressor',family:'svm',available:true}],
   CAND_SELECTED:new Set(['linear']),CAND_SHOW_ALL:false,CAND_BASELINE:'linear',escapeHtml:esc,attrEsc:esc,
   toast:()=>{},document:{getElementById:id=>elements[id]}});
 vm.runInContext(html.slice(html.indexOf('function candRender('),html.indexOf('async function mlTrainSelected(')),ctx);
 ctx.candRender();assert.match(elements.mlCards.innerHTML,/Support vector/);
 assert.ok(!elements.mlCards.innerHTML.includes('Linear baseline'));assert.equal(ctx.CAND_SELECTED.has('linear'),true);
 elements.candSearch.value='';ctx.candRender();assert.match(elements.mlCards.innerHTML,/Linear baseline/);
});
