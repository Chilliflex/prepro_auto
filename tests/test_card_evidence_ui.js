const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync('app/web/workbench.html','utf8');
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const code=html.slice(html.indexOf('async function toggleCardEvidence('),html.indexOf('// Update the bold confidence'));
function ui(fetch){
  const classes=new Set(['hidden']);
  const host={dataset:{},classList:{contains:c=>classes.has(c),toggle:(c,on)=>on?classes.add(c):classes.delete(c)}};
  const button={setAttribute:(k,v)=>{button[k]=v;}};
  const context=vm.createContext({API:'/api',escapeHtml:esc,fetch,
    document:{getElementById:id=>id.startsWith('evidence-btn')?button:host}});
  vm.runInContext(code,context);
  return {context,host,button};
}
test('evidence expands on demand and closing/reopening uses the saved sample',async()=>{
  let calls=0;
  const {context,host,button}=ui(async()=>{calls++;return {ok:true,json:async()=>({available:false,reason:'old card'})};});
  await context.toggleCardEvidence('card');
  assert.equal(button['aria-expanded'],'true');
  assert.match(host.innerHTML,/old card/);
  await context.toggleCardEvidence('card');
  assert.equal(button['aria-expanded'],'false');
  await context.toggleCardEvidence('card');
  assert.equal(calls,1);
});
test('failed evidence request can be retried',async()=>{
  let calls=0;
  const {context,host}=ui(async()=>{calls++;if(calls===1)throw new Error('offline');return {ok:true,json:async()=>({available:false,reason:'old card'})};});
  await context.toggleCardEvidence('card');
  assert.match(host.textContent,/retry/);
  await context.toggleCardEvidence('card');
  await context.toggleCardEvidence('card');
  assert.equal(calls,2);
});
test('actual values are escaped and missing values and version row numbers are explicit',()=>{
  const {context}=ui();
  const rendered=context.cardEvidenceHtml({available:true,sample_kind:'issue',source_version:0,current_version:2,
    source_shape:[20,2],columns:['amount','note'],focus_columns:['amount'],matching_rows:1,
    rows:[{row_number:7,index_label:'original-6',values:{amount:null,note:'<img src=x onerror=alert(1)>'}}],
    criterion:'missing amount',statistics:{missing_rows:1},row_number_note:'1-based dataset positions',sample_note:'Saved sample'});
  assert.match(rendered,/Dataset row/);assert.match(rendered,/<td>7<\/td>/);
  assert.match(rendered,/∅ missing/);assert.match(rendered,/analysed v0/);
  assert.ok(!rendered.includes('<img'));assert.match(rendered,/&lt;img/);
});
