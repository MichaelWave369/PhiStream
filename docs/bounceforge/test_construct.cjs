const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const api=require('./construct.js');
const sampleText=fs.readFileSync(path.join(__dirname,'sample_snapshot.json'),'utf8');
const sample=JSON.parse(sampleText);
const fresh=()=>JSON.parse(sampleText);
const projected=api.parse(sampleText);
assert.equal(projected.complete,true);
assert.equal(projected.arms.baseline.latest.holdout_accuracy,.28125);
assert.equal(projected.arms.anc.latest.holdout_accuracy,.3125);
const unknown={stage:'NOT_OBSERVED',step:null,latest_metrics:null,first_metrics:null,initial_sha256:null,final_sha256:null};
const incomplete=fresh();incomplete.status='RECORDED_INCOMPLETE';incomplete.event_count=4;
incomplete.arms.anc=unknown;incomplete.arms.baseline.stage='adaptation';incomplete.arms.baseline.step=100;
incomplete.arms.baseline.latest_metrics=incomplete.arms.baseline.first_metrics;incomplete.arms.baseline.final_sha256=null;
const part=api.project(incomplete);
const wrongPrefix=JSON.parse(JSON.stringify(incomplete));wrongPrefix.event_count=2;assert.throws(()=>api.project(wrongPrefix));
assert.equal(part.complete,false);assert.equal(part.arms.anc.step,null);assert.equal(part.arms.baseline.latest.step,0);
for(const mutate of [
 s=>s.schema='wrong',s=>s.command='execute',s=>s.live_state='RUNNING',s=>s.checkpoint_contents_verified=true,
 s=>s.arms.anc.stage='unknown',s=>s.arms.anc.latest_metrics.holdout_accuracy=1.1,
 s=>s.arms.anc.latest_metrics.train_loss=NaN,s=>s.arms.anc.latest_metrics.step=99,
 s=>s.arms.anc.initial_sha256='0'.repeat(64),s=>s.uncommitted_fragment=true,
 s=>s.arms.anc=unknown,s=>s.event_count=0,s=>s.planned_steps_per_arm=10001,
 s=>s.arms.baseline.initial_sha256='<script>',s=>s.run_id='<script>'
]){const x=fresh();mutate(x);assert.throws(()=>api.project(x));}
assert.throws(()=>api.parse(' '.repeat(api.MAX_BYTES+1)));
assert.throws(()=>api.parse('{invalid'));
function element(){
 return {textContent:'',hidden:false,style:{},dataset:{},children:[],value:'',files:[],
  callbacks:{},query:new Map(),
  querySelector(q){if(!this.query.has(q))this.query.set(q,element());return this.query.get(q)},
  replaceChildren(){this.children=[]},appendChild(e){this.children.push(e)},
  addEventListener(k,f){this.callbacks[k]=f}};
}
const dom=new Map();
const document={getElementById(id){if(!dom.has(id))dom.set(id,element());return dom.get(id)},createElement:element};
const sandbox={document,BounceConstruct:api};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname,'construct-ui.js'),'utf8'),sandbox);
const $=id=>document.getElementById(id);
async function select(text){$('upload').files=[{size:Buffer.byteLength(text),text:async()=>text}];await $('upload').callbacks.change();}
(async()=>{
 assert.equal($('arms').hidden,true);
 await select(sampleText);assert.equal($('arms').hidden,false);
 assert.match($('state').textContent,/Submitted complete/);
 assert.equal($('baseline').querySelector('.va').textContent,'28.1%');
 assert.equal($('anc').querySelector('.va').textContent,'31.3%');
 await select(JSON.stringify(incomplete));assert.match($('state').textContent,/incomplete/);
 assert.equal($('baseline').querySelector('.pct').textContent,'10%');
 assert.equal($('anc').querySelector('.pct').textContent,'—');
 assert.match($('baseline').querySelector('.metric-step').textContent,/step 0/);
 await select('{"bad":true}');assert.equal($('arms').hidden,true);
 assert.equal($('baseline').querySelector('.va').textContent,'—');assert.match($('error').textContent,/Invalid/);
 let release; $('upload').files=[{size:sampleText.length,text:()=>new Promise(r=>release=r)}];
 const pending=$('upload').callbacks.change();
 $('clear').callbacks.click();release(sampleText);await pending;
 assert.equal($('arms').hidden,true);assert.equal($('state').textContent,'No recording selected');
 console.log('PASS: real snapshot, incomplete projection, 18 rejection cases, UI reset and asynchronous stale-import rejection (mock DOM)');
})().catch(e=>{console.error(e);process.exitCode=1});
