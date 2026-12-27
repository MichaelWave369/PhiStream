'use strict';
/* Host UI: only file selection and clear; no use of network or executable fields. */
(function (document, api) {
  const $ = id => document.getElementById(id);
  const stageNames = {genesis:'Genesis',ingestion:'Ingestion',adaptation:'Adaptation',
    verification:'Verification',crystallization:'Crystallization',emergence:'Emergence · candidate'};
  let generation=0;
  function clear(message='No recording selected') {
    $('arms').hidden=true; $('state').textContent=message; $('detail').textContent=''; $('error').textContent='';
    for(const id of ['baseline','anc']){
      const card=$(id);
      for(const cls of ['.pct','.tl','.vl','.ta','.va']) card.querySelector(cls).textContent='—';
      for(const cls of ['.phase','.steps','.metric-step']) card.querySelector(cls).textContent='';
      card.querySelector('.stage-list').replaceChildren();
      card.querySelector('.ring').style.background='';
    }
  }
  function showArm(id, a, planned) {
    const card=$(id), put=(q,t)=>card.querySelector(q).textContent=t;
    const observed=a.step!==null;
    const pct=observed ? a.step/planned*100 : 0;
    put('.pct',observed?Math.round(pct)+'%':'—');
    card.querySelector('.ring').style.background='conic-gradient(var(--accent) '+pct+'%,#314757 '+pct+'%)';
    put('.phase',observed?stageNames[a.stage]:'Not observed');
    put('.steps',observed?'Step '+a.step+' / '+planned:'No recorded steps');
    const m=a.latest;
    put('.tl',m?m.train_loss.toFixed(3):'—');put('.vl',m?m.holdout_loss.toFixed(3):'—');
    put('.ta',m?(m.train_accuracy*100).toFixed(1)+'%':'—');put('.va',m?(m.holdout_accuracy*100).toFixed(1)+'%':'—');
    put('.metric-step',m?'Most recent measurement: step '+m.step:'No recorded verification metrics');
    const phases=card.querySelector('.stage-list');phases.replaceChildren();
    // Adaptation and verification interleave; show the latest stage, not
    // a fictitious one-way list of completed operations.
    for(const stage of api.STAGES) {
      const el=document.createElement('li');
      el.textContent=stageNames[stage];
      el.dataset.current=String(a.stage===stage);
      let seen=false;
      if(observed){
        seen=stage==='genesis' || (stage==='ingestion' && a.stage!=='genesis') ||
          (stage==='verification' && m!==null) || (stage==='adaptation' && a.step>0) ||
          (stage==='crystallization' && a.finalHash!==null) || (stage==='emergence' && a.stage==='emergence');
      }
      el.dataset.observed=String(seen);phases.appendChild(el);
    }
  }
  function show(s) {
    $('state').textContent=s.complete?'Submitted complete, hash-bound recording':'Submitted incomplete recording';
    $('detail').textContent=s.runId+' · '+s.count+' / '+s.total+' recorded events'+(s.fragment?' · final fragment excluded':'')+' · process state unknown';
    showArm('baseline',s.arms.baseline,s.planned);showArm('anc',s.arms.anc,s.planned);
    $('arms').hidden=false;
  }
  $('clear').addEventListener('click',()=>{generation++;$('upload').value='';clear();});
  $('upload').addEventListener('change',async()=>{
    const token=++generation; clear('Reading selected recording…');
    try{
      const file=$('upload').files[0];
      if(!file){clear();return;}
      if(file.size>api.MAX_BYTES) throw new Error('size');
      const text=await file.text();
      if(token!==generation)return;
      show(api.parse(text));
    }catch(_){
      if(token!==generation)return;
      clear('Recording rejected');$('error').textContent='Invalid or unsupported snapshot. Select a new R002 JSON recording.';
    }
  });
  clear();
})(document,globalThis.BounceConstruct);
