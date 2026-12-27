/* R003 read-only renderer. No model, network, authority or process control. */
(function (root) {
  'use strict';
  const SCHEMA = 'bounceforge.construct.snapshot.v1';
  const STAGES = ['genesis', 'ingestion', 'adaptation', 'verification', 'crystallization', 'emergence'];
  const ARMS = ['baseline', 'anc'];
  const METRICS = ['train_loss', 'train_accuracy', 'holdout_loss', 'holdout_accuracy'];
  const MAX_BYTES = 256 * 1024;
  const hash = v => typeof v === 'string' && /^[0-9a-f]{64}$/.test(v);
  const whole = (v, min, max) => Number.isInteger(v) && v >= min && v <= max;
  const num = (v, max = 1e12) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= max;
  const need = (condition, reason) => { if (!condition) throw new Error(reason); };
  function shape(v, keys) {
    return v !== null && typeof v === 'object' && !Array.isArray(v) &&
      Object.keys(v).length === keys.length && keys.every(k => Object.prototype.hasOwnProperty.call(v, k));
  }
  function metric(m, planned) {
    need(m && whole(m.step, 0, planned), 'Invalid metric step');
    need(shape(m, ['step', ...METRICS, ...(m.step ? ['gradient_norm'] : [])]), 'Invalid metric fields');
    need(METRICS.every(k => num(m[k], k.endsWith('accuracy') ? 1 : 1e12)), 'Invalid measured metric');
    if (m.step) need(num(m.gradient_norm), 'Invalid gradient norm');
    return {step:m.step, ...Object.fromEntries(METRICS.map(k=>[k,m[k]])), ...(m.step ? {gradient_norm:m.gradient_norm}: {})};
  }
  function arm(s, planned) {
    need(shape(s, ['stage','step','latest_metrics','first_metrics','initial_sha256','final_sha256']), 'Invalid arm fields');
    if (s.stage === 'NOT_OBSERVED') {
      need(['step','latest_metrics','first_metrics','initial_sha256','final_sha256'].every(k => s[k] === null), 'Unobserved arm contains evidence');
      return {stage:s.stage, step:null, latest:null, initial:null, initialHash:null, finalHash:null};
    }
    need(STAGES.includes(s.stage) && whole(s.step, 0, planned) && hash(s.initial_sha256), 'Invalid observed arm');
    const terminal = ['crystallization','emergence'].includes(s.stage);
    need(terminal ? s.step === planned && hash(s.final_sha256) : s.final_sha256 === null, 'Invalid checkpoint state');
    let latest = null, initial = null;
    if (['genesis','ingestion'].includes(s.stage)) {
      need(s.step === 0 && s.latest_metrics === null && s.first_metrics === null, 'Premature metrics');
    } else {
      initial = metric(s.first_metrics, planned); latest = metric(s.latest_metrics, planned);
      need(initial.step === 0 && latest.step <= s.step, 'Inconsistent metric progress');
      if (latest.step === 0) need(METRICS.every(k=>latest[k] === initial[k]), 'Inconsistent initial metrics');
      need(s.stage === 'adaptation' ? s.step > 0 && latest.step < s.step : latest.step === s.step, 'Invalid measurement ordering');
    }
    return {stage:s.stage, step:s.step, latest, initial, initialHash:s.initial_sha256, finalHash:s.final_sha256};
  }
  function matchesPrefix(a, count, planned, every, n) {
    let stage, step=null, measured=null;
    if(count===0) stage='NOT_OBSERVED';
    else if(count===1){stage='genesis';step=0;}
    else if(count===2){stage='ingestion';step=0;}
    else if(count===3){stage='verification';step=0;measured=0;}
    else if(count<=3+2*n){
      const offset=count-3, point=Math.ceil(offset/2);
      stage=offset%2?'adaptation':'verification';
      step=Math.min(point*every,planned);
      measured=stage==='adaptation'?Math.min((point-1)*every,planned):step;
    }else{stage=count===4+2*n?'crystallization':'emergence';step=planned;measured=planned;}
    return a.stage===stage && a.step===step && (a.latest?a.latest.step:null)===measured;
  }
  function project(s) {
    const keys=['schema','run_id','status','source','authority','live_state','training_started_by_bridge',
      'checkpoint_contents_verified','hardware_attested','event_count','expected_event_count',
      'uncommitted_fragment','last_elapsed_s','planned_steps_per_arm','arms'];
    need(shape(s,keys) && s.schema===SCHEMA, 'Unsupported snapshot schema');
    need(typeof s.run_id === 'string' && /^run-[0-9a-f]{12}$/.test(s.run_id), 'Invalid run identifier');
    need(s.source==='OPERATOR_SELECTED_LOCAL_RECORDING' && s.authority==='RESEARCH_ONLY_NOT_A_RELEASE' &&
      s.live_state==='UNKNOWN' && s.training_started_by_bridge===false &&
      s.checkpoint_contents_verified===false && s.hardware_attested===false, 'Unsupported authority or runtime claims');
    const complete=s.status==='RECORDED_COMPLETE_HASH_BOUND';
    need(complete || s.status==='RECORDED_INCOMPLETE', 'Unknown recording status');
    const planned=s.planned_steps_per_arm;
    need(whole(planned,1,10000) && whole(s.expected_event_count,14,40010) &&
      (s.expected_event_count-10)%4===0 && (s.expected_event_count-10)/4<=planned &&
      whole(s.event_count,0,s.expected_event_count) && typeof s.uncommitted_fragment==='boolean', 'Invalid recording counts');
    need(s.event_count ? num(s.last_elapsed_s) : s.last_elapsed_s===null, 'Invalid elapsed time');
    need(shape(s.arms,ARMS),'Invalid arm identifiers');
    let baseline=arm(s.arms.baseline,planned), anc=arm(s.arms.anc,planned);
    const observed=baseline.stage!=='NOT_OBSERVED';
    need(observed === (s.event_count>0), 'Inconsistent observed event count');
    if(anc.stage!=='NOT_OBSERVED') need(baseline.stage==='emergence' && anc.initialHash===baseline.initialHash,'Invalid arm ordering');
    const n=(s.expected_event_count-10)/4, perArm=5+2*n;
    let viable=false;
    for(let every=1;every<=planned;every++){
      if(Math.ceil(planned/every)!==n)continue;
      if(matchesPrefix(baseline,Math.min(s.event_count,perArm),planned,every,n) &&
         matchesPrefix(anc,Math.max(0,s.event_count-perArm),planned,every,n)){viable=true;break;}
    }
    need(viable,'Recording counts disagree with the observed stage/step prefix');
    if(complete) need(!s.uncommitted_fragment && s.event_count===s.expected_event_count &&
       baseline.stage==='emergence' && anc.stage==='emergence','Incomplete claimed complete recording');
    return {runId:s.run_id, complete, planned, count:s.event_count, total:s.expected_event_count,
      fragment:s.uncommitted_fragment, elapsed:s.last_elapsed_s, arms:{baseline,anc}};
  }
  function parse(text) {
    need(typeof text==='string' && new TextEncoder().encode(text).length<=MAX_BYTES,'Snapshot size limit exceeded');
    return project(JSON.parse(text));
  }
  const api=Object.freeze({project,parse,MAX_BYTES,STAGES:Object.freeze(STAGES.slice())});
  if(typeof module==='object' && module.exports) module.exports=api;
  else root.BounceConstruct=api;
})(typeof globalThis==='object'?globalThis:this);
