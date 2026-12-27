// Headless JS logic test with mocked DOM/canvas. Not a real browser rendering test.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync(require('path').join(__dirname,'observatory.html'),'utf8');
const data=page.match(/<script id="bundled" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=page.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
const ctx=new Proxy({}, {get:(o,k)=>o[k]??(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const dom={bundled:{textContent:data},metric:{value:'holdout_loss'}};
const document={getElementById:id=>dom[id]??(dom[id]={getContext:()=>ctx,files:[]})};
const sandbox={document,JSON,console};vm.createContext(sandbox);vm.runInContext(js,sandbox);
assert.equal(dom.ba.textContent,'28.1%');assert.equal(dom.aa.textContent,'31.3%');
dom.prev.onclick();assert.match(dom.progress.textContent,/900/);
dom.next.onclick();assert.match(dom.progress.textContent,/1000/);
vm.runInContext('load(bundled)',sandbox);
assert.throws(()=>vm.runInContext('load([{schema:"no"}])',sandbox),/Unrecognized/);
dom.metric.value='train_loss';dom.metric.onchange();
dom.reset.onclick();assert.equal(dom.error.textContent,'');
console.log('PASS: bundled event replay, navigation, metrics, invalid input rejection, reset (mock DOM only)');
