// One connection to the kernel. Everything the page does to data is a piece of Python sent through run().
// the key comes with the first link and is remembered, so the plain address and reloads work too
export const token=(()=>{const h=location.hash.slice(1);try{if(h)localStorage.setItem('studio-key',h);return h||localStorage.getItem('studio-key')||''}catch{return h}})();
const on={};export const listen=(t,f)=>(on[t]??=[]).push(f);const emit=(t,m)=>(on[t]||[]).forEach(f=>f(m));
let ws,ref=0,tries=0;const waiting=new Map(),jobs=new Map(),early=new Map();export const kernel={busy:false,up:false};
export const get=async(p,o={})=>{const r=await fetch('/api/'+p,{...o,headers:{'X-Token':token}});if(r.status==403)throw Error('Open the full link that Studio printed when it started.');const j=await r.json();if(j.error)throw Error(j.error);return j};
const blobs=new Map();export const blob=h=>{if(!blobs.has(h))blobs.set(h,fetch('/api/blob/'+h,{headers:{'X-Token':token}}).then(r=>{if(!r.ok){blobs.delete(h);throw Error('Image data is missing')}return r.arrayBuffer()}));return blobs.get(h)};
export const keepBlobs=s=>{for(const k of blobs.keys())if(!s.has(k))blobs.delete(k)};
const raw=o=>{if(ws?.readyState!=1)throw Error('Python is not connected yet');ws.send(JSON.stringify(o))};
// printed text can arrive after the reply, so a job ends only when Python has also said it is idle again
const deliver=(j,m)=>{if(m.kind=='execute_reply'||m.kind=='complete_reply')j.reply=m.content;else if(m.kind=='status')j.idle||=m.content.execution_state=='idle';else if(m.kind!='execute_input')j.on?.(m);if(j.reply&&(j.idle||m.kind=='complete_reply')){jobs.delete(m.id);j.done(j.reply)}};
/** Runs Python. `on` receives outputs as they arrive; the promise settles when it finishes. */
export const run=(code,{on,history=true}={})=>new Promise((done,fail)=>{const r=++ref;waiting.set(r,{on,done});try{raw({op:'run',code,ref:r,history})}catch(e){waiting.delete(r);fail(e)}});
export const complete=(code,pos)=>new Promise((done,fail)=>{const r=++ref;waiting.set(r,{done});try{raw({op:'complete',code,pos,ref:r})}catch(e){waiting.delete(r);fail(e)}});
/** Runs an expression quietly and returns its value. */
export const ask=async e=>{let out;const r=await run(`import json as _j; print('\\x1e'+_j.dumps(${e}))`,{history:false,on:m=>{if(m.kind=='stream'&&m.content.text.includes('\x1e'))out=m.content.text.split('\x1e')[1]}});if(r.status=='error')throw Error(r.evalue);return JSON.parse(out)};
export const control=op=>raw({op});
export function connect(){ws=new WebSocket(`ws://${location.host}/api/ws`);ws.onopen=()=>ws.send(token);
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.type=='hello'){kernel.up=true;kernel.busy=m.busy;tries=0;emit('status')}
    else if(m.type=='sent'){const j=waiting.get(m.ref);waiting.delete(m.ref);jobs.set(m.id,j);(early.get(m.id)||[]).forEach(x=>deliver(j,x));early.delete(m.id)}
    else if(m.type=='kernel'){if(m.kind=='status'){kernel.busy=m.content.execution_state=='busy';emit('status')}const j=jobs.get(m.id);if(j)deliver(j,m);else{if(early.size>200)early.clear();early.set(m.id,[...(early.get(m.id)||[]),m])}}
    else if(m.type=='restarted'){for(const j of jobs.values())j.done({status:'aborted'});jobs.clear();emit('restarted')}
    else emit(m.type,m)};
  ws.onclose=e=>{kernel.up=false;for(const j of[...jobs.values(),...waiting.values()])j.done({status:'aborted'});jobs.clear();waiting.clear();emit('status');if(e.code==4403)return emit('refused');setTimeout(connect,Math.min(5000,400*2**tries++))}}
