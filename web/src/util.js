/** Scrolls one list to show something in it. scrollIntoView would also move the page when the list is in a hidden window. */
export const reveal=(box,e)=>{if(!box?.clientHeight)return;const b=box.getBoundingClientRect(),r=e.getBoundingClientRect();if(r.top<b.top||r.height>b.height)box.scrollTop+=r.top-b.top-8;else if(r.bottom>b.bottom)box.scrollTop+=r.bottom-b.bottom+8};
export const $=s=>document.querySelector(s);
export const el=(t,p={},...k)=>{const e=document.createElement(t);for(const[a,v]of Object.entries(p)){if(v==null)continue;if(a=='class')e.className=v;else if(a=='style')e.style.cssText=v;else if(a.startsWith('on')||a in e&&!a.startsWith('aria'))e[a]=v;else e.setAttribute(a,v)}e.append(...k.flat(3).filter(x=>x!=null&&x!==false));return e};
export const bytes=b=>Uint8Array.from(atob(b),c=>c.charCodeAt(0));
export const ramp=rgb=>{const b=bytes(rgb),s=[];for(let i=0;i<256;i+=5)s.push(`rgb(${b[i*3]},${b[i*3+1]},${b[i*3+2]})`);return`linear-gradient(90deg,${s.join()})`};
export const num=v=>v==null||!isFinite(v)?'no data':Math.abs(v)>=1e5||v&&Math.abs(v)<.001?v.toExponential(2):(+v.toPrecision(5)).toString();
export const unit=u=>!u||u=='None'||u=='1'?'':u=='%'?' %':' '+u;
export const when=t=>t?t.slice(0,16).replace('T',' ')+' UTC':'';
export const py=v=>typeof v=='string'?"'"+v.replace(/\\/g,'\\\\').replace(/'/g,"\\'").replace(/\n/g,'\\n').replace(/\r/g,'\\r')+"'":Array.isArray(v)?'('+v.map(py).join(', ')+')':v===true?'True':v===false?'False':v==null?'None':String(v);
export const deg=(a,o)=>`${Math.abs(a).toFixed(2)}° ${a<0?'S':'N'}, ${Math.abs(o).toFixed(2)}° ${o<0?'W':'E'}`;
export const at=(rgb,t)=>{const i=Math.max(0,Math.min(255,Math.floor(t*256)))*3;return`rgb(${rgb[i]},${rgb[i+1]},${rgb[i+2]})`};
export const hues=['#ff5d8f','#25c4b4','#f5b91f','#9a7bff','#ff8a3c','#7cc242'];
