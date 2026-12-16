// Fronts and free drawing on a canvas above the map, with the standard symbols.
import {blob} from './api.js';
const RED='#ff3b30',BLUE='#3d7bff',R=Math.PI/180;
export const FRONTS=['cold','warm','stationary','occluded','trough','dryline','squall'],ONE=['high','low','text','mark'];
/** Walks along a screen line, calling f(x, y, angle, i) every `gap` pixels, starting half a gap in. */
function along(p,gap,f){let d=gap/2,i=0;for(let k=1;k<p.length;k++){const[a,b]=p[k-1],[x,y]=p[k],l=Math.hypot(x-a,y-b);while(d<=l&&l){const t=d/l;f(a+(x-a)*t,b+(y-b)*t,Math.atan2(y-b,x-a),i++);d+=gap}d-=l}}
const path=(g,p)=>{g.beginPath();p.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y))};
/** Teeth and half circles sit to the left of the way the line runs. On a screen y points down, so left is up after turning. */
const tooth=(g,x,y,a,c,side=1,s=7)=>{g.save();g.translate(x,y);g.rotate(a);g.scale(1,side);g.beginPath();g.moveTo(-s,0);g.lineTo(0,-s*1.45);g.lineTo(s,0);g.closePath();g.fillStyle=c;g.fill();g.restore()},bump=(g,x,y,a,c,side=1,s=7,open)=>{g.save();g.translate(x,y);g.rotate(a);g.scale(1,side);g.beginPath();g.arc(0,0,s,Math.PI,0);g.closePath();g.fillStyle=g.strokeStyle=c;open?g.stroke():g.fill();g.restore()};
/** Draws one line of a kind through screen points. */
export function strokeKind(g,k,p,c,w=3){g.lineJoin=g.lineCap='round';g.lineWidth=w;g.strokeStyle=c;g.setLineDash([]);
  if(k=='stationary'){// red and blue stretches take turns, each with its symbol
    const gap=26;let on=0,left=gap;const seg=(a,b,i)=>{g.strokeStyle=i%2?RED:BLUE;g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()};for(let q=1;q<p.length;q++){let a=p[q-1];const b=p[q];let l=Math.hypot(b[0]-a[0],b[1]-a[1]);while(l>left){const t=left/l,m=[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t];seg(a,m,on);on++;l-=left;left=gap;a=m}seg(a,b,on);left-=l}along(p,gap,(x,y,a,i)=>i%2?bump(g,x,y,a,RED,-1):tooth(g,x,y,a,BLUE));return}
  if(k=='trough')g.setLineDash([10,7]);if(k=='squall')g.setLineDash([14,5,2,5,2,5]);path(g,p);g.stroke();g.setLineDash([]);
  if(k=='cold')along(p,26,(x,y,a)=>tooth(g,x,y,a,c));if(k=='warm')along(p,26,(x,y,a)=>bump(g,x,y,a,c));if(k=='occluded')along(p,20,(x,y,a,i)=>i%2?bump(g,x,y,a,c):tooth(g,x,y,a,c));if(k=='dryline'){g.lineWidth=1.8;along(p,15,(x,y,a)=>bump(g,x,y,a,c,1,6,true))}
  if(k=='arrow'&&p.length>1){const[x,y]=p.at(-1);let i=p.length-2;while(i>0&&Math.hypot(p[i][0]-x,p[i][1]-y)<8)i--;const a=Math.atan2(y-p[i][1],x-p[i][0]);g.save();g.translate(x,y);g.rotate(a);g.beginPath();g.moveTo(3,0);g.lineTo(-13,-7);g.lineTo(-13,7);g.closePath();g.fillStyle=c;g.fill();g.restore()}}
const word=(g,t,x,y,c,f)=>{g.font=f;g.textAlign='center';g.textBaseline='middle';g.lineJoin='round';g.lineWidth=4;g.strokeStyle='rgba(0,0,0,.8)';g.strokeText(t,x,y);g.fillStyle=c;g.fillText(t,x,y)};
export function drawShape(g,s,proj){const p=s.xy.map(proj);g.globalAlpha=1;if(ONE.includes(s.k)){if(!p[0])return;const[x,y]=p[0];if(s.k=='text')word(g,s.t,x,y,s.color,'650 15px Archivo Variable');else if(s.k=='mark'){g.lineWidth=4;g.strokeStyle='rgba(0,0,0,.7)';g.beginPath();g.arc(x,y,7,0,7);g.stroke();g.lineWidth=2.4;g.strokeStyle=s.color;g.stroke();if(s.t)word(g,s.t,x,y-18,'#fff','650 13px Archivo Variable')}else{word(g,s.k=='high'?'H':'L',x,y,s.color,'800 25px Archivo Variable');if(s.t)word(g,s.t,x,y+20,'#fff','650 12px Archivo Variable')}return}
  // the far side of the globe cuts a line into pieces
  const parts=[[]];for(const q of p)if(q)parts.at(-1).push(q);else if(parts.at(-1).length)parts.push([]);for(const q of parts)if(q.length>1){if(s.k=='area'){path(g,q);g.globalAlpha=.22;g.fillStyle=s.color;g.fill();g.globalAlpha=1}strokeKind(g,s.k,q,s.color,s.w);if(s.t){const m=q[q.length>>1];word(g,s.t,m[0],m[1]-16,'#fff','650 13px Archivo Variable')}}}
export class Drawing{
  constructor(view,spec){this.view=view;this.map=view.map;this.spec=spec;this.step=view.step||0;this.c=document.createElement('canvas');this.c.className='wind';this.map.getCanvasContainer().append(this.c);this.paint=()=>this.draw();this.map.on('render',this.paint);this.load()}
  frame(){return this.spec.frames[Math.min(this.step,this.spec.frames.length-1)]}
  async load(){const k=this.key=this.frame().shapes,d=JSON.parse(new TextDecoder().decode(await blob(k)));if(this.key!=k)return;this.d=d;this.last=null;this.draw();this.onload?.()}
  at0(i){this.step=i;if(this.frame().shapes!=this.key)this.load()}
  set(s){this.spec=s;this.last=null;if(this.frame().shapes!=this.key)this.load();else this.draw()}
  remove(){this.gone=true;this.map.off('render',this.paint);this.c.remove()}
  place(q){const m=this.map;return m.transform.isLocationOccluded?.({lng:q[0],lat:q[1]})?null:(x=>[x.x,x.y])(m.project(q))}
  draw(){if(!this.d||this.gone)return;const r=this.map.getContainer(),k=devicePixelRatio,W=r.clientWidth,H=r.clientHeight,c=this.map.getCenter(),key=[W,H,c.lng,c.lat,this.map.getZoom(),this.map.getPitch(),this.map.getBearing(),this.spec.opacity,this.spec.visible].join();if(!W||key==this.last)return;this.last=key;this.c.width=Math.round(W*k);this.c.height=Math.round(H*k);this.c.style.width=W+'px';this.c.style.height=H+'px';this.c.hidden=!this.spec.visible;this.c.style.opacity=this.spec.opacity;if(!this.spec.visible)return;const g=this.c.getContext('2d');g.setTransform(k,0,0,k,0,0);const flat=!this.map.transform.isLocationOccluded||this.map.getProjection?.()?.type!='globe',mid=c.lng;for(const s of this.d){let sh=0;if(flat){const a=s.xy[0][0];sh=360*Math.round((mid-a)/360)}drawShape(g,s,q=>this.place([q[0]+sh,q[1]]))}}
}
/** Draws with the mouse: click to add points, double click or Enter to finish, Backspace to take one back, Escape to stop. */
export class Pen{
  constructor(view,kind,color,done,say){Object.assign(this,{view,kind,color,done,p:[]});this.one=ONE.includes(kind);this.c=document.createElement('canvas');this.c.className='wind';view.map.getCanvasContainer().append(this.c);view.el.classList.add('drawing');view.map.doubleClickZoom.disable();this.say=say;this.hint();
    this.click=e=>{const q=e.lngLat.toArray();if(this.p.length&&Math.hypot(...[0,1].map(i=>this.px(this.p.at(-1))[i]-this.px(q)[i]))<4)return;this.p.push(q);if(this.one)this.finish();else{this.hint();this.draw()}};this.move=e=>{this.tip=e.lngLat.toArray();this.draw()};this.dbl=e=>{e.preventDefault();this.finish()};this.key=e=>{if(e.target.closest?.('input,textarea,.cm-editor'))return;if(e.key=='Enter')this.finish();else if(e.key=='Escape')this.stop();else if(e.key=='Backspace'){this.p.pop();this.draw()}else return;e.preventDefault();e.stopPropagation()};this.see=()=>this.draw();
    view.map.on('click',this.click);view.map.on('mousemove',this.move);view.map.on('dblclick',this.dbl);view.map.on('move',this.see);addEventListener('keydown',this.key,true)}
  px(q){const a=this.view.map.project(q);return[a.x,a.y]}
  hint(){this.say(this.one?'Click the place for it. Escape stops.':this.p.length?'Click to add points. Double click or press Enter to finish.':'Click where it starts. Teeth point to the left of the way you draw.')}
  draw(){const r=this.view.map.getContainer(),k=devicePixelRatio,W=r.clientWidth,H=r.clientHeight;this.c.width=W*k;this.c.height=H*k;this.c.style.width=W+'px';this.c.style.height=H+'px';const g=this.c.getContext('2d');g.setTransform(k,0,0,k,0,0);const q=[...this.p,...(this.tip?[this.tip]:[])].map(x=>this.px(x));if(q.length>1&&!this.one)strokeKind(g,this.kind=='area'?'line':this.kind,q,this.color);for(const[x,y]of q.slice(0,this.p.length)){g.beginPath();g.arc(x,y,3.5,0,7);g.fillStyle='#fff';g.fill()}}
  finish(){const n=this.p.length,least=this.one?1:this.kind=='area'?3:2;if(n<least)return this.say(`That needs at least ${least} points. Escape stops.`);const p=this.p.map(([o,a])=>[a,(o+540)%360-180]);this.p=[];this.tip=null;this.draw();this.hint();this.done(this.kind,p)}
  stop(){const v=this.view;if(this.gone)return;this.gone=true;v.map.off('click',this.click);v.map.off('mousemove',this.move);v.map.off('dblclick',this.dbl);v.map.off('move',this.see);removeEventListener('keydown',this.key,true);v.map.doubleClickZoom.enable();v.el.classList.remove('drawing');this.c.remove();this.say('');this.ended?.()}
}
/** Handles on one shape's points, to drag it into place. */
export class Knobs{
  constructor(view,shape,moved){this.view=view;this.s=shape;this.e=shape.c.map((q,i)=>{const b=document.createElement('button');b.className='knob';b.setAttribute('aria-label','Point '+(i+1));b.onpointerdown=e=>{e.preventDefault();e.stopPropagation();b.setPointerCapture(e.pointerId);b.onpointermove=m=>{const r=view.box.getBoundingClientRect(),l=view.map.unproject([m.clientX-r.left,m.clientY-r.top]);this.s.c[i]=[l.lng,l.lat];this.put()};b.onpointerup=()=>{b.onpointermove=b.onpointerup=null;moved(this.s.c.map(([o,a])=>[a,(o+540)%360-180]))}};view.el.append(b);return b});this.put=()=>this.s.c.forEach((q,i)=>{const a=view.map.project(q),o=view.map.transform.isLocationOccluded?.({lng:q[0],lat:q[1]});this.e[i].style.left=a.x+'px';this.e[i].style.top=a.y+'px';this.e[i].hidden=!!o});view.map.on('move',this.put);this.put()}
  remove(){this.view.map.off('move',this.put);for(const b of this.e)b.remove()}
}
