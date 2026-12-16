// Movies of a map: the times it has, a flight, or both. Each frame is finished before the next, so slow computers lose no smoothness.
import {el} from './util.js';import {cam,smoothPath} from './solid.js';
const soon=(m,ms)=>new Promise(r=>{let t;const f=()=>{clearTimeout(t);m.off('render',f);r()};t=setTimeout(f,ms);m.on('render',f);m.triggerRepaint()});
/** Waits until a map has drawn everything it needs at this camera, or a while has passed. */
async function settle(m,most){const end=performance.now()+most;do await soon(m,400);while(!m.areTilesLoaded()&&performance.now()<end)}
export async function movie(v,{camera='still',seconds=12,frames=true,hold=.25,width=1280,picture,step,tell=()=>{},stopped=()=>false}){
  const {Output,Mp4OutputFormat,BufferTarget,CanvasSource,getFirstEncodableVideoCodec,QUALITY_HIGH}=await import('mediabunny');
  const m=v.map,n=frames?v.frames.length:1,src=m.getCanvas(),w=Math.min(width,src.width)&~1,h=Math.round(w*src.height/src.width)&~1,fps=30,codec=await getFirstEncodableVideoCodec(['avc','vp9','av1'],{width:w,height:h});if(!codec)throw Error('This browser cannot write movies. Try a newer Chrome, Edge or Safari');
  const c=m.getCenter(),was={center:c,zoom:m.getZoom(),pitch:m.getPitch(),bearing:m.getBearing()},first=v.step,still=camera=='still',total=still?Math.max(1,n)*Math.round(hold*fps):Math.round(seconds*fps),each=Math.max(1,Math.round(hold*fps));
  const z=was.zoom-v.globeZoom(0,c.lat),at=camera=='flight'?smoothPath(v.route):u=>[c.lat,c.lng,z,was.pitch,was.bearing+360*u];
  const can=el('canvas',{width:w,height:h}),out=new Output({format:new Mp4OutputFormat({fastStart:'in-memory'}),target:new BufferTarget()}),feed=new CanvasSource(can,{codec,bitrate:QUALITY_HIGH});out.addVideoTrack(feed,{frameRate:fps});await out.start();v.flying?.stop();v.filming=true;
  try{let shown=-1,made;for(let i=0;i<total;i++){if(stopped()){await out.cancel();return null}const k=n>1?Math.floor(i/each)%n:first;v.now=i/fps*1000;if(k!=shown)await step(k);if(!still)cam(v,at(i/Math.max(1,total-1)));if(!still||k!=shown||v.specs.some(s=>s.kind=='paths3d'||s.kind=='wind')){await settle(m,i?1200:6000);made=picture(v)}shown=k;const g=can.getContext('2d');g.drawImage(made,0,0,w,h);await feed.add(i/fps,1/fps);tell((i+1)/total)}
    await out.finalize();return{blob:new Blob([out.target.buffer],{type:'video/mp4'}),codec,frames:total,width:w,height:h}}
  finally{v.filming=false;v.now=null;m.jumpTo(was);await step(first)}}
