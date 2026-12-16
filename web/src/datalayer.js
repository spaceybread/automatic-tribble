// Draws a Field on a MapLibre map at its true location, colored on the GPU from raw values.
import {blob} from './api.js';import {bytes} from './util.js';
const meshes=new Map();
export async function loadMesh(m){const k=m.ll;if(!meshes.has(k))meshes.set(k,(async()=>{const[a,b]=await Promise.all([blob(m.ll),blob(m.uv)]);return buildMesh(m,new Float32Array(a),new Float32Array(b))})());return meshes.get(k)}
const mx=o=>(o+180)/360,my=a=>{a=Math.max(-89.5,Math.min(89.5,a))*Math.PI/180;return(1-Math.log(Math.tan(Math.PI/4+a/2))/Math.PI)/2};
export function buildMesh(m,ll,uv){const{w,h}=m,pos=[],idx=[],quads=[];const map=new Int32Array(w*h).fill(-1);const vert=(r,c,shift)=>{const i=r*w+c;if(!shift&&map[i]>=0)return map[i];const n=pos.length/4;pos.push(mx(ll[i*2]+shift),my(ll[i*2+1]),uv[i*2],uv[i*2+1]);if(!shift)map[i]=n;return n};
  for(let r=0;r<h-1;r+=m.strips?2:1)for(let c=0;c<w-1;c++){const k=[[r,c],[r,c+1],[r+1,c+1],[r+1,c]],o=k.map(([a,b])=>ll[(a*w+b)*2]);if(o.some(x=>x>999))continue;const wrap=Math.max(...o)-Math.min(...o)>180,s=o.map(x=>wrap&&x<0?360:0),q=k.map(([a,b],i)=>vert(a,b,s[i]));idx.push(q[0],q[1],q[2],q[0],q[2],q[3]);quads.push(k.map(([a,b],i)=>[ll[(a*w+b)*2]+s[i],ll[(a*w+b)*2+1],uv[(a*w+b)*2],uv[(a*w+b)*2+1]]))}
  return{pos:new Float32Array(pos),idx:new Uint32Array(idx),find:finder(quads)}}
// location -> (u, v) inside the image
function finder(quads){let a=1e9,b=-1e9,c=1e9,d=-1e9;const box=quads.map(q=>{const x=q.map(p=>p[0]),y=q.map(p=>p[1]),r=[Math.min(...x),Math.max(...x),Math.min(...y),Math.max(...y)];a=Math.min(a,r[0]);b=Math.max(b,r[1]);c=Math.min(c,r[2]);d=Math.max(d,r[3]);return r});
  const N=96,sx=N/(b-a||1),sy=N/(d-c||1),bins=new Map();box.forEach((r,i)=>{for(let x=Math.floor((r[0]-a)*sx);x<=Math.floor((r[1]-a)*sx);x++)for(let y=Math.floor((r[2]-c)*sy);y<=Math.floor((r[3]-c)*sy);y++){const k=x*1000+y;bins.has(k)?bins.get(k).push(i):bins.set(k,[i])}});
  const tri=(x,y,p,q,r)=>{const t=(q[1]-r[1])*(p[0]-r[0])+(r[0]-q[0])*(p[1]-r[1]);if(!t)return;const i=((q[1]-r[1])*(x-r[0])+(r[0]-q[0])*(y-r[1]))/t,j=((r[1]-p[1])*(x-r[0])+(p[0]-r[0])*(y-r[1]))/t,k=1-i-j;if(i<-1e-6||j<-1e-6||k<-1e-6)return;return[i*p[2]+j*q[2]+k*r[2],i*p[3]+j*q[3]+k*r[3]]};
  return(x,y)=>{for(const o of[x,x+360])for(const i of bins.get(Math.floor((o-a)*sx)*1000+Math.floor((y-c)*sy))||[]){const q=quads[i],r=tri(o,y,q[0],q[1],q[2])||tri(o,y,q[0],q[2],q[3]);if(r)return r}}}
const FS=`precision highp float;precision highp sampler2D;in vec2 uv;out vec4 o;uniform sampler2D a,b,c,lut,mask;uniform vec2 ra,rb,rc;uniform float op,gam;uniform float hide;uniform int kind,smoothOn,masked;
float val(sampler2D t,vec2 p){ivec2 s=textureSize(t,0);if(smoothOn==0)return texelFetch(t,clamp(ivec2(p*vec2(s)),ivec2(0),s-1),0).r;
 vec2 q=p*vec2(s)-.5,f=fract(q);ivec2 i=ivec2(floor(q)),m=s-1;float w=texelFetch(t,clamp(i,ivec2(0),m),0).r,x=texelFetch(t,clamp(i+ivec2(1,0),ivec2(0),m),0).r,y=texelFetch(t,clamp(i+ivec2(0,1),ivec2(0),m),0).r,z=texelFetch(t,clamp(i+ivec2(1,1),ivec2(0),m),0).r;
 if(min(min(w,x),min(y,z))<-1e29)return texelFetch(t,clamp(ivec2(p*vec2(s)),ivec2(0),m),0).r;return mix(mix(w,x,f.x),mix(y,z,f.x),f.y);}
float n(float v,vec2 r){return pow(clamp((v-r.x)/(r.y-r.x),0.,1.),1./gam);}
void main(){if(uv.x<0.||uv.y<0.||uv.x>1.||uv.y>1.)discard;float v=val(a,uv);if(v<-1e29||v<hide)discard;vec3 k;
 if(kind==0)k=texture(lut,vec2((clamp((v-ra.x)/(ra.y-ra.x),0.,1.)*255.+.5)/256.,.5)).rgb;
 else{float g=val(b,uv),l=val(c,uv);if(g<-1e29||l<-1e29)discard;k=vec3(n(v,ra),n(g,rb),n(l,rc));}
 if(masked==1){ivec2 s=textureSize(mask,0);float h=texelFetch(mask,clamp(ivec2(uv*vec2(s)),ivec2(0),s-1),0).r;k=h>.5?mix(k,vec3(1.,.15,.45),.8):k*.55;}
 o=vec4(k*op,op);}`;
export class DataLayer{
  constructor(id,spec){Object.assign(this,{id,type:'custom',renderingMode:'2d',spec,step:0,progs:new Map(),tex:new Map(),bufs:new Map(),smooth:true,mask:null})}
  onAdd(map,gl){this.map=map;this.gl=gl;this.load()}
  onRemove(){const gl=this.gl;for(const t of this.tex.values())gl.deleteTexture(t);for(const b of this.bufs.values()){gl.deleteBuffer(b.p);gl.deleteBuffer(b.i);gl.deleteVertexArray(b.a)}for(const p of this.progs.values())gl.deleteProgram(p);this.tex.clear();this.bufs.clear();this.progs.clear()}
  set(spec){const old=this.spec,key=x=>x.frames.map(f=>f.mesh.ll+f.values).join();if(old.rgb!=spec.rgb)this.drop('lut');this.spec=spec;
    if(key(old)==key(spec))spec.frames=old.frames; /* same images: keep the objects that hold, or are still receiving, the data */ else{this.step=Math.min(this.step,spec.frames.length-1);this.load()}this.map?.triggerRepaint()}
  drop(k){const t=this.tex.get(k);if(t){this.gl.deleteTexture(t);this.tex.delete(k)}}
  setMask(m){this.mask=m;if(this.gl){this.drop('mask');this.map.triggerRepaint()}}
  hashes(f){return[].concat(f.values)}
  async load(){const want=new Set(['lut','mask']),spec=this.spec;for(const f of spec.frames){if(this.spec.frames!=spec.frames)return;const[mesh,...d]=await Promise.all([loadMesh(f.mesh),...this.hashes(f).map(blob)]);f._mesh=mesh;f._data=d.map(x=>new Float32Array(x));this.hashes(f).forEach(h=>want.add(h));this.map?.triggerRepaint()}for(const k of[...this.tex.keys()])if(!want.has(k))this.drop(k);this.ready?.()}
  frame(){return this.spec.frames[this.step]}
  texture(k,make){if(!this.tex.has(k)){const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);const lin=make(gl);for(const[p,v]of[[gl.TEXTURE_MIN_FILTER,lin?gl.LINEAR:gl.NEAREST],[gl.TEXTURE_MAG_FILTER,lin?gl.LINEAR:gl.NEAREST],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,p,v);this.tex.set(k,t)}return this.tex.get(k)}
  program(sd){if(!this.progs.has(sd.variantName)){const gl=this.gl,mk=(t,s)=>{const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x},p=gl.createProgram();
    gl.attachShader(p,mk(gl.VERTEX_SHADER,`#version 300 es\n${sd.vertexShaderPrelude}\n${sd.define}\nin vec4 v;out vec2 uv;void main(){uv=v.zw;gl_Position=projectTile(v.xy);}`));gl.attachShader(p,mk(gl.FRAGMENT_SHADER,'#version 300 es\n'+FS));gl.bindAttribLocation(p,0,'v');gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));p.u=n=>p['_'+n]??=gl.getUniformLocation(p,n);this.progs.set(sd.variantName,p)}return this.progs.get(sd.variantName)}
  buffers(f){const k=f.mesh.ll;if(!this.bufs.has(k)){const gl=this.gl,a=gl.createVertexArray(),p=gl.createBuffer(),i=gl.createBuffer();gl.bindVertexArray(a);gl.bindBuffer(gl.ARRAY_BUFFER,p);gl.bufferData(gl.ARRAY_BUFFER,f._mesh.pos,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,4,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,i);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,f._mesh.idx,gl.STATIC_DRAW);gl.bindVertexArray(null);this.bufs.set(k,{a,p,i})}return this.bufs.get(k)}
  render(gl,args){const s=this.spec,f=this.frame();if(!f?._data||!s.visible||!s.opacity)return;const p=this.program(args.shaderData),d=args.defaultProjectionData,rgb=s.kind=='rgb';gl.useProgram(p);
    gl.uniformMatrix4fv(p.u('u_projection_fallback_matrix'),false,d.fallbackMatrix);gl.uniformMatrix4fv(p.u('u_projection_matrix'),false,d.mainMatrix);gl.uniform4f(p.u('u_projection_tile_mercator_coords'),...d.tileMercatorCoords);gl.uniform4f(p.u('u_projection_clipping_plane'),...d.clippingPlane);gl.uniform1f(p.u('u_projection_transition'),d.projectionTransition);
    const bind=(n,u,t)=>{gl.activeTexture(gl.TEXTURE0+u);gl.bindTexture(gl.TEXTURE_2D,t);gl.uniform1i(p.u(n),u)};const val=i=>{gl.activeTexture(gl.TEXTURE7);return this.texture(this.hashes(f)[i],g=>{g.texImage2D(g.TEXTURE_2D,0,g.R32F,f.nx,f.ny,0,g.RED,g.FLOAT,f._data[i])})};
    const va=val(0),vb=rgb?val(1):va,vc=rgb?val(2):va;bind('a',0,va);bind('b',1,vb);bind('c',2,vc);
    gl.activeTexture(gl.TEXTURE7);const lut=this.texture('lut',g=>{g.texImage2D(g.TEXTURE_2D,0,g.RGB8,256,1,0,g.RGB,g.UNSIGNED_BYTE,s.rgb?bytes(s.rgb):new Uint8Array(768));return true});bind('lut',3,lut);
    gl.activeTexture(gl.TEXTURE7);const mk=this.mask,mt=this.texture('mask',g=>{g.texImage2D(g.TEXTURE_2D,0,g.R8,mk?f.nx:1,mk?f.ny:1,0,g.RED,g.UNSIGNED_BYTE,mk||new Uint8Array(1))});bind('mask',4,mt);gl.uniform1i(p.u('masked'),mk?1:0);
    const r=rgb?s.ranges:[s.range,s.range,s.range];gl.uniform2f(p.u('ra'),...r[0]);gl.uniform2f(p.u('rb'),...r[1]);gl.uniform2f(p.u('rc'),...r[2]);gl.uniform1f(p.u('op'),s.opacity);gl.uniform1f(p.u('gam'),s.gamma||1);gl.uniform1i(p.u('kind'),rgb?1:0);gl.uniform1f(p.u('hide'),s.hide??-1e30);gl.uniform1i(p.u('smoothOn'),this.smooth?1:0);
    gl.disable(gl.DEPTH_TEST);gl.disable(gl.STENCIL_TEST);gl.disable(gl.CULL_FACE);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.bindVertexArray(this.buffers(f).a);gl.drawElements(gl.TRIANGLES,f._mesh.idx.length,gl.UNSIGNED_INT,0);gl.bindVertexArray(null)}
  /** The pixel under a location: {x, y} on screen data, {col, row} in the full image, and its value. */
  pick(lng,lat,step=this.step){const f=this.spec.frames[step];if(!f?._mesh)return;const q=f._mesh.find(lng,lat);if(!q)return;const x=Math.min(f.nx-1,Math.max(0,Math.floor(q[0]*f.nx))),y=Math.min(f.ny-1,Math.max(0,Math.floor(q[1]*f.ny))),v=f._data.map(d=>d[y*f.nx+x]);return{x,y,col:x*f.step,row:y*f.step,v:v[0]<-1e29?null:v[0],all:v}}
}
