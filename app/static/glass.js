// 유리 틀: 상자 모양 유리 막대에 빛이 굴절되는 것을 파장별로 계산한다. 그림 파일 없음
const FS=`#version 300 es
precision highp float; out vec4 o; uniform vec2 R; uniform mat3 M; uniform vec3 P; uniform vec4 L; uniform float T,Z,E; uniform int F; uniform sampler2D H; uniform float K;
const int N=16; const float BEV=.022;
void box(int i,out vec3 c,out vec3 h){int k=i/4,j=i%4;float S=float(k)*.86+.92,t=.30,d=.34;float z=float(k)*.34-.55;
 if(j==0){c=vec3(0,S-t*.5,z);h=vec3(S,t*.5,d*.5);}else if(j==1){c=vec3(0,-S+t*.5,z);h=vec3(S,t*.5,d*.5);}else if(j==2){c=vec3(-S+t*.5,0,z);h=vec3(t*.5,S-t-.004,d*.5);}else{c=vec3(S-t*.5,0,z);h=vec3(t*.5,S-t-.004,d*.5);}}
float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
vec3 bevel(vec3 p,vec3 h,vec3 n){vec3 a=abs(n),e=h-abs(p);vec3 w=smoothstep(BEV,0.,e)*(1.-a);return normalize(n+sign(p)*w);}
float rect(vec2 q,vec2 c,vec2 s,float b){vec2 d=abs(q-c)-s;return smoothstep(b,-b,d.x)*smoothstep(b,-b,d.y);}
// 빛: 거의 다 까맣고, 멀리 있는 조명판 몇 개만 있다. s는 파장(0 보라 ~ 1 빨강)
float env(vec3 d,float s){float teal=exp(-pow((s-.42)/.20,2.))*1.35,white=1.;float v=0.;
 if(d.z<-.02){vec2 q=d.xy/-d.z;v+=rect(q,vec2(-1.55+L.x,.35),vec2(.62,1.1),.30)*mix(teal,white,smoothstep(.2,1.3,q.y+L.y))*1.15*L.z;v+=rect(q,vec2(1.9+L.x*.5,-.2),vec2(.035,3.),.02)*6.*white*L.z;v+=rect(q,vec2(.25+L.x*.7,1.75),vec2(1.6,.03),.02)*4.5*white*L.z;}
 if(d.y>.02){vec2 q=d.xz/d.y;v+=rect(q,vec2(.6+L.x,-.4),vec2(.05,2.6),.03)*5.*white*L.w;v+=rect(q,vec2(-1.7,.8),vec2(.5,.9),.35)*.9*teal*L.w;}
 if(d.x<-.02){vec2 q=d.yz/-d.x;v+=rect(q,vec2(.3,.6+L.y),vec2(1.8,.045),.03)*4.*white*L.w;}
 return v;}
float trace(vec3 ro,vec3 rd,float s){float ior=1.445+.085*(1.-s),thr=1.,col=0.;int ins=-1;float ab=mix(.10,.62,smoothstep(.5,1.,s))+.22*smoothstep(.22,.0,s);
 for(int b=0;b<9;b++){
  if(ins<0){float best=1e9;int id=-1;vec3 bn,bp;
   for(int i=0;i<N;i++){vec3 c,h;box(i,c,h);vec3 m=1./rd,q=ro-c,n0=m*q,k=abs(m)*h,t1=-n0-k,t2=-n0+k;float a=max(max(t1.x,t1.y),t1.z),z=min(min(t2.x,t2.y),t2.z);if(a>z||z<0.||a<1e-4||a>best)continue;best=a;id=i;bn=-sign(rd)*step(t1.yzx,t1.xyz)*step(t1.zxy,t1.xyz);bp=q+rd*a;}
   if(id<0){if(b>0)col+=thr*env(rd,s);break;}   // 유리를 지나지 않은 곳은 그냥 까맣다
   vec3 c,h;box(id,c,h);vec3 n=bevel(bp,h,bn);if(dot(n,rd)>-.01)n=bn;float ct=-dot(n,rd),f0=.04;float fr=f0+(1.-f0)*pow(1.-ct,5.);col+=thr*fr*env(reflect(rd,n),s);thr*=1.-fr;ro=bp+c;rd=refract(rd,n,1./ior);ro+=rd*1e-4;ins=id;
  }else{vec3 c,h;box(ins,c,h);vec3 m=1./rd,q=ro-c,t2=-m*q+abs(m)*h;float z=min(min(t2.x,t2.y),t2.z);vec3 on=sign(rd)*step(t2.xyz,t2.yzx)*step(t2.xyz,t2.zxy);vec3 p=q+rd*z;thr*=exp(-ab*z);vec3 n=bevel(p,h,on);if(dot(n,rd)<.01)n=on;vec3 r=refract(rd,-n,ior);ro=p+c;
   if(dot(r,r)<.5){rd=reflect(rd,-n);ro+=rd*1e-4;if(dot(rd,on)>0.)rd=reflect(rd,on);}else{float ct=dot(n,r);float fr=.04+.96*pow(1.-ct,5.);thr*=1.-fr;rd=r;ro+=rd*2e-4;ins=-1;}}
  if(thr<.01)break;}
 return col;}
vec3 spec(float s){return vec3(exp(-pow((s-.86)/.20,2.))+.28*exp(-pow((s-.04)/.10,2.)),exp(-pow((s-.50)/.19,2.)),exp(-pow((s-.16)/.18,2.)));}
void main(){vec3 sum=vec3(0),w=vec3(0);const int Q=7;float a=hash(gl_FragCoord.xy+vec2(float(F%911)*1.37)),b=hash(gl_FragCoord.yx+vec2(float(F%877)*2.11)),g=hash(gl_FragCoord.xy*1.3+vec2(float(F%797)*.73));vec2 u=(gl_FragCoord.xy+vec2(a,b)-.5-R*.5)/R.y;vec3 r0=normalize(vec3(u,-Z)),p0=(vec3(0,0,5.)-P)*M;r0=r0*M;   // 한 번에 한 자리만 재고 파장만 나눈다. 색 점이 튀지 않는다
 for(int i=0;i<Q;i++){float s=(float(i)+g)/float(Q);vec3 c=spec(s);sum+=c*trace(p0,r0,s);w+=c;}
 vec3 col=sum/w*E;vec4 p=texelFetch(H,ivec2(gl_FragCoord.xy),0);o=vec4(mix(p.rgb,col,K),1);}`;
const VS=`#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`;
const FC=`#version 300 es
precision highp float;out vec4 o;uniform sampler2D H;uniform vec2 S;void main(){vec3 c=texture(H,gl_FragCoord.xy/S).rgb;c=c*(2.51*c+.03)/(c*(2.43*c+.59)+.14);float n=fract(sin(dot(gl_FragCoord.xy,vec2(12.9,78.2)))*43758.5);o=vec4(pow(c,vec3(1./2.2))+(n-.5)/255.,1);}`;
export function glass(cv,glow,q=1){const g=cv.getContext('webgl2',{alpha:false,preserveDrawingBuffer:true});g.getExtension('EXT_color_buffer_float');g.getExtension('OES_texture_float_linear');
 const mk=(f)=>{const p=g.createProgram();for(const[t,s]of[[g.VERTEX_SHADER,VS],[g.FRAGMENT_SHADER,f]]){const h=g.createShader(t);g.shaderSource(h,s);g.compileShader(h);if(!g.getShaderParameter(h,g.COMPILE_STATUS))throw g.getShaderInfoLog(h);g.attachShader(p,h);}g.linkProgram(p);const c={};return{p,u:n=>c[n]??=g.getUniformLocation(p,n)}};
 const A=mk(FS),B=mk(FC);g.bindVertexArray(g.createVertexArray());let W,H,tx,fb,f=0;
 const size=()=>{fb?.forEach(b=>g.deleteFramebuffer(b));tx?.forEach(t=>g.deleteTexture(t));f=0;const r=cv.getBoundingClientRect();cv.width=r.width*(window.devicePixelRatio||1);cv.height=r.height*(window.devicePixelRatio||1);W=Math.round(r.width*q);H=Math.round(r.height*q);tx=[0,1].map(()=>{const t=g.createTexture();g.bindTexture(g.TEXTURE_2D,t);g.texImage2D(g.TEXTURE_2D,0,g.RGBA16F,W,H,0,g.RGBA,g.HALF_FLOAT,null);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MIN_FILTER,g.LINEAR);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MAG_FILTER,g.LINEAR);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE);return t});fb=tx.map(t=>{const b=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,b);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0);return b})};size();addEventListener('resize',size);
 const px=new Uint8Array(4),g2=glow.getContext('2d');glow.width=200;glow.height=125;
 return{quality(v){q=v;size()},draw(s,still){if(!W||!H)return;const[a,b,c]=s.rot,[ca,sa,cb,sb,cc,sc]=[Math.cos(a),Math.sin(a),Math.cos(b),Math.sin(b),Math.cos(c),Math.sin(c)];
  const m=[cc*cb,sc*cb,-sb, cc*sb*sa-sc*ca,sc*sb*sa+cc*ca,cb*sa, cc*sb*ca+sc*sa,sc*sb*ca-cc*sa,cb*ca];
  g.useProgram(A.p);g.uniform2f(A.u('R'),W,H);g.uniformMatrix3fv(A.u('M'),false,m);g.uniform3f(A.u('P'),...s.pos);g.uniform4f(A.u('L'),...s.light);g.uniform1f(A.u('Z'),s.zoom);g.uniform1f(A.u('E'),s.exp);g.uniform1i(A.u('F'),f++);g.uniform1f(A.u('K'),f<3?1:still);   // still: 새 그림을 섞는 비율. 움직이면 크게, 멈추면 작게
  g.activeTexture(g.TEXTURE0);g.bindTexture(g.TEXTURE_2D,tx[f&1]);g.uniform1i(A.u('H'),0);g.bindFramebuffer(g.FRAMEBUFFER,fb[1-(f&1)]);g.viewport(0,0,W,H);g.drawArrays(g.TRIANGLES,0,3);
  g.useProgram(B.p);g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,cv.width,cv.height);g.bindTexture(g.TEXTURE_2D,tx[1-(f&1)]);g.uniform1i(B.u('H'),0);g.uniform2f(B.u('S'),cv.width,cv.height);g.drawArrays(g.TRIANGLES,0,3);g2.drawImage(cv,0,0,200,125);g.readPixels(0,0,1,1,g.RGBA,g.UNSIGNED_BYTE,px);}}}   // 한 장을 다 그릴 때까지 기다린다. 안 그러면 유리가 글자보다 늦게 움직인다
