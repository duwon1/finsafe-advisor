// 기계를 그리는 셰이더. 등 하나가 기계 위를 천천히 지나가다가 가운데쯤에서 넓게 열리고(key), 뒤편 위에서는 천장 빛(fill)이 스친다. 금속은 블랙 크롬과 금이다(poses.js의 METAL).
import { HALF, STEP, RINGS } from './rings.js';
const f = x => Number(x).toFixed(5);

const COMMON = `#version 300 es
precision highp float; precision highp sampler2D;
const float HW=${f(HALF)}, PI=3.14159265, STEP=${f(STEP)};
const vec2 RR[7]=vec2[7](${RINGS.map(r => `vec2(${f(r[0])},${f(r[1])})`).join(',')});
uniform float A[7];          // 벽마다 돌아간 각도
uniform vec2 Q;              // 천장 빛의 세기, 길게 걸린 등의 세기
float win(float u,float w,float e){return smoothstep(w+e,w-e,abs(u));}
`;

export const RING_VS = COMMON + `
layout(location=0) in vec3 p;layout(location=1) in vec3 n;layout(location=2) in vec3 k;
uniform mat4 P;uniform float MZ;out vec3 vW,vN,vL;flat out ivec2 vK;out float vS;
void main(){int i=int(k.y+.5);float c=cos(A[i]),s=sin(A[i]);mat2 R=mat2(c,s,-s,c);vL=p;vW=vec3(R*p.xy,p.z);vN=vec3(R*n.xy,n.z);vK=ivec2(int(k.x+.5),i);vS=k.z;gl_Position=P*vec4(vW.xy,vW.z*MZ,1);}`;

export const RING_FS = COMMON + `
in vec3 vW,vN,vL;flat in ivec2 vK;in float vS;out vec4 o;
uniform vec3 C,F;uniform vec3 TS,TG;uniform vec4 TO,LX;
uniform float CH;   // 강철의 색, 샴페인 띠의 색, 바깥 고리의 색과 섞는 정도, 크롬 광택
uniform float MZ;uniform vec2 RS;   // 눈, 보는 쪽과 렌즈, 화면 크기
uniform sampler2D tH,tN,tM;
uniform vec3 SKY,BACK;                   // 천장 빛이 오는 쪽(기계 뒤편 위), 눈 뒤쪽에서 오는 약한 빛
uniform vec3 KA,KB;                      // 길게 걸린 등의 두 끝
uniform vec4 LP;                         // 시계 위를 지나는 등 하나: 방위각, 지나간 모서리에 남는 선의 세기, 모서리에 비친 등의 세기, 깎은 면을 밝히는 세기
uniform vec2 LR;                         // 끝까지 남는 선: 방위각과 세기
// 모서리의 갈래(0 띠 아래, 1 띠 위와 첫 벽 윗모서리, 2 굴림대 테, 3~6 뒤쪽 벽, 7 맨 밑)마다 등이 비치는 반지름(LC)과 높이(LH), 둘레를 밝히는 너비(WD)
const float LC[8]=float[8](2.80,2.75,3.35,3.90,5.20,6.20,7.10,2.0),LH[8]=float[8](2.0,2.3,2.8,2.9,3.3,3.7,4.0,1.4),WD[8]=float[8](.26,.26,.29,.32,.38,.42,.44,.2);
int lane(int id,float z){return id==0?7:id==1?(z<.3?7:z<.93?0:1):id;}
// 오래 열어 둔 셔터. 등이 쓸고 간 자리는 고리 위에 뜬 넓은 띠 모양의 빛이 된다. 반사된 눈길이 그 띠의 어디에 닿는지를 식으로 풀고, 등이 그 자리를 지난 뒤로 얼마나 멀어졌는지로 밝기를 정한다
float paint(vec3 W,vec3 R,int i){
  float rest=i==0?LR.y:0.;if(R.z<.04||LP.y+LP.z+rest<=0.)return 0.;
  float t=(LH[i]-W.z)/R.z;if(t<0.)return 0.;vec2 q=W.xy+R.xy*t;float a=atan(q.y,q.x),far=(length(q)-LC[i])/.85,b=a-LP.x;   // 등은 왼쪽에서 오른쪽으로만 간다. b가 0보다 크면 지나온 자리다
  float line=LP.y*smoothstep(-.12,.12,b)*exp(-max(b,0.)/.75)*(.78+.22*sin(a*5.+float(i)*2.1)),glow=LP.z*exp(-b*b/.045),last=rest*exp(-pow((a-LR.x)/.42,2.));
  return (max(line,last)+glow)*exp(-far*far);}
const vec3 WARM=vec3(1.,.968,.915),COOL=vec3(.965,.985,1.02);
float erf1(float x){return sign(x)*sqrt(1.-exp(-1.2732*x*x));}
float top(float r){return textureLod(tH,vec2(r*.1,.5),0.).r;}
float grain(float turn,float across){return texture(tN,vec2(turn,across*1.7)).r+.7*texture(tN,vec2(turn+.3,across*.31)).r-.85;}   // turn은 STEP에 1. 한 칸 돌면 같은 무늬다
float lobe(vec3 N,vec3 T,vec3 B,vec3 V,vec3 L,float at,float ab){vec3 H=normalize(L+V);float hn=max(dot(H,N),.1),a=dot(H,T)/(at*hn),b=dot(H,B)/(ab*hn);return exp(-a*a-b*b)/(4.*PI*at*ab)*smoothstep(0.,.1,dot(N,L));}
// 한 줄로 늘어선 빛(a에서 b까지)이 결이 있는 금속에 비친 밝기. 결 방향(T)으로는 거울 같고 가로질러서는 넓게 번진다. 토막마다 적분을 식으로 푼다
float strip(vec3 W,vec3 N,vec3 T,vec3 B,vec3 V,float at,float ab,vec3 a,vec3 b){
  float sum=0.,h0=0.,w0=0.,len=length(b-a)/4.;
  for(int i=0;i<5;i++){vec3 L=mix(a,b,float(i)/4.)-W;float d2=dot(L,L);L*=inversesqrt(d2);vec3 H=normalize(L+V);float hn=max(dot(H,N),.1),hb=dot(H,B)/(ab*hn),h=dot(H,T)/(at*hn);
    float w=exp(-hb*hb)*smoothstep(0.,.12,dot(L,N))/d2;
    if(i>0){float d=h-h0;sum+=.5*(w+w0)*len*(abs(d)<.02?exp(-h*h):.8862*(erf1(h)-erf1(h0))/d);}h0=h;w0=w;}
  return sum/(4.*PI*at*ab*max(dot(N,V),.12));}
// 거울 같은 면에 비친 등. 반사된 눈길이 등과 얼마나 가까이 지나는가
float lamp(vec3 W,vec3 R,float rough){vec3 u=KB-KA,w=W-KA;float b=dot(R,u),c=dot(u,u),d=dot(R,w),e=dot(u,w),q=c-b*b;float s=clamp((e-b*d)/max(q,1e-4),0.,1.),t=max(dot(u*s-w,R),0.);vec3 g=w+R*t-u*s;float k=.10+rough*t;return .16/(k)*exp(-dot(g,g)/(k*k));}
float shadow(vec3 p,vec3 l){float res=1.,t=.02;for(int i=0;i<10;i++){vec3 q=p+l*t;float r=length(q.xy);res=min(res,.35+7.*(q.z-(r>8.4?0.:top(r)))/t);t*=1.52;}return smoothstep(0.,1.,res);}
void main(){
  vec3 W=vW,E=vec3(C.xy,C.z*MZ),V=normalize(E-W),N=normalize(vN);float dist=dot(W.xy-C.xy,F.xy),r=length(W.xy),z=W.z;int m=vK.x,id=vK.y;
  if(m==10||m==7){o=vec4(0,0,0,dist);return;}
  vec3 er=vec3(W.xy/r,0),ep=vec3(-er.y,er.x,0),T=abs(N.z)>.985?ep:normalize(vec3(-N.y,N.x,0)),col=vec3(0);float phi=atan(vL.y,vL.x),px=dist/(RS.y*.5*F.z);
  float az=atan(W.y,W.x);if(m==5){o=vec4(vec3(.0016)*Q.x*smoothstep(-.4,.0,z-top(r)),dist);return;}   // 틈의 옆면
  if(m==6){   // 까맣게 간 돌. 도는 벽이 비친다
    float sp=texture(tN,W.xy*1.9).g,sp2=texture(tN,W.yx*.43+.2).b;
    float fr=.045+.955*pow(1.-max(V.z,0.),5.),far=3.-r,lod=clamp(log2(1.+far*5.)*.8-1.,0.,1.),ws=0.;vec2 uv=gl_FragCoord.xy/RS;vec3 rf=vec3(0);
    for(int i=-3;i<=3;i++)for(int j=-1;j<=1;j++){float w=exp(-float(i*i)/4.5-float(j*j)/1.5);ws+=w;rf+=textureLod(tM,uv+vec2(float(j)*.004*RS.y/RS.x,float(i)*.004)*far,lod).rgb*w;}rf/=ws;
    vec3 R=reflect(-V,normalize(vec3((sp-.5)*.012,(sp2-.5)*.012,1)));
    float ln=max(win(r-2.74,.007,px),win(r-2.66,.003,px)*.7);
    col=vec3(.0011+.0016*sp)*Q.x+ln*vec3(.74,.655,.53)*.05*Q.x+rf*(fr*1.0+.03)*smoothstep(.2,2.8,r)*(1.-smoothstep(2.76,2.86,r))+fr*lamp(W,R,.05)*Q.y*.5*WARM;
    o=vec4(col,dist);return;}
  vec3 f0=vec3(.37,.374,.382);float at=.075,ab=.30,tick=0.,occ=1.,bore=0.,slot=0.,head=0.;
  if(m==1){f0=vec3(.5);at=.05;ab=.09;}
  else if(m==2){f0=vec3(.74,.655,.53);ab=.24;}
  else if(m==3){float u=phi*424./(2.*PI),k=smoothstep(1.2,.5,fwidth(u));N=normalize(N+ep*sin(6.2831853*u)*.75*k);T=vec3(0,0,1);at=.16;ab=.16;occ=.55+.45*cos(6.2831853*u)*k;}
  else if(m==4){f0=vec3(.58);at=.03;ab=.05;occ=smoothstep(1.05,1.5,z);}
  else if(m==8){f0=vec3(.42);at=.13;ab=.2;}
  else if(m==9){f0=vec3(.016)*exp(-max(z-3.,0.)*.55);at=.20;ab=.45;}
  // 파묻힌 나사 64개: 셋째 벽의 윗면
  if(id==3&&m==0&&N.z>.9&&r>4.8){float p=2.*PI/64.,a=(fract(phi/p)-.5)*p*r;vec2 q=vec2(r-5.07,a);float d=length(q),hd=smoothstep(.088+px,.088-px,d);
    if(d<.13){float ring=win(d-.092,.009,px);vec3 qr=normalize(er*q.x+ep*q.y);float an=mod(floor(phi/p),8.)*2.4;vec2 h=mat2(cos(an),sin(an),-sin(an),cos(an))*q;h=abs(h);float hex=max(h.x*.866+h.y*.5,h.y);
      T=mix(T,normalize(cross(vec3(0,0,1),qr)),hd);T=normalize(T);f0=mix(f0,vec3(.5),hd);head=hd;float ch=win(d-.080,.007,px)*hd;N=normalize(N+qr*ch*.8);bore=max(ring,smoothstep(.040+px,.040-px,hex));}}
  // 깎은 결: 원을 따라 가는 줄
  float g=0.;if(m==0||m==2||m==9){float across=abs(N.z)>.5?r:z;g=grain(phi/STEP,across+float(id)*.37)*(1.-.62*CH);}
  vec3 B=normalize(cross(N,T));N=normalize(N+B*g*.11);f0*=max(.2,1.+.42*g);
  {vec3 st=mix(TS,TO.rgb,TO.a*smoothstep(3.6,7.8,r));vec3 gd=TG*vec3(1.48,1.31,1.06);f0*=m==2?TG:m==1?mix(mix(vec3(1.),id==1||id==2?TG:st,.62),gd,LX.x):m==4?mix(st,gd,LX.z):mix(st,gd,head*LX.y);at*=1.-.30*CH;ab*=1.-.28*CH;}
  // 틈의 가장자리는 비스듬히 깎여 있다
  if(m<4&&id>0&&id!=2){float a=phi-STEP*floor(phi/STEP+.5),d=r*abs(sin(a))-HW,k=smoothstep(.016+px,.016-px,d);N=normalize(mix(N,normalize(N-ep*sign(a)*.9),k));f0=mix(f0,vec3(.5),k);slot=k;}
  if(id==1&&m==2){   // 눈금 400개. 다섯째와 열째는 길다
    float u=phi*400./(2.*PI),n=floor(u+.5),x=abs(u-n)*2.*PI*r/400.,s=fract(vS),l=mod(n,10.)==0.?.86:mod(n,5.)==0.?.66:.42;float w=mod(n,10.)==0.?.0056:.0038;
    tick=smoothstep(w+px*.7,w-px*.7,x)*min(1.,w/(px*.5))*smoothstep(l+.03,l,s)*step(.06,s);}
  if(id==1&&m==0&&N.z>.8&&r>3.2){float u=phi*200./(2.*PI),n=floor(u+.5),x=abs(u-n)*2.*PI*r/200.,l=mod(n,5.)==0.?3.52:3.40;tick=smoothstep(.004+px,.004-px,x)*step(3.27,r)*step(r,l)*.8+win(r-3.25,.004,px);}
  float sh=1.;
  // ---- 천장 빛: 뒤편 위에서. 윗면과 모서리를 스친다 ----
  if(Q.x>0.&&dot(N,SKY)>0.){sh=shadow(W+N*.01,SKY);float wide=sqrt(ab*ab+.03);col+=f0*(.30*lobe(N,T,B,V,SKY,sqrt(at*at+.004),wide)+.22*lobe(N,T,B,V,SKY,sqrt(at*at+.05),wide))*sh*Q.x*COOL*occ;}
  if(dot(N,BACK)>0.)col+=f0*.095*lobe(N,T,B,V,BACK,sqrt(at*at+.06),sqrt(ab*ab+.05))*Q.x*occ;
  col+=f0*.0016*Q.x*occ;
  // ---- 길게 걸린 등. 앞쪽으로 난 벽면은 바로 앞 벽에 밑동이 가린다 ----
  float ao=dot(N,er)<-.3?smoothstep(-.02,.55,z-top(RR[id].x-.06)):1.;
  int ln=lane(id,z);vec3 RV=reflect(-V,N),HAND=ln<3||ln==7?vec3(1.,.90,.745):vec3(.94,.975,1.02);   // 손에 든 등: 샴페인 고리에는 따뜻하게, 강철에는 차갑게
  if(m==1||m==4){vec3 R=RV;float e=paint(W,R,ln);if(m==1){float c=(vS-.5)*smoothstep(.55,.2,fwidth(vS));e*=(1.-slot)*exp(-c*c*mix(11.,1.,clamp(e,0.,1.)));}   // 모서리는 살짝 둥글어서 반사가 약한 곳일수록 선이 가늘다
    if(m==1&&id==2)e*=smoothstep(1.2,1.6,z)*.9+.1;   // 굴림대의 아래 테는 앞 벽에 가려 등이 거의 닿지 않는다
    if(m==4&&N.z<.5&&LP.w>0.){float t=(W.z-1.08)/max(-R.z,.05);vec2 q=W.xy+R.xy*t;float d=atan(q.y,q.x)-LP.x;   // 굴림대의 몸통에는 등을 받아 환해진 테와 첫 벽 윗면이 비친다
      col+=f0*vec3(.80,.74,.65)*LP.w*(exp(-d*d/.07)+.15*exp(-pow((d-.35)/.42,2.)))*exp(-t*.55)*smoothstep(1.08,1.22,z)*.62;}
    col+=f0*e*HAND*1.4*occ;col+=f0*(lamp(W,R,m==4?.05:.10)*Q.y*WARM*2.2+(.6*exp(-(1.-dot(R,SKY))*14.)+.02)*Q.x*(m==4?.35:.12))*occ;}
  else{
    if(Q.y>0.)col+=f0*strip(W,N,T,B,V,at,sqrt(ab*ab+.02),KA,KB)*Q.y*4.*WARM*occ*ao;
    if(m!=9&&LP.w>0.){float I=LP.w*(id==1&&m==0&&abs(N.z)<.5?.25:1.);   // 등 하나가 모든 고리를 같은 각도에서 함께 밝힌다
      bool wall=m==3||m==8;float zt=top(RR[id].x+.3);   // 세로 골과 톱니는 벽 앞에 낮게 내려온 등의 아래쪽이 비춘다
      for(int i=0;i<2;i++){   // 지금 있는 자리와 조금 전에 있던 자리. 지나온 쪽으로 부드럽게 꺼진다
        float b=LP.x+float(i)*WD[id]*(wall?1.1:.42),w=WD[id]*(i==0?1.:1.7);vec2 e=vec2(cos(b),sin(b));
        col+=f0*strip(W,N,T,B,V,wall?at:sqrt(at*at+w*w),wall?.34:sqrt(ab*ab+.05),wall?vec3(e*(RR[id].x-2.6),zt-.5):vec3(e*(LC[id]-.7),LH[id]),wall?vec3(e*(RR[id].x-.8),zt+.6):vec3(e*(LC[id]+4.),LH[id]+.5))*I*WD[id]*(i==0?9.6:5.2)*(m==2?WARM:vec3(.97,.98,1.))*occ*ao;}}
    if(slot>.01)col+=f0*paint(W,RV,ln)*HAND*slot*(N.z>.5?.3:.1);}
  if(CH>0.&&m!=9){   // 크롬: 방 안의 넓은 등과 어두운 벽이 면마다 띠로 비친다. 비스듬히 볼수록 밝다
    vec3 R=reflect(-V,N);float fr=pow(1.-max(dot(N,V),0.),5.),hi=exp(-pow((R.z-.52)/.16,2.))*.9+exp(-pow((R.z-.12)/.05,2.))*.55,dz=az-LP.x,near=exp(-dz*dz/.22);
    col+=(f0+(1.-f0)*fr*.35)*hi*CH*occ*(.030*Q.x+.075*near*(LP.w+.4*Q.y));
    if(LX.w>0.&&(m==0||m==8||m==3)){   // 피아노처럼 깊은 검정: 넓게 번진 회색을 걷어 내고, 옻칠한 겉면에 등이 가늘고 또렷하게 맺힌다
      float lum=dot(col,vec3(.3,.6,.1));col*=mix(1.,smoothstep(.0,.42,lum)*1.05+.10,LX.w*(1.-head));
      float cl=lamp(W,R,.035)*Q.y*.55+.10*near*exp(-pow((R.z-.62)/.06,2.))*(LP.w+.3*Q.y);col+=vec3(1.,.985,.96)*(.05+.95*fr)*cl*LX.w*1.5;}}
  if(m==4&&N.z>.5)col*=.10;   // 돌면서 깜빡이는 잔 반짝임을 누른다: 굴림대 머리의 점, 틈 사이로 새는 뒤쪽 테의 점
  if(m==1&&(id==2&&z<1.2||id==1&&r>3.85))col*=.12;
  col=mix(col,m==2&&id==1?min(vec3(.004),col*.2):col*.25,tick)*(1.-.92*bore);
  o=vec4(col,dist);}`;

export const FULL_VS = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`;

// 앞 그림과 섞어 또렷하게 한다. 멀수록 옅은 공기가 덮인다
export const AIR_FS = COMMON + `
out vec4 o;uniform sampler2D tC,tP;uniform float K;
void main(){ivec2 ip=ivec2(gl_FragCoord.xy);vec4 c=texelFetch(tC,ip,0);vec3 a=c.a>0.?mix(c.rgb,vec3(.0030,.0031,.0033)*Q.x,1.-exp(-max(c.a-4.,0.)*.035)):vec3(0);
  o=vec4(mix(texelFetch(tP,ip,0).rgb,min(a,vec3(24)),K),1);}`;

export const DOWN_FS = `#version 300 es
precision highp float;out vec4 o;uniform sampler2D T;uniform vec2 RS;
void main(){vec2 u=gl_FragCoord.xy/RS,h=.5/RS;vec4 s=texture(T,u)*4.;s+=texture(T,u-h)+texture(T,u+h)+texture(T,u+vec2(h.x,-h.y))+texture(T,u+vec2(-h.x,h.y));o=s/8.;}`;
export const UP_FS = `#version 300 es
precision highp float;out vec4 o;uniform sampler2D T;uniform vec2 RS;uniform float G;
void main(){vec2 u=gl_FragCoord.xy/RS,h=.5/RS*2.;vec4 s=texture(T,u+vec2(-2.*h.x,0))+texture(T,u+vec2(-h.x,h.y))*2.+texture(T,u+vec2(0,2.*h.y))+texture(T,u+h)*2.+texture(T,u+vec2(2.*h.x,0))+texture(T,u+vec2(h.x,-h.y))*2.+texture(T,u-vec2(0,2.*h.y))+texture(T,u-h)*2.;o=s/12.*G;}`;

// 필름처럼 밝은 곳을 눌러 마무리한다. 까만 곳에 띠가 보이지 않도록 고운 입자를 섞는다
export const FILM_FS = `#version 300 es
precision highp float;out vec4 o;uniform sampler2D T,G;uniform vec2 RS,VA,VG;uniform float X,SEED,VP[10],VD[10];   // VA: 두 그늘의 세기, VG: 각도, VP와 VD: 다섯 자리의 위치와 어둡기

float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
float veil(vec2 u,int k){vec2 d=vec2(sin(VG[k]),cos(VG[k])),p=(u-.5)*RS;float t=dot(p,d)/(abs(RS.x*d.x)+abs(RS.y*d.y))+.5,a=VD[k*5];for(int i=k*5+1;i<k*5+5;i++)a=mix(a,VD[i],clamp((t-VP[i-1])/(VP[i]-VP[i-1]),0.,1.));return a;}
void main(){vec2 u=gl_FragCoord.xy/RS;float a=(1.-VA.x*veil(u,0))*(1.-VA.y*veil(u,1));vec3 c=texture(T,u).rgb+texture(G,u).rgb*.095;c*=X*pow(a,1.2);
  c=c*(2.51*c+.03)/(c*(2.43*c+.59)+.14);c=pow(clamp(c,0.,1.),vec3(1./2.2))*pow(a,.45);
  float n=hash(gl_FragCoord.xy+SEED)+hash(gl_FragCoord.yx*1.7+SEED+3.1)-1.;o=vec4(c+n*(1.+2.2*sqrt(c))/255.,1);}`;
