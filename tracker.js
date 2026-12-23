// Follows a flat printed page in video. H maps page pixels to frame pixels (3x3, row-major, H[8]=1).
export const apply=(H,x,y)=>{const w=H[6]*x+H[7]*y+H[8];return[(H[0]*x+H[1]*y+H[2])/w,(H[3]*x+H[4]*y+H[5])/w]};
export function inv(m){const[a,b,c,d,e,f,g,h,i]=m,A=e*i-f*h,B=f*g-d*i,C=d*h-e*g,D=a*A+b*B+c*C;
  return[A,c*h-b*i,b*f-c*e,B,a*i-c*g,c*d-a*f,C,b*g-a*h,a*e-b*d].map(v=>v/D)}
export function gray(rgba,w,h){const d=new Float32Array(w*h);for(let i=0,j=0;i<d.length;i++,j+=4)d[i]=.299*rgba[j]+.587*rgba[j+1]+.114*rgba[j+2];return{d,w,h}}
export function half(s){const w=s.w>>1,h=s.h>>1,d=new Float32Array(w*h);
  for(let y=0;y<h;y++)for(let x=0,i=y*2*s.w;x<w;x++,i+=2)d[y*w+x]=(s.d[i]+s.d[i+1]+s.d[i+s.w]+s.d[i+s.w+1])/4;return{d,w,h}}
export const pyramid=(g,n)=>{const p=[g];while(p.length<n)p.push(half(p[p.length-1]));return p};
function at(s,x,y){const X=Math.floor(x),Y=Math.floor(y);if(X<0||Y<0||X>=s.w-1||Y>=s.h-1)return -1;const u=x-X,v=y-Y,i=Y*s.w+X;
  return(s.d[i]*(1-u)+s.d[i+1]*u)*(1-v)+(s.d[i+s.w]*(1-u)+s.d[i+s.w+1]*u)*v}
// Corners spread over the page, at one pyramid level; `skip` holds rectangles that differ from copy to copy.
export function corners(s,scale,skip,cell,win){const out=[],{d,w,h}=s;
  for(let cy=win+1;cy<h-win-1;cy+=cell)for(let cx=win+1;cx<w-win-1;cx+=cell){let best=0,bp;
    for(let y=cy;y<Math.min(cy+cell,h-win-1);y+=2)for(let x=cx;x<Math.min(cx+cell,w-win-1);x+=2){
      const X=(x+.5)*scale-.5,Y=(y+.5)*scale-.5;if(skip.some(r=>X>r[0]&&Y>r[1]&&X<r[2]&&Y<r[3]))continue;
      let a=0,b=0,c=0;for(let j=-win;j<=win;j+=2)for(let i=-win;i<=win;i+=2){const k=(y+j)*w+x+i,p=d[k+1]-d[k-1],q=d[k+w]-d[k-w];a+=p*p;b+=p*q;c+=q*q}
      const e=(a+c)/2-Math.sqrt((a-c)*(a-c)/4+b*b);if(e>best){best=e;bp=[X,Y,e]}}
    if(best>400)out.push(bp)}
  return out}
function solve(A,n){for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;if(Math.abs(A[p][i])<1e-10)return null;[A[i],A[p]]=[A[p],A[i]];
    for(let r=0;r<n;r++)if(r!==i){const f=A[r][i]/A[i][i];if(f)for(let c=i;c<=n;c++)A[r][c]-=f*A[i][c]}}return A.map((r,i)=>r[n]/r[i])}
// Least squares over matches [X,Y,x,y], with coordinates scaled to about 1.
function fit(m){const S=600,A=Array.from({length:8},()=>new Float64Array(9));
  const add=(r,b)=>{for(let i=0;i<8;i++)if(r[i]){for(let j=0;j<8;j++)A[i][j]+=r[i]*r[j];A[i][8]+=r[i]*b}};
  for(const[a,b,c,d]of m){const X=a/S-1,Y=b/S-.66,x=c/S-.5,y=d/S-.4;add([X,Y,1,0,0,0,-X*x,-Y*x],x);add([0,0,0,X,Y,1,-X*y,-Y*y],y)}
  const h=solve(A,8);if(!h)return null;h.push(1);
  const mul=(p,q)=>{const o=[];for(let i=0;i<3;i++)for(let j=0;j<3;j++)o.push(p[i*3]*q[j]+p[i*3+1]*q[3+j]+p[i*3+2]*q[6+j]);return o};
  const H=mul(mul([S,0,.5*S,0,S,.4*S,0,0,1],h),[1/S,0,-1,0,1/S,-.66,0,0,1]);return H.map(v=>v/H[8])}
function ransac(m,tol){let best=[],H;const err=(H,q)=>{const[x,y]=apply(H,q[0],q[1]);return Math.hypot(x-q[2],y-q[3])};
  for(let k=0;k<120;k++){const s=new Set;while(s.size<4)s.add(Math.random()*m.length|0);const h=fit([...s].map(i=>m[i]));if(!h)continue;
    const n=m.filter(q=>err(h,q)<tol);if(n.length>best.length){best=n;if(n.length>m.length*.9)break}}
  if(best.length<8)return null;for(let k=0;k<3;k++){H=fit(best);if(!H)return null;const n=m.filter(q=>err(H,q)<tol);if(n.length<8)return null;best=n}
  return{H,n:best.length,m:best}}
export class Tracker{
  constructor(page,skip){this.page=pyramid(page,5);this.pts=[corners(this.page[1],2,skip,34,5),corners(this.page[2],4,skip,20,5),corners(this.page[3],8,skip,11,3)]}
  // One level: find each patch near where H predicts it, then refit H.
  step(H,f,lv,R,P,tol){const k=1<<lv,Hi=inv(H),m=[],N=(2*P+1)**2,T=new Float32Array(N),pts=this.pts[lv];
    const a=apply(H,500,400),b=apply(H,510,400),c=apply(H,500,410),z=k/(Math.sqrt(Math.abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])))/10);
    const L=Math.max(0,Math.min(4,Math.round(Math.log2(z)))),src=this.page[L],q=1<<L,SW=2*R+1,sc=new Float32Array(SW*SW);
    for(const[X,Y]of pts){const[px,py]=apply(H,X,Y),fx=Math.round((px+.5)/k-.5),fy=Math.round((py+.5)/k-.5);
      if(fx<P+R+1||fy<P+R+1||fx>=f.w-P-R-1||fy>=f.h-P-R-1)continue;
      let n=0,s=0,ok=true;for(let j=-P;j<=P&&ok;j++)for(let i=-P;i<=P;i++){const[u,v]=apply(Hi,(fx+i+.5)*k-.5,(fy+j+.5)*k-.5),t=at(src,(u+.5)/q-.5,(v+.5)/q-.5);if(t<0){ok=false;break}T[n++]=t;s+=t}
      if(!ok)continue;s/=N;let tt=0;for(let i=0;i<N;i++){T[i]-=s;tt+=T[i]*T[i]}if(tt<N*30)continue;
      let bs=.72,bi=-1;for(let dy=-R;dy<=R;dy++)for(let dx=-R;dx<=R;dx++){let e=0,ee=0,te=0,t=0;for(let j=-P;j<=P;j++){let o=(fy+dy+j)*f.w+fx+dx-P;for(let i=-P;i<=P;i++){const v=f.d[o++];e+=v;ee+=v*v;te+=T[t++]*v}}
        const g=te/Math.sqrt(tt*Math.max(1e-3,ee-e*e/N)),id=(dy+R)*SW+dx+R;sc[id]=g;if(g>bs){bs=g;bi=id}}
      if(bi<0)continue;const bx=bi%SW,by=bi/SW|0;if(!bx||!by||bx===SW-1||by===SW-1)continue;
      const sub=(l,c,r)=>{const d=l-2*c+r;return d<0?.5*(l-r)/d:0};
      const x=fx+bx-R+sub(sc[bi-1],sc[bi],sc[bi+1]),y=fy+by-R+sub(sc[bi-SW],sc[bi],sc[bi+SW]);
      // The patch was sampled around the rounded pixel, so that pixel's page point is what matched.
      const[u,v]=apply(Hi,(fx+.5)*k-.5,(fy+.5)*k-.5);m.push([u,v,(x+.5)*k-.5,(y+.5)*k-.5])}
    return m.length<10?null:ransac(m,tol)}
  sane(H,w,h){const c=[[0,0],[1123,0],[1123,794],[0,794]].map(p=>apply(H,...p));let a=0;for(let i=0;i<4;i++){const[p,q,r]=[c[i],c[(i+1)%4],c[(i+2)%4]];if((q[0]-p[0])*(r[1]-q[1])-(q[1]-p[1])*(r[0]-q[0])<=0)return false;a+=p[0]*q[1]-q[0]*p[1]}return a/2>w*h*.05}
  track(H,pyr,wide){let r;
    if(wide&&(r=this.step(H,pyr[2],2,6,4,5)))H=r.H;
    r=this.step(H,pyr[1],1,wide?5:7,5,2.5);if(r)H=r.H;
    r=this.step(H,pyr[0],0,3,6,1.2);if(!r||r.n<14||!this.sane(r.H,pyr[0].w,pyr[0].h))return null;
    const r2=this.step(r.H,pyr[0],0,2,6,1);return r2&&r2.n>=14&&this.sane(r2.H,pyr[0].w,pyr[0].h)?r2:r}
}
