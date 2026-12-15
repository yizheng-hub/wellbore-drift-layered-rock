from nested import *
import math
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
root=Path('output/research_v1')
grid=[-.5,-.2,.2,.4,.6]
rng=np.random.default_rng(135)
def factors(h1,h2):return h1,(h1-h2)/(1-h2)
for _ in range(1000):
 n,s,t=np.linalg.qr(rng.normal(size=(3,3)))[0].T
 u=np.linalg.qr(rng.normal(size=(3,3)))[0]
 n=u@n;s=u@s
 h1,h2=rng.choice(grid,2)
 T=(1-h1)*np.eye(3)+h1*np.outer(n,n)+(h1-h2)*np.outer(s,s)
 p=np.column_stack([t,np.cross(u[:,0],t)]) # only first column needed
 Q=np.linalg.qr(np.column_stack([p[:,0],rng.normal(size=(3,2))]))[0][:,1:]
 direct=Q@np.linalg.solve(Q.T@T@Q,Q.T@T@t)
 a1,a2=factors(h1,h2);cn=n@t;cs=s@t
 exact=(a1*cn*(n-cn*t)+a2*cs*(s-cs*t))/(1-a1*cn**2-a2*cs**2)
 np.testing.assert_allclose(exact,direct,atol=1e-12)
@functools.lru_cache(None)
def data(tr):
 X,y,w=a.two.design(a.edges,a.sections,set(tr),'length')
 cs=[]
 for e in a.edges:
  if e['well'] in tr:
   t=e['t'];s=S[e['interval_id']]
   cs.append([np.dot(t,e['normal'])**2,np.dot(t,a.two.strike(s['down_dip_azimuth_deg']))**2])
 return X,y,w,np.array(cs)
@functools.lru_cache(None)
def run(h,tr,w):
 assert w not in tr
 X,y,weights,cs=data(tr)
 f=np.array(factors(*h))
 A=(X@f)/(1-cs@f)[:,None]
 gain=max(0,np.sum(weights[:,None]*A*y)/np.sum(weights[:,None]*A*A))
 err=[]
 for r in S.values():
  if r['well']!=w:continue
  nx,ny,nz=map(float,r['normal']);sx,sy,_=map(float,a.two.strike(r['down_dip_azimuth_deg']))
  t=tuple(map(float,r['initial_tangent']));x=yh=0.
  hn,hs=map(float,f)
  def rhs(t):
   i,j,k=t;c=nx*i+ny*j+nz*k;b=sx*i+sy*j;q=hn*c*c+hs*b*b;g=fac/(1-q)
   return (g*(hn*c*nx+hs*b*sx-q*i),g*(hn*c*ny+hs*b*sy-q*j),g*(hn*c*nz-q*k))
  def step(k,l):
   i=t[0]+l*k[0];j=t[1]+l*k[1];z=t[2]+l*k[2];m=math.sqrt(i*i+j*j+z*z)
   return i/m,j/m,z/m
  for p in r['profiles']:
   fac=float(gain*p['wob']/100)
   L=p['hi']-p['lo'];N=math.ceil(L/1.25);ds=L/N
   for _ in range(N):
    k=rhs(t);u=step(k,ds/2);l=rhs(u);v=step(l,ds/2);m=rhs(v);z=step(m,ds);j=rhs(z)
    x+=ds*(t[0]+2*u[0]+2*v[0]+z[0])/6
    yh+=ds*(t[1]+2*u[1]+2*v[1]+z[1])/6
    t=step(tuple(k[i]+2*l[i]+2*m[i]+j[i] for i in range(3)),ds/6)
  err.append(np.linalg.norm(np.array([x,yh])-r['true_EN_m']))
 return np.mean(err),np.mean(np.square(err)),gain
rows=[]
for name,pairs in [('TI',[(h,h) for h in grid]),('orth',list(itertools.product(grid,repeat=2)))]:
 for i,w in enumerate(W):
  tr=tuple(v for v in W if v!=w)
  def loss(h):
   return np.mean([run(h,tuple(j for j in tr if j!=v),v)[0] for v in tr])
  h=min(pairs,key=loss)
  rows.append([name,i,*h,loss(h),*run(h,tr,w)])
d=pd.DataFrame(rows,columns='model fold h1 h2 inner mae mse gain'.split())
d.to_csv(root/'gao_grid.csv',index=False);print(d);print(np.sqrt(d.groupby('model').mse.mean()))
