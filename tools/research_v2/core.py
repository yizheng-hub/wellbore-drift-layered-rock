from numba import njit
from pathlib import Path
Path('output/research_v2').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd,math,functools,itertools
root=Path('output/research_v2')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research_v1'))
from eval_ops import W,S,a,prepare,fit,geometry

sec=list(S.values())
ids=[r['interval_id'].split(':')[-1] for r in sec]
code=[a.CORE_MAP[r['well_code']] for r in sec]
group=np.array([W.index(r['well']) for r in sec])
edge=np.array([list(S).index(e['interval_id']) for e in a.edges])
T=np.array([r['initial_tangent'] for r in sec])
Y=np.array([r['true_EN_m'] for r in sec])
L=np.array([r['length_m'] for r in sec])
N=np.array([r['normal'] for r in sec])
phi=np.deg2rad([r['down_dip_azimuth_deg'] for r in sec])
def strike(p):return np.stack([np.cos(p),-np.sin(p),np.zeros_like(p)],axis=-1)
profiles=[np.array([[p['hi']-p['lo'],p['wob']/100] for p in r['profiles']]) for r in sec]
@njit
def unit(t):return t/np.sqrt(t@t)
@njit
def rhs(t,terms,h,b):
 u=t*0
 for op in terms:
  v=op[:3];c=t[0]*v[0]+t[1]*v[1]+t[2]*v[2]
  f=op[3]*(math.hypot(t[0],t[1])**op[4])
  for i in range(int(op[5])):f*=op[6+3*i]*t[0]+op[7+3*i]*t[1]+op[8+3*i]*t[2]
  u+=f*(v-c*t)
 if h!=0 or b!=0:u/=1-h*(terms[0,:3]@t)**2-b*(terms[1,:3]@t)**2
 return u
@njit
def path(t,lengths,terms,h=0.,b=0.):
 x=t*0
 for j,Lj in enumerate(lengths):
  ops=terms[j]
  n=math.ceil(Lj/1.25);step=Lj/n
  for _ in range(n):
   k=rhs(t,ops,h,b);u=unit(t+.5*step*k);l=rhs(u,ops,h,b)
   v=unit(t+.5*step*l);m=rhs(v,ops,h,b);z=unit(t+step*m)
   x+=step*(t+2*u+2*v+z)/6
   t=unit(t+step*(k+2*l+2*m+rhs(z,ops,h,b))/6)
 return x[:2]
def ns(j,beta,axis,den=(0.,0.),t=None,pr=None):
 p=profiles[j] if pr is None else pr
 ops=np.zeros((len(p),2,9));ops[:,:,:3]=ops[:,:,6:]=[N[j],axis]
 ops[:,:,3]=p[:,1,None]*beta;ops[:,:,5]=1
 return path(T[j] if t is None else t,p[:,0].copy(),ops,*den)
@functools.lru_cache(None)
def train(tr):
 X,y,q=a.two.design(a.edges,a.sections,{W[k] for k in tr},'length')
 return X,y,q,np.where(np.isin(group[edge],tr))[0]
def ls(X,y,q):
 return np.linalg.lstsq((X*np.sqrt(q[:,None,None])).reshape(-1,X.shape[-1]),(y*np.sqrt(q[:,None])).ravel(),rcond=None)[0]
folds=tuple(range(4))
def omit(tr,k):return tuple(i for i in tr if i!=k)
def index(tr):return np.flatnonzero(np.isin(group,tr))
def pooled(d,val='sq'):return np.sqrt(d.groupby('well')[val].mean().mean())
if __name__=='__main__':
 for w in folds:
  tr=omit(folds,w);X,y,q,_=train(tr);beta=ls(X,y,q)
  for j in index([w]):
   np.testing.assert_allclose(ns(j,beta,strike(phi[j])),a.two.integrate(T[j],sec[j]['profiles'],N[j],strike(phi[j]),*beta),atol=1e-8)
 print('RK4 passed')
