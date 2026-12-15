from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd
sys.path.insert(0,'src')
import paper2_persistence_audit as a
out=Path('output/research_v1')
D=a.windows()
d=D[D.L==150].sort_values(['section','md'])
assert len(d)==104
sec={s['interval_id'].split(':')[-1]:s for s in a.sections}
ss=[sec[k] for k in d.section]
models={(w,k):a.m.fit(k,a.edges,a.sections,a.m.WELLS-{w}) for w in a.m.WELLS for k in ['eta_natural','normal_strike_natural']}
B=np.array([[[models[s['well'],k][p+'_per_m'] for p in ['eta_n','eta_s']] for s in ss] for k in ['eta_natural','normal_strike_natural']])
x=np.stack(d.X)[:,:,0]
I=np.arcsin(np.linalg.norm(x,axis=1))
A=np.arctan2(x[:,0],x[:,1])
dip=np.deg2rad([s['dip_deg'] for s in ss])
phi=d.phi.to_numpy()
wob=np.array([next(p['wob'] for p in s['profiles'] if p['lo']<=md<p['hi'])/100 for s,md in zip(ss,d.md)])
def vec(i,p):return np.stack([np.sin(i)*np.sin(p),np.sin(i)*np.cos(p),np.cos(i)],axis=-1)
strike=np.array([np.cos(phi),-np.sin(phi)]).T
def dot(x,y):return (x*y).sum(-1,keepdims=True)
def unit(x):return x/np.sqrt(dot(x,x))
rng=np.random.default_rng(701)
ix=np.unique(d.section,return_inverse=True)[1]
def noise(index):
 return rng.normal(size=(200,max(index)+1))[:,index]
ni,na,nd,np_,nw=[noise(i) for i in [np.arange(104),np.arange(104),ix,ix,ix]]
truth={};curve=[]
for L in [30,60,90,150]:
 g=d[['well','section','md']].merge(D[D.L==L],on=['well','section','md'],validate='1:1')
 y=np.stack(g.y)
 truth[L]=y+L*x
 for name,q in [('EN',np.linalg.norm(y,axis=1)),('strike',dot(y,strike).ravel())]:
  rms=np.sqrt(np.mean(q*q))
  curve.append([L,name,rms,2*rms/L**2])
df=pd.DataFrame(curve,columns=['L','axis','rms','effective_curvature'])
df.to_csv(out/'scale_residual.csv',index=False);print(df)
scores=[]
def sim(name,si=0,sa=0,sd=0,sp=0,sw=0):
 n=1 if name=='base' else 200
 t=vec(I+np.deg2rad(si*ni[:n]),A+np.deg2rad(sa*na[:n]))
 p=phi+np.deg2rad(sp*np_[:n])
 normal=vec(-dip-np.deg2rad(sd*nd[:n]),p)
 axis=np.stack([np.cos(p),-np.sin(p),p*0],axis=-1)
 load=wob*(1+sw*nw[:n])
 def rhs(t):
  cn=dot(normal,t);cs=dot(axis,t)
  return load[...,None]*(B[:,None,:,0,None]*cn*(normal-cn*t)+B[:,None,:,1,None]*cs*(axis-cs*t))
 initial=t;K=rhs(t)
 h=5
 pos=0
 for L in range(h,151,h):
  k=rhs(t);u=unit(t+h*k/2);l=rhs(u);v=unit(t+h*l/2);m=rhs(v);z=unit(t+h*m)
  pos=pos+h*(t+2*u+2*v+z)/6
  t=unit(t+h*(k+2*l+2*m+rhs(z))/6)
  if L not in truth:continue
  for method,P in [('integrate',pos),('quadratic',L*initial+L**2*K/2)]:
   err=P[...,:2]-truth[L]
   for axisname,q in [('strike',dot(err,strike)),('EN',err)]:
    rm=np.sqrt((q*q).sum(-1).mean(-1))
    if name=='base' and method=='integrate' and axisname=='strike':
     ref=pd.read_csv(out.parent/'knowledge_discovery/persistence_audit/common_origins.csv').set_index('L')
     np.testing.assert_allclose(rm[:,0],ref.loc[L,['single_strike','fixed_strike']],atol=1e-7)
    gain=100*(1-rm[1]/rm[0])
    scores.append([name,method,L,axisname,rm[0].mean(),rm[1].mean(),*np.percentile(gain,[5,50,95]),np.mean(gain>0)])
for args in [('base',),('incl',.05),('azi',0,5),('dip',0,0,.5),('bearing',0,0,0,10),('wob',0,0,0,0,.1),('joint',.05,5,.5,10,.1),('high',.1,10,1,20,.2)]:sim(*args)
z=pd.DataFrame(scores,columns='scenario method L axis normal fixed p05 median p95 positive'.split())
z.to_csv(out/'scale_noise.csv',index=False)
print(z[(z.axis=='strike')&((z.scenario=='base')|((z.L==150)&(z.method=='integrate')))].round(4).to_string(index=False))
