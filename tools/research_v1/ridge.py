from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd
sys.path.insert(0,'src')
import paper2_persistence_audit as a
out=Path('output/research_v1')
D=a.windows()
S={s['interval_id'].split(':')[-1]:s for s in a.sections}
D['common']=D.set_index(['well','section','md']).index.isin(D[D.L==150].set_index(['well','section','md']).index)
rng=np.random.default_rng(20261215)
rot={}
for w in sorted(a.m.WELLS):
 ids=[k for k,s in S.items() if s['well']==w]
 rot.update(dict(zip(ids,rng.permutation(ids))))
def features(r):
 t,b,k,n,s=r.X[:,:5].T
 p=next(p for p in S[r.section]['profiles'] if p['lo']<=r.md<p['hi'])
 def axis(phi):
  u=np.array([np.cos(phi),-np.sin(phi)])
  return (u@t)*(u-(u@t)*t)
 np.testing.assert_allclose(axis(r.phi),s,atol=1e-12)
 w=p['wob']/100;rpm=p['rpm']/100
 return np.stack([t,b,k,w*t,w*k,rpm*t,rpm*k,n,s,-(1-t@t)*t,axis(r.phi+np.pi/4),axis(np.deg2rad(S[rot[r.section]]['down_dip_azimuth_deg']))],axis=1)
def pred(X,Y,W,tr,te,alpha):
 assert not set(W[tr])&set(W[te])
 wt=1/np.sqrt(pd.Series(W[tr]).map(pd.Series(W[tr]).value_counts()).to_numpy()*len(set(W[tr])))
 A=(X[tr]*wt[:,None,None]).reshape(-1,X.shape[-1]);y=(Y[tr]*wt[:,None]).ravel()
 scale=np.maximum(np.linalg.norm(A,axis=0),1e-12)
 A=A/scale
 return X[te]@(np.linalg.solve(A.T@A+alpha*np.eye(len(scale)),A.T@y)/scale)
res=[]
for L in [30,60,90,150]:
 d=D[D.L==L].reset_index(drop=True)
 assert d.common.sum()==104
 X=np.stack([features(r) for r in d.itertuples()]);Y=np.stack(d.y);W=d.well.to_numpy()
 base=list(range(8))
 for name,cols in dict(M0=[],M1=[0,1,2],M2=base[:-1],M3=base,M4=base+[8],M5=base+[9],M6=base+[10],M7=base+[11],N=[0,1,2,7],NS=[0,1,2,7,8]).items():
  for w in sorted(set(W)):
   tr=W!=w;te=~tr;B=X[:,:,cols]
   def loss(alpha):
    return np.mean([np.mean(np.sum((pred(B,Y,W,tr&(W!=v),W==v,alpha)-Y[W==v])**2,axis=1)) for v in sorted(set(W[tr]))])
   alpha=min([.001,.01,.1,1.,10.],key=loss) if cols else 0
   err=(pred(B,Y,W,tr,te,alpha) if cols else 0)-Y[te]
   g=d.loc[te,['well','section','md','L','common']].copy()
   phi=d.phi[te].to_numpy()
   g['model']=name;g['alpha']=alpha
   g['east'],g['north']=err.T**2
   g['strike']=(err[:,0]*np.cos(phi)-err[:,1]*np.sin(phi))**2
   g['dip']=(err[:,0]*np.sin(phi)+err[:,1]*np.cos(phi))**2
   g['en']=g.east+g.north
   np.testing.assert_allclose(g.en,g.strike+g.dip,atol=1e-12)
   if not cols:np.testing.assert_allclose(g.en,d.tangent[te])
   res.append(g)
R=pd.concat(res);R.to_csv(out/'ridge_errors.csv',index=False)
idx=['L','model'];cols=['en','strike','dip','east','north']
for key,r in [('common',R[R.common]),('all',R)]:
 well=r.groupby(idx+['well'])[cols].mean()
 o=np.sqrt(r.groupby(idx)[cols].mean())
 e=np.sqrt(well.groupby(idx).mean())
 z=o.join(e,rsuffix='_equal')
 z.to_csv(out/f'ridge_{key}.csv')
 if key=='common':print(z.loc[150,['en','strike','en_equal','strike_equal']].round(4))
