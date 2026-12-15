from ridge import *
from synthetic import pool,prepare
mud=pd.read_csv(out/'record_covariates.csv')
ops=list(dict.fromkeys(o for law in pool() for o in law))
def augmented(r):
 q=mud[(mud.section==r.section)&(mud.lo<=r.md)&(mud.hi>r.md)].iloc[0]
 t,b,k=r.X[:,:3].T
 extras=np.stack([x*z for x in (t,k) for z in (q.density-1.25,q.flow-35)],axis=1)
 h=np.r_[t,np.sqrt(1-t@t)]
 gen=np.stack(list(prepare(ops,S[r.section]['interval_id'],q)(h)),axis=1)[:2]
 return np.c_[features(r)[:,:9],extras,gen]
rows=[]
for L,d in D.groupby('L'):
 d=d.reset_index(drop=True)
 X=np.stack([augmented(r) for r in d.itertuples()]);Y=np.stack(d.y);W=d.well.to_numpy()
 assert np.isfinite(X).all()
 for name,B in [('M3',X[:,:,:8]),('M4',X[:,:,:9]),('mudN',np.delete(X[:,:,:13],8,axis=2)),('mudNS',X[:,:,:13]),('M8',np.delete(X,range(9,13),axis=2))]:
  for w in sorted(set(W)):
   tr=W!=w;te=(~tr)&d.common.values
   if not te.any():continue
   def loss(alpha):
    return np.mean([np.mean(np.sum((pred(B,Y,W,tr&(W!=v),W==v,alpha)-Y[W==v])**2,axis=1)) for v in sorted(set(W[tr]))])
   alpha=min([.001,.01,.1,1.,10.],key=loss)
   e=pred(B,Y,W,tr,te,alpha)-Y[te];p=d.phi[te].values
   for en,s in zip((e**2).sum(1),(e[:,0]*np.cos(p)-e[:,1]*np.sin(p))**2):rows.append([L,name,w,alpha,en,s])
q=pd.DataFrame(rows,columns='L model well alpha en strike'.split())
idx=['L','model'];C=['en','strike']
z=np.sqrt(q.groupby(idx)[C].mean().join(q.groupby(idx+['well'])[C].mean().groupby(idx).mean(),rsuffix='_equal'))
np.testing.assert_allclose(z.loc[150].loc['M4'],pd.read_csv(out/'ridge_common.csv',index_col=[0,1]).loc[(150,'M4'),z.columns])
z.to_csv(out/'augmented.csv');print(z.loc[150])
