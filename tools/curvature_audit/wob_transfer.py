"""Conditional sensitivity: no held-out WOB profile in either validation loop."""
from refit import b,r,ss,ee,ids,errors,np,pd,A,functools
@functools.lru_cache(None)
def predict(train,held,c,blind):
 assert held not in train
 edges=[x for x in ee if x['well'] in train]
 sections=[s for s in ss if s['well'] in train]
 means=[]
 for w in sorted(train):
  pieces=[p for s in sections if s['well']==w for p in s['profiles']]
  means.append(np.average([p['wob'] for p in pieces],weights=[p['hi']-p['lo'] for p in pieces]))
 load=float(np.mean(means))
 if isinstance(c,float):
  model=b.fit(edges,train,dict(h=c,shape='identity',beta=0.))
  f=b.predict
 else:
  model=r.fit(c,edges,sections,train)
  f=r.natural_predict
 rows=[]
 for i,s in enumerate(ss):
  if s['well']!=held:continue
  inputs={k:s[k] for k in ('initial_tangent','length_m','normal','down_dip_azimuth_deg')}
  inputs['profiles']=[dict(lo=0.,hi=s['length_m'],wob=load,rpm=0.)] if blind else s['profiles']
  y=f(inputs,model)
  rows.append(dict(index=i,held=ids[held],training_load=load,chosen=c,**errors(np.array(s['true_EN_m']),y)))
 return pd.DataFrame(rows)
out=[]
for blind in [False,True]:
 for h in sorted(r.WELLS):
  train=frozenset(r.WELLS-{h})
  for name,opts in [('Gao',sorted(b.H_GRID,key=lambda z:(abs(z),z))),('selected',r.POOL),('Eq10',[r.POOL[1]])]:
   loss={c:np.mean([predict(train-{v},v,c,blind).vector_error_m.mean() for v in sorted(train)]) for c in opts}
   c=next(c for c in opts if loss[c]<=min(loss.values())+1e-9)
   out.append(predict(train,h,c,blind).assign(method=name,training_load_only=blind))
z=pd.concat(out);assert z.angular_abs_error_deg.count()==114
z.to_csv(A/'wob_sections.csv',index=False)
w=z.assign(mse=z.vector_error_m**2).groupby(['training_load_only','method','held'])[['mse','angular_abs_error_deg']].mean()
p=w.groupby(level=[0,1]).mean();p['rmse']=p.mse**.5
assert np.allclose(p.loc[False].rmse,[3.16586894,4.61441757,3.52512305],atol=2e-5)
print(p);print(100*(1-p.loc[(True,'selected'),'rmse']/p.loc[(True,'Gao'),'rmse']))
print(w.loc[True].mse.unstack()**.5)
p.to_csv(A/'wob_summary.csv')
