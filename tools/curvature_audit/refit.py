"""Post hoc influence: exclude each well from BOTH training and testing, then refit."""
from panel import A,sys
import pandas as pd,numpy as np,functools
sys.path.insert(0,str(A.parents[2]/'src'))
import paper2_restore_four_wells_three_intervals_20261101 as r
from paper2_four_well_supplementary_diagnosis_20261101 import errors
b=r.base
ss=b.load(r.OUT/'internal/验证自然段与独立输入.json')
ee=b.load(r.OUT/'internal/训练曲率观测.json')
ids=b.load(b.SCREEN/'internal/井号脱敏映射.json')
@functools.lru_cache(None)
def assess(train,h,kind):
 assert h not in train
 e=[x for x in ee if x['well'] in train]
 s=[x for x in ss if x['well'] in train]
 if isinstance(kind,float):
  m=b.fit(e,train,dict(h=kind,shape='identity',beta=0.))
  f=b.predict
 else:
  m=r.fit(kind,e,s,train);f=r.natural_predict
 return pd.DataFrame([errors(np.array(x['true_EN_m']),f(x,m)) for x in ss if x['well']==h])
def choose(train,menu):
 scores={c:np.mean([assess(train-{v},v,c).vector_error_m.mean() for v in sorted(train)]) for c in menu}
 return next(c for c in menu if scores[c]<=min(scores.values())+1e-9)
rows=[]
for omit in [None]+sorted(r.WELLS):
 w=frozenset(r.WELLS-{omit})
 for h in sorted(w):
  train=w-{h}
  for name,c in [('gao',choose(train,sorted(b.H_GRID,key=lambda x:(abs(x),x)))),('selected',choose(train,r.POOL)),('Eq10',r.POOL[1])]:
   z=assess(train,h,c)
   rows.append(dict(omit=ids.get(omit,'full'),test=ids[h],method=name,chosen=str(c),sections=len(z),mse=(z.vector_error_m**2).mean(),angle=z.angular_abs_error_deg.mean(),angles=z.angular_abs_error_deg.count()))
d=pd.DataFrame(rows);d.to_csv(A/'refit_folds.csv',index=False)
x=d.groupby(['omit','method']).mse.mean().unstack()**.5
assert np.allclose(x.loc['full',['gao','selected','Eq10']],[4.61441757,3.52512305,3.16586894],atol=2e-5)
x['gain_pct']=100*(1-x.selected/x.gao);print(x.round(3));x.to_csv(A/'refit.csv')
