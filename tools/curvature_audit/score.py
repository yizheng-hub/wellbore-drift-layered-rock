"""Offline replay: python score.py. No provider keys or network required."""
from panel import A,digest,json,sys
import csv,itertools,numpy as np
sys.path.insert(0,str(A.parents[2]/'src'))
import paper2_restore_four_wells_three_intervals_20261101 as core
from paper2_four_well_supplementary_diagnosis_20261101 import errors
D=core.OUT/'internal'
sec=core.base.load(D/'验证自然段与独立输入.json')
edges=core.base.load(D/'训练曲率观测.json')
ids=core.base.load(core.base.SCREEN/'internal/井号脱敏映射.json')
W=core.WELLS
assert len(sec)==19 and {s['well'] for s in sec}==W
if '--replication' in sys.argv:A=A/'replication'
spec=json.loads((A/'protocol.json').read_text())
sha=digest(A/'protocol.json')
assert sha==(A/'protocol.sha256').read_text()
C=['N1','NS1','NV1','N2','NS2','NV2','N0','NS0','NV0']
def save(name,rows):
 with (A/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def transform(p):
 def change(r):return dict(r,wob=100*(r['wob']/100)**p)
 return [change(r) for r in edges],[dict(s,profiles=list(map(change,s['profiles']))) for s in sec]
loss={};test={};pred=[];trials=[]
for power,label in [(1,'1'),(.5,'2'),(0,'0')]:
 e,ss=transform(power)
 for kind,prefix in zip(core.POOL,['N','NS','NV']):
  c=prefix+label
  for n in (2,3):
   for group in itertools.combinations(sorted(W),n):
    train=set(group)
    m=core.fit(kind,[a for a in e if a['well'] in train],[s for s in ss if s['well'] in train],train)
    for v in sorted(W-train):
     rows=[]
     for i,s in enumerate(ss):
      if s['well']!=v:continue
      y=core.natural_predict(s,m)
      a=errors(np.array(s['true_EN_m']),y);rows.append(a)
      if n==3:pred.append(dict(structure=c,well=ids[v],row=i+1,E=y[0],N=y[1],**a))
     if n==2:
      h,=W-train-{v}
      loss[c,h,v]=np.mean([a['vector_error_m'] for a in rows])
     else:
      angles=[a['angular_abs_error_deg'] for a in rows if a['angular_abs_error_deg'] is not None]
      test[c,v]=[np.mean([a['vector_error_m']**2 for a in rows]),np.mean(angles),len(angles)]
save('outer_predictions',pred)
for h in sorted(W):
 for c in C:
  loss[c,h]=np.mean([loss[c,h,v] for v in sorted(W-{h})])
  trials.append(dict(held=ids[h],candidate=c,inner_m=loss[c,h],outer_rmse_m=test[c,h][0]**.5,outer_mae_deg=test[c,h][1],angles=test[c,h][2]))
save('folds',trials)
def select(menu,h):
 best=min(loss[c,h] for c in menu)
 return next(c for c in C if c in menu and loss[c,h]<=best+1e-9)
def evaluate(menu):
 chosen={h:select(menu,h) for h in sorted(W)}
 a=np.array([test[c,h] for h,c in chosen.items()])
 return dict(rmse_m=np.sqrt(a[:,0].mean()),mae_deg=a[:,1].mean(),angles=a[:,2].sum(),eq10=int('NS1' in menu),recall=np.mean([c==select(C,h) for h,c in chosen.items()]),inner_m=np.mean([loss[c,h] for h,c in chosen.items()]),**{ids[h]:np.sqrt(test[c,h][0]) for h,c in chosen.items()}),{ids[h]:c for h,c in chosen.items()}
for c,x in zip(C,[3.72008686,3.16586894,3.54344894]):assert abs(evaluate([c])[0]['rmse_m']-x)<2e-5
assert round(evaluate(C[:3])[0]['rmse_m'],3)==3.525
summary=[];details=[]
def report(label,k,menus):
 scores=[]
 for j,menu in enumerate(menus):
  s,z=evaluate(menu);scores.append(s)
  details.append(dict(method=label,k=k,draw=j,menu=' '.join(menu),chosen=json.dumps(z),**s))
 row=dict(method=label,k=k,n=len(scores),**{key:np.mean([r[key] for r in scores]) for key in scores[0]})
 summary.append(row)
 print(label,k,*[round(row[key],4) for key in ('rmse_m','mae_deg','eq10','recall','inner_m')])
for c in C:report(c,1,[[c]])
report('exhaustive',9,[C])
models={}
for m in spec['models']:
 files=sorted(A.glob(m+'_*.json'))
 ranks=[]
 for f in files:
  r=json.loads(f.read_text());assert r['protocol']==sha
  if r['ranking']:
   assert sorted(r['ranking'])==sorted(C)
   ranks.append(r['ranking'])
 print(m,len(ranks),len(files))
 if len(ranks)==9:models[m]=ranks
 elif ranks:models[m+' (incomplete, descriptive only)']=ranks
for k in [1,3,5]:
 report('uniform',k,itertools.combinations(C,k))
 if k<=3:report('uniform_linear',k,itertools.combinations(C[:3],k))
 report('linear_first',k,[C[:k]])
 report('complexity_first',k,[['N1','N2','N0','NS1','NV1'][:k]])
 for m,ranks in models.items():report(m,k,[r[:k] for r in ranks])
save('summary',summary);save('search_details',details)

