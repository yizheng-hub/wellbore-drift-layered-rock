from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd
sys.path[:0]=['src','tools']
import paper2_persistence_audit as a
from paper2_eqgpt_gao_residual_20261203 import read,BASE,OUT,PHYSICS,sections_and_edges
out=Path('output/research_v1')
base=read(BASE);phys=read(PHYSICS)
arch=read(OUT/'eqgpt_gao_residual_20261203.json')['cases']
_,_,loads=sections_and_edges()
S={s['interval_id']:s for s in a.sections}
rows=[];sim=[]
for case,data in arch.items():
 mode,stage=case.split('/')
 scope='closed' if mode.startswith('closed') else 'natural'
 lengths=base[scope]['lengths_m']
 assert len(lengths)==(10 if scope=='closed' else 19)
 for r in data['rows']:
  method=r['model']
  if method.startswith('random'):continue
  uid=r['interval'];j=sorted(lengths).index(uid)
  actual=np.array([r['actual_E_m'],r['actual_N_m']])
  def score(name,v):
   err=np.linalg.norm(actual-v)
   angle=np.degrees(np.arctan2(abs(actual[0]*v[1]-actual[1]*v[0]),actual@v)) if min(np.linalg.norm(actual),np.linalg.norm(v))>=.01 else np.nan
   joint=bool(err<=.005*lengths[uid] and angle<=15)
   rows.append([case,name,j,lengths[uid],err,angle,joint])
   return joint
  assert score(method,np.array([r['predicted_E_m'],r['predicted_N_m']]))==r['joint_pass']
  if method!='regional':continue
  info=(phys[mode] if scope=='closed' else phys['natural'][mode.removeprefix('natural_')])[stage]['inputs'][uid]
  train=set(info['train']);assert r['well'] not in train
  donors=[S[x['interval']] for x in info['individual_donors']]
  assert all(s['well'] in train for s in donors)
  L=info['planned_length_m']
  if not donors or not L:
   score('NS_donor',np.zeros(2));continue
  model=a.forecast(train,a.sections,a.edges)
  def run(h):
   t=np.r_[h,np.sqrt(1-h@h)]
   traj={}
   for s in donors:
    q=dict(s,initial_tangent=t,profiles=[dict(lo=0,hi=L,wob=loads[s['interval_id']])])
    traj.setdefault(s['well'],[]).append(a.two.predict(q,model))
   return np.mean([np.mean(t,axis=0) for t in traj.values()],axis=0)
  v=run(np.zeros(2));score('NS_donor',v)
  for cap in [.1,.25,.5]:
   h=-v/max(L,np.linalg.norm(v)/np.sin(np.deg2rad(cap)))
   u=run(h)
   sim.append([case,j,cap,L,np.linalg.norm(v),np.linalg.norm(u),np.linalg.norm(actual),np.linalg.norm(actual+u-v)])
df=pd.DataFrame(rows,columns='case method id drilled_m error angle joint'.split())
df.to_csv(out/'mapped_checks.csv',index=False)
z=df.groupby(['case','method']).agg(n=('joint','size'),passed=('joint','sum'),bearing=('angle',lambda x:(x<=15).sum()),rmse=('error',lambda x:np.sqrt(np.mean(x*x))))
z.to_csv(out/'mapped_summary.csv');print(z.loc['closed/design'])
s=pd.DataFrame(sim,columns='case id cap L model_original model_new observed scenario'.split())
s.to_csv(out/'compensation.csv',index=False)
print(s.groupby(['case','cap']).agg(n=('id','size'),before=('model_original','mean'),after=('model_new','mean'),proxy=('scenario','mean')))
