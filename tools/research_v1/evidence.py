from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd,json,itertools
sys.path[:0]=['tools','src']
import paper2_persistence_audit as a
from draw_cretaceous_log_drift_20261205 import load_wells,read_ledger
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata
out=Path('output/research_v1')
logs=read_ledger('cretaceous_time_fraction_20261204')['curves']
assert not set(logs)&set(a.m.WELLS)
att=pd.read_csv('intermediate/frozen/natural_interval_screening_20261031/internal/18井资料交集与排除原因.csv')
print(att.columns.tolist())
A=pd.DataFrame([[w,*x,np.diff(q['Electrical'])[0],np.diff(q.get('Multishot',[np.nan,np.nan]))[0]] for w,d,t,x,q in load_wells()],columns='well GR DT delta multi'.split())
A.to_csv(out/'auxiliary.csv',index=False);print(A)
for x in (A.GR,A.DT):
 rho=lambda y:np.corrcoef(rankdata(x),rankdata(y))[0,1]
 print(rho(A.delta),np.mean([abs(rho(y))>=abs(rho(A.delta))-1e-8 for y in itertools.permutations(A.delta)]))
s=a.sections
W=np.array([a.CORE_MAP[q['well_code']] for q in s])
L=np.array([q['length_m'] for q in s])
Y=np.array([q['true_EN_m'] for q in s])
T=np.array([q['initial_tangent'][:2] for q in s])
X=np.array([[*t,*q['normal'],l,q['start_MD_m'],q['profiles'][0]['wob'],q['profiles'][0]['rpm']] for q,t,l in zip(s,T,L)])
rows=[]
for w in sorted(set(W)):
 tr=W!=w;te=~tr
 rate=Y[tr]/L[tr,None];res=rate-T[tr]
 methods={'entry':T[te],'regional':np.tile(np.mean([rate[W[tr]==u].mean(0) for u in sorted(set(W[tr]))],0),(te.sum(),1)),'res_mean':T[te]+res.mean(0)}
 for name,m in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=10))),('RF',RandomForestRegressor(n_estimators=300,random_state=42,min_samples_leaf=2)),('ET',ExtraTreesRegressor(n_estimators=300,random_state=42,min_samples_leaf=2))]:
  methods[name]=T[te]+m.fit(X[tr],res).predict(X[te])
 model=a.forecast({q['well'] for q,c in zip(s,W) if c!=w},s,a.edges)
 methods['NS']=np.stack([a.two.predict(q,model) for q,c in zip(s,W) if c==w])/L[te,None]
 for k,u in methods.items():
  for j,x in zip(np.where(te)[0],u*L[te,None]):
   y=Y[j];err=np.linalg.norm(x-y)
   ang=np.degrees(np.arctan2(abs(x[0]*y[1]-x[1]*y[0]),x@y)) if min(np.linalg.norm(x),np.linalg.norm(y))>=.01 else np.nan
   rows.append([w,j,k,err**2,ang,err<=L[j]*.005 and ang<=15])
d=pd.DataFrame(rows,columns='well id method mse angle joint'.split())
d.to_csv(out/'empirical.csv',index=False)
print(pd.concat([np.sqrt(d.groupby('method').mse.mean()),np.sqrt(d.groupby(['method','well']).mse.mean().groupby('method').mean()),d.groupby('method').joint.sum()],axis=1))
r=[]
for f in sorted((out/'blind').glob('*.json')):
 j=json.loads(f.read_text(encoding='utf-8-sig'));u=j.get('usage') or {}
 r.append([j['spec']['model'],j.get('status','exception'),j['seconds'],u.get('total_tokens'),u.get('prompt_tokens'),u.get('completion_tokens')])
c=pd.DataFrame(r,columns='model status seconds tokens prompt completion'.split())
c.to_csv(out/'costs.csv',index=False);print(c.groupby(['model','status']).tokens.agg(['size','sum']),c.sum(numeric_only=True))
