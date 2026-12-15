import sys
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import pandas as pd
import numpy as np
sys.path.insert(0,'src')
import paper2_persistence_audit as a
out=Path('output/research_v1')
rows=[]
for mode in ['axis','whole']:
 for angle in range(0,181 if mode=='axis' else 360,15):
  def vectors(r):
   phi=r['down_dip_azimuth_deg']
   p=np.radians(phi+(angle if mode=='whole' else 0))
   d=np.radians(r['dip_deg'])
   return np.array([-np.sin(d)*np.sin(p),-np.sin(d)*np.cos(p),np.cos(d)]),a.two.strike(phi+angle)
  v={r['interval_id']:vectors(r) for r in a.sections}
  for w in sorted(a.m.WELLS):
   train=a.m.WELLS-{w}
   X,Y,wt=a.two.design(a.edges,a.sections,train,'length')
   B=np.array([a.two.fields(np.array(e['t']),*v[e['interval_id']],e['wob']) for e in a.edges if e['well'] in train])
   if not angle:np.testing.assert_allclose(X,B,atol=1e-12)
   q=np.sqrt(wt)[:,None]
   mat=(B*q[:,:,None]).reshape(-1,2)
   beta=np.linalg.lstsq(mat,(Y*q).ravel(),rcond=None)[0]
   for r in a.sections:
    if r['well']!=w:continue
    err=a.two.integrate(r['initial_tangent'],r['profiles'],*vectors(r),*beta)-np.array(r['true_EN_m'])
    rows.append([mode,angle,a.CORE_MAP[r['well_code']],r['interval_id'].split(':')[-1],*err,err@err,*beta,np.linalg.cond(mat)])
df=pd.DataFrame(rows,columns='mode angle well section east north sq bn bs cond'.split())
df.to_csv(out/'rotation_sections.csv',index=False)
s=np.sqrt(df.groupby(['mode','angle','well']).sq.mean().unstack())
s['pooled']=np.sqrt((s**2).mean(axis=1))
s.to_csv(out/'rotation.csv')
print(s.loc['axis'].round(3));print(s.loc['whole'].loc[[0,90,180]])
assert abs(s.loc[('axis',0),'pooled']-3.166)<.001
np.testing.assert_allclose(s.loc['axis'].iloc[0],s.loc['axis'].iloc[-1])
