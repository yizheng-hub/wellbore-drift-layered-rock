from pathlib import Path
import numpy as np,pandas as pd,itertools
from panel import A
d=pd.read_csv(A.parent/'four_well_supplementary_experiments_20261101/自然段直接验证逐段预测_脱敏.csv')
assert not d.duplicated(['model','interval_id']).any()
assert d.groupby('model').size().eq(19).all()
w='well_code'
d['sq']=(d.true_E_m-d.pred_E_m)**2+(d.true_N_m-d.pred_N_m)**2
assert np.allclose(d.sq,d.vector_error_m**2)
d['radial']=(d.true_distance_m-d.pred_distance_m)**2
d['direction']=d.sq-d.radial
d['joint']=(d.vector_error_m<=.005*d.length_m)&(d.angular_abs_error_deg<=15)
g=d.groupby(['model',w])[['sq','radial','direction','angular_abs_error_deg','joint']].mean()
g.to_csv(A/'components.csv')
rows=[]
def compare(x,y):
 a,b=g.loc[x],g.loc[y];gain=b.sq-a.sq
 for omit in ['none']+list(a.index):
  keep=a.index!=omit
  r=lambda z:np.sqrt(z.sq[keep].mean())
  rows.append(dict(method=x,reference=y,omit=omit,rmse=r(a),base=r(b),gain_pct=100*(1-r(a)/r(b)),well_wins=sum(gain[keep]>0),radial_gain=(b.radial-a.radial)[keep].mean(),direction_gain=(b.direction-a.direction)[keep].mean(),mae_deg=a.angular_abs_error_deg[keep].mean()))
for x,y in [('training_selected','gao_natural'),('normal_strike_natural','gao_natural'),('normal_strike_natural','eta_natural'),('normal_strike_natural','normal_vertical_natural')]:compare(x,y)
p=pd.DataFrame(rows);p.to_csv(A/'influence.csv',index=False);print(p.iloc[:5].round(3).to_string(index=False))
print(d.groupby('model').joint.sum())
print((g.loc['gao_natural']-g.loc['training_selected']).round(3))
f=pd.read_csv(A/'folds.csv')
for flag in ['0','2','1']:
 tab=f[f.candidate.str.endswith(flag)].set_index('held')
 u=[tab[tab.candidate==c+flag].outer_rmse_m for c in ['N','NS','NV']]
 print(flag,[(x**2).mean()**.5 for x in u],[(u[1]<x).sum() for x in u])
