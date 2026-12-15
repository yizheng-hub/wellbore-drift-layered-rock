from pathlib import Path
Path('output/research_v2').mkdir(parents=True,exist_ok=True)
import pandas as pd,hashlib
root=Path('output/research_v2')
d=Path('intermediate/frozen/natural_interval_screening_20261031/internal')
p=pd.read_csv(d/'18井资料交集与排除原因.csv')
p=p[(p.nearvertical_natural_m>0)&(p.usable_geology_segments==0)]
assert len(p)==6
out=[]
for kind in ['primary','surface_component_sensitivity']:
 def load(s):return pd.read_csv(d/f'{kind}_{s}.csv')
 for j,r in enumerate(p.itertuples()):
  def g(s):
   q=load(s)
   return q[q.well==r.well]
  t=g('产状覆盖')
  out.append([kind,f'U{j+1:02}',r.well_code,len(t),t.natural_length_m.sum(),t.start_MD_m.min(),t.end_MD_m.max(),r.attitude_min_MD_m,r.attitude_max_MD_m,t.attitude_overlap_m.sum(),len(g('短段排除')),len(g('产状匹配可用段'))])
a=pd.DataFrame(out,columns='scenario alias archive n m start end top base overlap short eligible'.split())
a.to_csv(root/'audit27.csv',index=False);print(a.to_string(index=False))
