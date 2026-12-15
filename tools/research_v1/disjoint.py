import pandas as pd,numpy as np
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
v=Path('output/research_v1')
x=pd.read_csv(v/'ridge_errors.csv')
d=x[x.common & (x.L==150) & (x.model=='M3')].copy()
assert len(d)==104
rows=[]
for direction in [1,-1]:
 keep=[]
 for sec,g in d.groupby('section'):
  prev=-np.inf
  for md in sorted(g.md*direction):
   if md-prev>=150:
    keep.append((sec,direction*md));prev=md
 u=x.merge(pd.DataFrame(keep,columns=['section','md']),on=['section','md'])
 assert u.groupby(['model','L']).size().eq(len(keep)).all()
 for (m,L,w),g in u.groupby(['model','L','well']):
  rows.append([direction,L,m,w,len(g),g.en.mean(),g.strike.mean()])
z=pd.DataFrame(rows,columns='direction L model well n en strike'.split())
z.to_csv(v/'disjoint.csv',index=False)
print(z[(z.L==150)&z.model.isin(['M3','M4'])])
print(np.sqrt(z[z.model.isin(['M3','M4'])].groupby(['direction','L','model'])[['en','strike']].mean()).round(4))
