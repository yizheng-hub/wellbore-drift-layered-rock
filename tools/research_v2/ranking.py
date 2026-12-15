from rankcalls import *
import pandas as pd,numpy as np
scores=pd.read_csv('output/knowledge_discovery/eq10_audit_20261214/folds.csv')
def metric(top):
 if not top:return np.nan
 return np.sqrt(np.mean([g.loc[g.inner_m.idxmin(),'outer_rmse_m']**2 for w,g in scores[scores.candidate.isin(top)].groupby('held')]))
grid={question(o,l)[0]:(o,l,question(o,l)[1]) for o in range(9) for l in range(4)}
rows=[];cost=[]
for dir in [cache,blind.out]:
 for f in sorted(dir.glob('*.json')):
  d=json.loads(f.read_text(encoding='utf8'));m=d['spec']['model']
  cost.append([dir.name,m,d.get('status'),d['seconds'],(d.get('usage') or {}).get('total_tokens')])
  if dir==cache:continue
  o,l,labels=grid[d['spec']['messages'][0]['content']]
  try:
   seq=[labels[str(x)] for x in json.loads(d['content'].strip().removeprefix('```json').removesuffix('```'))['rank']]
   assert sorted(seq)==sorted(names)
  except (ValueError,KeyError,TypeError,AssertionError):seq=[]
  rows.append([m,l,o,' '.join(seq),len(seq)==9,'NS1' in seq[:3],'NS1' in seq[:1],any(x.startswith('NS') for x in seq[:3]),metric(seq[:3])])
z=pd.DataFrame(rows,columns='model level order rank complete top3 first family rmse'.split())
assert len(z)==108
z.to_csv(root/'ranking.csv',index=False)
c=pd.DataFrame(cost,columns='task model status latency tokens'.split())
c.to_csv(root/'cost.csv',index=False)
print(c.groupby('task').agg({'tokens':'sum','latency':'sum'}))
print(z.groupby(['model','level']).agg({'complete':'sum','top3':'sum','first':'sum','family':'sum','rmse':'mean'}))
print(z.groupby('level')[['complete','top3','first','family','rmse']].mean())
print('controls',metric(names[:3]),np.mean([metric(x) for x in itertools.combinations(names,3)]))
