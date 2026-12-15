from repair import *
from collections import Counter
import pandas as pd,numpy as np
import sys
sys.path.insert(0,'src')
from drift.displacement import GRAMMAR
scores=json.loads(Path('output/knowledge_discovery/research_20261201/directional_memory/internal/all_layer_one_proposal_exact_controls.json').read_text(encoding='utf-8-sig'))['whole_well']['scores']
short,high,rep=collect()
assert len(short)==len(high)==96
rows=[]
for m in models:
 for o,l in itertools.product(range(8),range(4)):
  q,labels=question(o,l);k=(m,q)
  for cap,r in [(180,short[k]),(1024,high[k]),(4096,rep.get(k,high[k]))]:
   i=labels.get(parse(r),-1)
   rows.append([cap,m,o,l,i,i>=0,i>=0 and i%2==0,i==0,*(scores[GRAMMAR[i]] if i>=0 else [np.nan]*2)])
z=pd.DataFrame(rows,columns='cap model order level index valid dip exact rmse angle'.split())
z.to_csv(root/'disp_summary.csv',index=False)
print(z.groupby(['cap','level']).agg(dict(valid='sum',dip='sum',exact='sum',rmse='mean',angle='mean')))
print(z[z.cap==4096].groupby(['model','level']).dip.sum())
calls=[]
for tag in ['calls','rankcalls','disp','disp1024','repair']:
 for f in (root/tag).glob('*.json'):
  r=json.loads(f.read_text(encoding='utf8'))
  calls.append([tag,f.stem,r['status'],r.get('finish'),r['seconds'],r['usage']['total_tokens']])
c=pd.DataFrame(calls,columns='panel id status finish seconds tokens'.split());c.to_csv(root/'usage.csv',index=False);print(len(c),c.tokens.sum())
