from pathlib import Path
import json,pandas as pd,numpy as np
from blind import prompt,out
from physical import physical
from repeat import prompts
q=pd.read_csv(out/'nested.csv')
rows=[]
timing={}
for f in out.glob('*.json'):
 d=json.loads(f.read_text(encoding='utf8'))
 if d.get('status')!=200: continue
 s=d['spec']
 key=s['messages'][0]['content']
 name=('blind_' if key==prompt else 'physics_')+s['model'] if key in [prompt,physical] else next(k for k,p in prompts.items() if p==key)
 timing[name]=(d['seconds'],d['usage']['total_tokens'])
def summary(x,k):
 for m,t in x.groupby('method'):
  assert len(t)==4
  rows.append([m,k,np.sqrt(t.mse.mean()),t.seconds.sum(),*timing.get(m,(0,0))])
for k in [1,3]:summary(q[q.k==k],k)
x=pd.read_csv(out/'repeat_scores.csv')
summary(x[x.k==3],3)
z=pd.DataFrame(rows,columns='method k rmse numeric_seconds api_seconds tokens'.split())
z['sequential_seconds']=z.numeric_seconds+z.api_seconds
z.to_csv(out/'timing.csv',index=False)
z=z[z.k==3]
r=z[z.method.str.startswith('uniform')];m=z[z.method.str.startswith('order')|(z.method=='physics_gemini-2.5-flash')]
print(m.round(3).to_string(index=False))
print('mean',m.mean(numeric_only=True),'count below mechanics',sum(m.rmse<z[z.method=='mechanics'].rmse.iloc[0]),'random fraction lower',np.mean(r.rmse.values[:,None]<m.rmse.values))
