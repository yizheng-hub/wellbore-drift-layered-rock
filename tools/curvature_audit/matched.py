"""Secondary diagnostics, with all nine fixed structures scored before analysis."""
from pathlib import Path
import pandas as pd,numpy as np,json
from panel import A
out=[]
for folder in [A,A/'replication']:
 d=pd.read_csv(folder/'search_details.csv')
 d=d[d.k==3].copy()
 d['signature']=d.menu.map(lambda x:tuple(sorted(c[:-1] for c in x.split())))
 null=d[d.method=='uniform']
 assert len(null)==84
 d['matched']=d.signature.map(null.groupby('signature').rmse_m.mean())
 for name,x in d.groupby('method'):
  out.append(dict(panel=folder.name,method=name,avg=x.rmse_m.mean(),equally_structured=x.matched.mean(),sd=x.rmse_m.std(),win_vs_original=(x.rmse_m<3.52512305-1e-5).sum(),n=len(x),orders_with_NS=x.menu.str.contains('NS').sum()))
print(pd.DataFrame(out).round(4).to_string(index=False));pd.DataFrame(out).to_csv(A/'matched.csv',index=False)
