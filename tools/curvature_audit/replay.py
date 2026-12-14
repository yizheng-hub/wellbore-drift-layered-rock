"""Offline reproduction and integrity checks. Never invokes live collection."""
from pathlib import Path
import hashlib,json,sys,subprocess
import pandas as pd
import numpy as np
from panel import A
for folder in (A,A/'replication'):
 sha=hashlib.sha256((folder/'protocol.json').read_bytes()).hexdigest()
 assert sha==(folder/'protocol.sha256').read_text()
 spec=json.loads((folder/'protocol.json').read_text())
 assert sorted(np.array(spec['orders']).T[0])==sorted(spec['orders'][0])
 for m in spec['models']:
  files=sorted(folder.glob(m+'_*.json'))
  assert len(files)==(2 if m=='qwen3-max' else 9)
  for j,f in enumerate(files):
   x=json.loads(f.read_text());assert x['model']==m and x['order']==j and x['protocol']==sha
   if x['ranking']:
    a=x['attempts'][-1];s=a['reply']
    assert hashlib.sha256(s.encode()).hexdigest()==a['response_sha']
    assert x['ranking']==[spec['orders'][j][int(k)-1] for k in s if k.isdigit()]
for script in ['score.py','score.py --replication','robust.py','wob_transfer.py','matched.py']:
 subprocess.run([sys.executable,str(Path(__file__).parent/script.split()[0]),*script.split()[1:]],cwd=A,check=True,stdout=subprocess.DEVNULL)
for folder in [A,A/'replication']:
 d=pd.read_csv(folder/'search_details.csv')
 for k,n in [(1,9),(3,84),(5,126)]:
  x=d[(d.method=='uniform')&(d.k==k)]
  assert len(x)==n and np.isclose(x.eq10.mean(),k/9)
 assert d.angles.eq(19).all()
 assert np.allclose(d.rmse_m,np.sqrt((d[['W01','W02','W06','W51']]**2).mean(axis=1)))
 z=pd.read_csv(folder/'outer_predictions.csv')
 assert len(z)==171
orig=pd.read_csv(A.parent/'four_well_supplementary_experiments_20261101/自然段直接验证逐段预测_脱敏.csv')
for label,method in zip(['N1','NS1','NV1'],['eta_natural','normal_strike_natural','normal_vertical_natural']):
 for w in z.well.unique():
  v=orig[(orig.well_code==w)&(orig.model==method)]
  assert np.allclose(sorted(z[(z.well==w)&(z.structure==label)].vector_error_m),sorted(v.vector_error_m),atol=2e-5)
assert (pd.read_csv(A/'refit.csv').gain_pct>0).all()
print('Passed: rankings, budgets, angular coverage, equal-well scores, 57 original predictions, four reduced refits.')

