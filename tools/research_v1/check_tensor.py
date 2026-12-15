from nested import *
laws=dict(original=library()[1],equivalent=canon([['d','w','cd'],['s','cs','w']]),gemini=canon([['d','w','cd','cn'],['s','cs','w']]),even=canon([['d','w','cd','cn','cn'],['s','cs','w']]))
rows=[]
for name,law in laws.items():
 b=fit(law,W)
 for w in W:
  tr=tuple(i for i in W if i!=w)
  rows.append([name,a.CORE_MAP[next(s['well_code'] for s in S.values() if s['well']==w)],*b,test(law,tr,w)[1]])
z=pd.DataFrame(rows,columns='law well b1 b2 mse'.split())
z.to_csv(out/'equivalence.csv',index=False)
print(np.sqrt(z.groupby('law').mse.mean()))
print(z.groupby('law')[['b1','b2']].first())
np.testing.assert_allclose(z.mse[:4],z.mse[4:8],atol=1e-10)
print(np.quantile([np.dot(e['normal'],e['t']) for e in a.edges],[0,.5,1]))
