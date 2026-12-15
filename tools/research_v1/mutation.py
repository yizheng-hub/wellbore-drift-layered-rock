from field_search import *
terms=[(x,) for x in phys]+list(itertools.combinations(phys,2))
rows=[]
for i,w in enumerate(W):
 tr=tuple(x for x in W if x!=w)
 rng=np.random.default_rng(440+i);scores={}
 start=time.perf_counter()
 for generation in range(3):
  parents=sorted(scores,key=scores.get)[:4]
  for _ in range(12):
   if parents:
    parent=terms[parents[rng.integers(len(parents))]]
    pool=[j for j,l in enumerate(terms) if j not in scores and set(l)&set(parent)]
   else:pool=[]
   j=rng.choice(pool or [j for j in range(len(terms)) if j not in scores])
   spec=('LS',terms[j],None)
   scores[j]=np.mean([evaluate_one(spec,tuple(u for u in tr if u!=v),v)[0] for v in tr])
 assert len(scores)==36
 j=min(scores,key=scores.get)
 val=evaluate_one(('LS',terms[j],None),tr,w)
 rows.append([i,j,scores[j],*val[:-1],time.perf_counter()-start])
df=pd.DataFrame(rows,columns='fold choice inner mae mse curvature_mse terms law seconds'.split())
df.to_csv(root/'mutation.csv',index=False);print(np.sqrt(df.mse.mean()))
