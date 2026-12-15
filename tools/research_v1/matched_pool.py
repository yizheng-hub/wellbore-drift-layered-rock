from synthetic import *
gen=pool()
rng=np.random.default_rng(777)
ops=list(dict.fromkeys(op for law in gen for op in law))
X=design(ops)
pairs=[p for p in itertools.combinations(range(len(ops)),2) if np.linalg.matrix_rank(X[:,p])==2]
singles=[(j,) for j in range(len(ops))]
n=sum(len(l)==1 for l in gen)
sets=[[()]+[tuple(ops.index(x) for x in l) for l in gen]]
for i in range(40):
 sets.append([()]+[singles[j] for j in rng.choice(len(singles),n,False)]+[pairs[j] for j in rng.choice(len(pairs),len(gen)-n,False)])
y=np.stack([design([op for op,c in ts])@np.array([c for op,c in ts]) if ts else np.zeros(len(X)) for ts in truth.values()],axis=1)
wf=np.repeat([e['well'] for e in a.edges],3)
rows=[]
for fold,w in enumerate(W):
 tr=wf!=w;te=~tr
 ref=np.sqrt(np.mean(y[tr]**2,axis=0));ref[0]=ref[2]
 Y=np.tile(y[tr],(1,30))
 Y+=rng.normal(size=Y.shape)*.25*np.tile(ref,30)
 for i,idx in enumerate(sets):
  C=fitbest(X[tr],Y,idx)
  err=np.linalg.norm(X[te]@C-np.tile(y[te],(1,30)),axis=0).reshape(30,-1)
  ok=err<.05*np.linalg.norm(y[te],axis=0)
  ok[:,0]=~np.any(C[:,::len(truth)],axis=0)
  for j,case in enumerate(truth):rows.append([fold,i,case,ok[:,j].mean()])
d=pd.DataFrame(rows,columns='fold set_id case recovery'.split())
d.to_csv(out/'matched_pool.csv',index=False)
print(len(ops),n);print(d.groupby([d.set_id==0,'case']).recovery.mean().unstack(0))
