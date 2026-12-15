from synthetic import *
from sklearn.linear_model import ElasticNet
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
root=Path('output/research_v1')
gen=pool()
phys=[(x,'c'+x,*f) for x in 'nsv' for f in [[],['w'],['sqrtw'],['satw'],['r','w'],['sinD','w']]]
ll=list(dict.fromkeys(op for law in gen for op in law))
ops=list(dict.fromkeys(phys+ll))
X=design(ops)
_,Y,wt=a.two.design(a.edges,a.sections,set(W),'length')
g=np.repeat([e['well'] for e in a.edges],3)
scale=np.repeat(np.sqrt(wt*4),3)
X*=scale[:,None];Y=Y.ravel()*scale
@functools.lru_cache(None)
def estimate(method,law,param,tr):
 idx=[ops.index(op) for op in law]
 mask=np.isin(g,tr)
 A=X[mask][:,idx];y=Y[mask]
 norm=np.linalg.norm(A,axis=0)
 B=A/norm
 if method=='EN':
  alpha=param*np.max(np.abs(B.T@y))/(len(y)*.8)
  reg=ElasticNet(alpha=alpha,l1_ratio=.8,fit_intercept=False,max_iter=50000,tol=1e-6).fit(B,y)
  b=reg.coef_/norm
 else:
  keep=np.arange(len(idx))
  if method=='ST':
   while len(keep):
    Z=B[:,keep]
    c=np.linalg.solve(Z.T@Z+.001*np.eye(len(keep)),Z.T@y)
    active=np.abs(c)>param*np.linalg.norm(y)
    if active.all():break
    keep=keep[active]
  b=np.zeros(len(idx))
  b[keep]=np.linalg.lstsq(A[:,keep],y,rcond=1e-10)[0]
 return b
@functools.lru_cache(None)
def evaluate_one(spec,tr,w):
 assert w not in tr
 method,law,param=spec
 start=time.perf_counter()
 b=estimate(*spec,tr)
 active=[op for op,c in zip(law,b) if c]
 mask=g==w
 curv=np.linalg.norm(X[mask][:,[ops.index(op) for op in law]]@b-Y[mask])
 err=[]
 for s in S.values():
  if s['well']!=w:continue
  vec=pred(active,b[b!=0],s) if active else np.asarray(s['initial_tangent'])[:2]*s['length_m']
  err.append(np.linalg.norm(vec-s['true_EN_m']))
 assert np.isfinite(err).all()
 return np.mean(err),np.mean(np.square(err)),curv**2,len(active),json.dumps(active),time.perf_counter()-start
def nested_run(name,specs):
 for i,w in enumerate(W):
  tr=tuple(z for z in W if z!=w)
  scores=[]
  for spec in specs:
   r=[evaluate_one(spec,tuple(z for z in tr if z!=v),v) for v in tr]
   scores.append((np.mean([q[0] for q in r]),sum(q[-1] for q in r)))
  pick=int(np.argmin([x[0] for x in scores]))
  val=evaluate_one(specs[pick],tr,w)
  yield [name,i,pick,len(specs),scores[pick][0],*val[:-1],val[-1]+sum(q[1] for q in scores)]
def main():
 cases={}
 for key,lib in [('phys',phys),('llm',ll)]:
  for method,grid in [('ST',[.01,.05,.1,.2,.4,.8]),('EN',[.01,.03,.1,.2,.4,.8])]:
   cases[key+method]=[(method,tuple(lib),p) for p in grid]
 rng=np.random.default_rng(5512)
 terms=[(x,) for x in phys]+list(itertools.combinations(phys,2))
 picked=[terms[j] for j in rng.choice(18,14,False)]+[terms[j] for j in rng.choice(np.arange(18,len(terms)),22,False)]
 for name,ls in [('zero',[()]),('fixed',[library()[1]]),('hand',library()[:3]),('generated',gen),('random',picked)]:
  cases[name]=[('LS',l,None) for l in ls]
 rows=[]
 for name,specs in cases.items():
  rows.extend(nested_run(name,specs))
  df=pd.DataFrame(rows,columns='method fold choice budget inner mae mse curvature_mse terms law seconds'.split())
  df.to_csv(root/'field_search.csv',index=False)
  last=df.iloc[-4:]
  print(name, np.sqrt(last.mse.mean()),np.sqrt(last.curvature_mse.mean()),last.terms.mean(),flush=True)
  if name=='fixed':assert abs(np.sqrt(last.mse.mean())-3.165869)<1e-6
if __name__=='__main__':main()
