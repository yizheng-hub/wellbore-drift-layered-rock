from nested import *
from eval_ops import prepare
from threadpoolctl import threadpool_limits
threadpool_limits(1)
def pool():
 gen=[l for _,ls in policies() for l in ls]
 for s in pd.read_csv(out/'repeat_calls.csv').iloc[:3].candidates:
  gen.extend(canon(l) for l in json.loads(s))
 return list(dict.fromkeys(gen))
N,Sx,V=[(x,'c'+x,'w') for x in 'nsv']
truth={'zero':[], 'N':[(N,.001)],'NS':[(N,.001),(Sx,-.009)],'NV':[(N,.001),(V,.004)],'sqrt':[(('n','cn','sqrtw'),.001)],'coupled':[(N,.001),(('s','cs','sinD','w'),-.06)],'rpm':[(('n','cn','r','w'),.001)],'outside':[(('n','cn','cn','cn','w'),.001),(('s','cs','r','satw'),-.007)]}
def design(ops):
 return np.stack([list(prepare(ops,e['interval_id'],e)(np.asarray(e['t']))) for e in a.edges]).transpose(0,2,1).reshape(-1,len(ops))
def stlsq(X,y):
 scale=np.linalg.norm(X,axis=0)
 A=X/scale
 candidates=[()]
 for tol in [.01,.05,.1,.2,.4,.8]:
  idx=np.arange(X.shape[1])
  while len(idx):
   B=A[:,idx]
   b=np.linalg.solve(B.T@B+.001*np.eye(len(idx)),B.T@y)
   keep=np.abs(b)>tol*np.linalg.norm(y)
   if keep.all():break
   idx=idx[keep]
  candidates.append(tuple(idx))
 return list(dict.fromkeys(candidates))
def fitbest(X,Y,sets):
 n,m=Y.shape
 best=np.full(m,np.inf);coef=np.zeros((X.shape[1],m))
 for idx in sets:
  A=X[:,idx]
  B=np.linalg.lstsq(A,Y,rcond=1e-10)[0]
  score=n*np.log(np.maximum(np.sum((Y-A@B)**2,axis=0),1e-30)/n)+len(idx)*np.log(n)
  sel=score<best
  coef[:,sel]=0
  coef[np.ix_(idx,sel)]=B[:,sel]
  best[sel]=score[sel]
 return coef
def run():
 gen=pool()
 ops=[(x,'c'+x,*f) for x in 'nsv' for f in [[],['w'],['sqrtw'],['satw'],['r','w'],['sinD','w']]]
 hand=library()
 rng=np.random.default_rng(231215)
 all_laws=[(x,) for x in ops]+list(itertools.combinations(ops,2))
 sets={'hand9':hand,'LLM':gen,'physical_full':all_laws}
 for i in range(10):sets[f'random{i}']=[all_laws[j] for j in rng.choice(len(all_laws),len(gen),replace=False)]
 X=design(ops)
 y=np.stack([design([op for op,c in ts])@np.array([c for op,c in ts]) if ts else np.zeros(len(X)) for ts in truth.values()],axis=1)
 wf=np.repeat([e['well'] for e in a.edges],3)
 rows=[]
 for fold,w in enumerate(W):
  tr=wf!=w;te=~tr
  ref=np.sqrt(np.mean(y[tr]**2,axis=0));ref[0]=ref[2]
  seeds=30
  Y=np.tile(y[tr],(1,3*seeds))
  sd=np.repeat([0.,.25,1.],seeds*len(truth))*np.tile(ref,3*seeds)
  Y+=rng.normal(size=Y.shape)*sd
  for method,laws in [*sets.items(),('STLSQ',[])]:
   lib=list(dict.fromkeys(op for law in laws for op in law)) if laws else ops
   A=design(lib) if laws else X
   ids=[()]+[tuple(lib.index(op) for op in law) for law in laws]
   if laws:C=fitbest(A[tr],Y,ids)
   else:C=np.hstack([fitbest(X[tr],z[:,None],stlsq(X[tr],z)) for z in Y.T])
   errors=np.linalg.norm(A[te]@C-np.tile(y[te],(1,3*seeds)),axis=0)
   for i,err in enumerate(errors):
    j=i%len(truth);case=list(truth)[j]
    chosen={lib[k] for k in np.flatnonzero(C[:,i])}
    rel=err/max(1e-15,np.linalg.norm(y[te,j]))
    exact=chosen=={op for op,c in truth[case]}
    rows.append([method,len(laws),fold,case,i//len(truth)%seeds,[0,.25,1][i//len(truth)//seeds],len(chosen),exact,rel<.05 if j else not chosen,rel if j else np.nan])
 d=pd.DataFrame(rows,columns='method size fold case seed noise terms exact recovered relative'.split())
 d.to_csv(out/'synthetic.csv',index=False)
 d['method']=d.method.str.replace(r'random\d+','random',regex=True)
 g=d.groupby(['method','case','noise'])[['exact','recovered','terms']].mean()
 g.to_csv(out/'synthetic_summary.csv')
 print(len(gen),len(d));print(g.recovered.unstack('method').loc[(slice(None),.25),:].round(3))
if __name__=='__main__':run()
