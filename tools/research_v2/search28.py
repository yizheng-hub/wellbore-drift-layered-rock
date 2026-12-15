from core import *
from acquire import models,prompt,mapping,cache
from nested import canon,library
import time,json
truth=library()[1]
def convert(raw,i):
 m=mapping(i);trans={'a':'w','b':'r','sqrta':'sqrtw','sata':'satw','invb':'invr',**{'c'+k:'c'+v for k,v in m.items()},**{k:k for k in ('sinD','cosD','sinI')}}
 return canon([[m[x],*[trans[t] for t in f]] for x,*f in raw])
def kind(law):
 return law==truth,len(law)==2 and all(op in [('n','cn','w'),('s','cs','w'),('d','cd','w')] for op in law) and law[0]!=law[1]
def terms(law,j,beta):
 r=sec[j];axes,sd,cd=geometry(r)
 ops=np.zeros((len(profiles[j]),len(law),18))
 for p,row in enumerate(r['profiles']):
  w=row['wob']/100;b=row['rpm']/100
  c=dict(w=w,r=b,sqrtw=np.sqrt(w),invr=1/b,satw=w/(1+w),sinD=sd,cosD=cd)
  for k,(u,*fs) in enumerate(law):
   a=ops[p,k];a[:3]=axes[u];a[3]=beta[k]*math.prod(c[f] for f in fs if f in c);a[4]=fs.count('sinI')
   vs=[axes[f[1]] for f in fs if f.startswith('c') and f!='cosD']
   a[5]=len(vs)
   for i,x in enumerate(vs):a[6+3*i:9+3*i]=x
 return ops
@functools.lru_cache(None)
def design(law):
 return np.stack([list(prepare(law,e['interval_id'],e)(np.asarray(e['t']))) for e in a.edges]).transpose(0,2,1)
def score(law,tr,w):
 assert w not in tr
 _,y,q,ii=train(tr);X=design(law)[ii]
 if np.linalg.matrix_rank(X.reshape(-1,len(law)))<len(law):return np.inf,np.inf
 b=ls(X,y,q)
 v=[np.linalg.norm(path(T[j],profiles[j][:,0].copy(),terms(law,j,b))-Y[j]) for j in index([w])]
 return np.mean(v),np.mean(np.square(v))
def inner(law,tr):return np.mean([score(law,omit(tr,w),w)[0] for w in tr])
base={w:inner(truth,omit(folds,w)) for w in folds}
assert abs(np.sqrt(np.mean([score(truth,omit(folds,w),w)[1] for w in folds]))-3.165869)<1e-6
singles=[(x,'c'+x,*f) for x in 'nsv' for f in [[],['w'],['sqrtw'],['satw'],['r','w'],['sinD','w']]]
space=[canon([x]) for x in singles]+[canon(x) for x in itertools.combinations(singles,2)]
jobs={(models[k],prompt(i,l)):(i,l,k) for i,l,k in itertools.product(range(5),range(4),range(3))}
records={}
for file in cache.glob('*.json'):
 d=json.loads(file.read_text(encoding='utf8'));spec=d['spec']
 records[jobs[spec['model'],spec['messages'][0]['content']]]=d
assert len(records)==48
for i,k in itertools.product(range(4),range(3)):records[i,0,k]=records[4,0,k]
rows=[];slots=[]
for i,l,k in itertools.product(range(5),range(7),range(3)):
 if l==4 and (k or i):continue
 name=models[k] if l<4 else ['manual','random','mutation'][l-4]
 d=records.get((i,l,k),{})
 raw=[]
 if l<4:
  try:raw=json.loads(d['content'].strip().removeprefix('```json').removesuffix('```'))['laws']
  except (ValueError,KeyError,TypeError):pass
 for w in folds:
  tr=omit(folds,w)
  rng=np.random.default_rng(701+3*i+k);menu=list(rng.permutation(len(space))[:5])
  start=time.perf_counter();valid={};best=np.inf;pick=0;hit=0
  for j in range(5):
   law=None
   try:
    if l<4:law=convert(raw[j],i)
    elif l==4:law=library()[j]
    elif l==5 or j<3:law=space[menu[j]]
    else:
     parent=min(valid,key=valid.get)
     candidates=[x for x in space if x not in valid and set(parent)&set(x)]
     law=candidates[rng.integers(len(candidates))]
   except (IndexError,TypeError,ValueError,KeyError,AssertionError):pass
   val=inner(law,tr) if law and law not in valid else np.inf
   exact,eq=kind(law) if law else (False,False)
   if np.isfinite(val):
    valid[law]=val
    if val<best:best=val;pick=j+1;chosen=law
    if not hit and val<=base[w]+1e-9:hit=j+1
   slots.append([i,l,name,k,w,j+1,json.dumps(law),np.isfinite(val),exact,eq,val,base[w]])
  sq=score(chosen,tr,w)[1] if pick else np.nan
  rows.append([i,l,name,k,w,len(valid),hit,pick,sq,time.perf_counter()-start,d.get('seconds',0),d.get('usage',{}).get('total_tokens',0),d.get('status')])
r=pd.DataFrame(rows,columns='order level model seed fold valid hit pick sq compute api tokens status'.split())
s=pd.DataFrame(slots,columns='order level model seed fold rank law valid exact equiv inner target'.split())
s.to_csv(root/'slots28.csv',index=False);r.to_csv(root/'search28.csv',index=False)
print(s.groupby('level')[['valid','exact','equiv']].mean())
print(r.assign(hit=r.hit>0).groupby('level')[['hit','valid','sq']].mean())
