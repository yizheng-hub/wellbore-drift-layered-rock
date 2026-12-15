import json,time,itertools,functools
from eval_ops import W,S,out,fit,pred,np,pd,a
from physical import physical
from blind import prompt
def canon(law):
 if isinstance(law[0],str):law=[law]
 assert 1<=len(law)<=2
 for ax,*fs in law:
  assert ax in ['n','s','d','h','v'] and len(fs)<=4
  assert set(fs)<=set('cn cv cs cd ch w satw sqrtw r invr sinI sinD cosD'.split())
  assert (fs.count('cs')+(ax=='s'))%2==0
 return tuple(sorted((ax,*sorted(fs)) for ax,*fs in law))
@functools.lru_cache(None)
def test(law,tr,te):
 assert te not in tr
 start=time.perf_counter()
 b=fit(law,tr)
 errors=np.array([np.linalg.norm(pred(law,b,s)-s['true_EN_m']) for s in S.values() if s['well']==te])
 assert np.isfinite(errors).all()
 return errors.mean(),(errors**2).mean(),time.perf_counter()-start
def inner(law,tr):
 result=[test(law,tuple(v for v in tr if v!=i),i) for i in tr]
 return np.mean([x[0] for x in result]),sum(x[2] for x in result)
def policies():
 for f in sorted(out.glob('*.json')):
  r=json.loads(f.read_text())
  p=r['spec']['messages'][0]['content']
  if p not in [prompt,physical]:continue
  name=('physics_' if p==physical else 'blind_')+r['spec']['model']
  if not r.get('content'):continue
  try:laws=json.loads(r['content'].strip().removeprefix('```json').removesuffix('```'))['laws']
  except (ValueError,KeyError):continue
  ls=[]
  for law in laws:
   try:l=canon(law)
   except (AssertionError,ValueError,IndexError,TypeError):continue
   if l not in ls:ls.append(l)
  print(name,len(ls),ls[:1])
  if ls:yield name,ls
def library():
 return [canon([['n','cn',*f]]+([[axis,'c'+axis,*f]] if axis else [])) for f in [['w'],[],['sqrtw']] for axis in ['', 's','v']]
def select(ls,w):
 tr=tuple(i for i in W if i!=w)
 if len(ls)>1:
  res=[inner(l,tr) for l in ls]
  ix=int(np.argmin([x[0] for x in res]));seconds=sum(x[1] for x in res)
 else:ix=0;seconds=0
 _,sq,t=test(ls[ix],tr,w)
 return ix,sq,seconds+t
def evaluate(name,ls):
 for i,w in enumerate(W):
  ix,sq,t=select(ls,w)
  yield [name,len(ls),a.CORE_MAP[next(s['well_code'] for s in S.values() if s['well']==w)],ix+1,json.dumps(ls[ix]),sq,t]
if __name__=='__main__':
 rows=[]
 for name,ls in [*policies(),('mechanics',library()[:3])]:
  for k in [1,3]:
   if len(ls)>=k:rows.extend(evaluate(name,ls[:k]))
 for k in [1,3]:
  for i,ls in enumerate(itertools.combinations(library(),k)):rows.extend(evaluate(f'uniform{i}',ls))
 d=pd.DataFrame(rows,columns='method k test pick law mse seconds'.split())
 d.to_csv(out/'nested.csv',index=False)
 z=d.groupby(['method','k']).agg(rmse=('mse',lambda x:np.sqrt(x.mean())),seconds=('seconds','sum')).reset_index()
 z.loc[z.method.str.startswith('uniform'),'method']='uniform'
 print(z.groupby(['method','k']).mean().round(4))
