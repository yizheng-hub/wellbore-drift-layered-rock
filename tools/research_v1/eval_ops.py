from pathlib import Path
import sys,json,math,time
import pandas as pd,numpy as np
from blind import out,prompt
sys.path.insert(0,'src')
import paper2_persistence_audit as a
S={s['interval_id']:s for s in a.sections}
W=sorted(a.m.WELLS)
def geometry(s):
 p=math.radians(s['down_dip_azimuth_deg']);D=math.radians(s['dip_deg'])
 h=np.array([math.sin(p),math.cos(p),0]);v=np.array([0,0,1])
 return dict(h=h,v=v,n=np.array(s['normal']),s=a.two.strike(s['down_dip_azimuth_deg']),d=h*math.cos(D)+v*math.sin(D)),math.sin(D),math.cos(D)
G={k:geometry(s) for k,s in S.items()}
def prepare(law,k,r):
 V,sd,cd=G[k]
 w=r['wob']/100;rpm=r['rpm']/100
 const=dict(sinD=sd,cosD=cd,w=w,sqrtw=math.sqrt(w),satw=w/(1+w),r=rpm,invr=1/rpm)
 ops=[]
 for axis,*f in law:
  assert len(f)<=4 and (f.count('cs')+(axis=='s'))%2==0
  c=math.prod(const[x] for x in f if x in const)
  vs=[V[x[1]] for x in f if x not in const and x in ('cn','cs','cd','cv','ch')]
  assert len(vs)+f.count('sinI')+sum(x in const for x in f)==len(f)
  ops.append((V[axis],c,vs,f.count('sinI')))
 def fields(t):
  for u,c,vs,p in ops:
   yield (u-(u@t)*t)*(c*math.prod(v@t for v in vs)*math.hypot(*t[:2])**p)
 return fields
def fit(law,tr):
 X,Y,wt=a.two.design(a.edges,a.sections,set(tr),'length')
 B=np.array([list(prepare(law,e['interval_id'],e)(np.array(e['t']))) for e in a.edges if e['well'] in tr]).transpose(0,2,1)
 q=np.sqrt(wt)[:,None]
 b,_,rank,_=np.linalg.lstsq((B*q[:,:,None]).reshape(-1,len(law)),(Y*q).ravel(),rcond=None)
 assert rank==len(law)
 return b
def unit(t):return t/np.linalg.norm(t)
def pred(law,b,s):
 t=np.array(s['initial_tangent']);x=np.zeros(3)
 for r in s['profiles']:
  op=prepare(law,s['interval_id'],r)
  def rhs(t):return sum(z*u for z,u in zip(b,op(t)))
  L=r['hi']-r['lo'];n=max(1,math.ceil(L/1.25));h=L/n
  for _ in range(n):
   k=rhs(t);u=unit(t+h*k/2);l=rhs(u);v=unit(t+h*l/2);m=rhs(v);z=unit(t+h*m)
   x+=h*(t+2*u+2*v+z)/6
   t=unit(t+h*(k+2*l+2*m+rhs(z))/6)
 return x[:2]
def score(law):
 assert 1<=len(law)<=2
 vals=[]
 for w in W:
  b=fit(law,set(W)-{w})
  vals.append(np.mean([np.linalg.norm(pred(law,b,s)-s['true_EN_m'])**2 for s in S.values() if s['well']==w]))
 return np.sqrt(np.mean(vals))
if __name__=='__main__':
 assert abs(score([['n','w','cn'],['s','w','cs']])-3.165869)<1e-6
 rows=[]
 for p in sorted(out.glob('*.json')):
  r=json.loads(p.read_text())
  if not r.get('content') or r['spec']['messages'][0]['content']!=prompt:continue
  raw=r['content'].strip().removeprefix('```json').removesuffix('```')
  try:laws=json.loads(raw)['laws']
  except (ValueError,KeyError):continue
  for i,law in enumerate(laws,1):
   repair=isinstance(law[0],str)
   if repair:law=[law]
   start=time.monotonic()
   try:val=score(law)
   except (KeyError,AssertionError,TypeError):val=np.nan
   rows.append([r['spec']['model'],i,repair,json.dumps(law),val,time.monotonic()-start])
 d=pd.DataFrame(rows,columns='model rank repair law rmse seconds'.split());d.to_csv(out/'pilot.csv',index=False)
 print(d.groupby('model').rmse.agg(['count','mean','min']))
