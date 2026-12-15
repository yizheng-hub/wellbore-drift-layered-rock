from nested import *
from blind import ask
from concurrent.futures import ThreadPoolExecutor
model='gemini-2.5-flash'
seed=dict(policies())['physics_'+model][:3]
prompts={f'order{i}':physical.replace('n (bedding normal pointing down), v (vertical down), s (horizontal strike, either sign), d (in-plane down dip), h (horizontal down dip)',desc) for i,desc in enumerate([
'h (horizontal down dip), d (in-plane down dip), s (horizontal strike, either sign), v (vertical down), n (bedding normal pointing down)',
's (horizontal strike, either sign), h (horizontal down dip), n (bedding normal pointing down), v (vertical down), d (in-plane down dip)',
'v (vertical down), n (bedding normal pointing down), d (in-plane down dip), s (horizontal strike, either sign), h (horizontal down dip)'])}
def rank(w):
 tr=tuple(v for v in W if v!=w)
 return ''.join(str(i+1) for i in np.argsort([inner(l,tr)[0] for l in seed]))
order=[rank(w) for w in W]
for key in ['none',*sorted(set(order))]:
 extra='No performance feedback.' if key=='none' else 'Training-only ranking, best first (indices start at 1): '+','.join(key)
 prompts[key]=physical+' Propose five NEW laws distinct from these earlier proposals: '+json.dumps(seed)+'. '+extra
def generate(item):
 key,p=item
 r=ask(model,p)
 print(key,r.get('status'),round(r['seconds'],2),flush=True)
 return key,r
if __name__=='__main__':
 with ThreadPoolExecutor(2) as pool:records=dict(pool.map(generate,prompts.items()))
 results=[];calls=[]
 for key,rec in records.items():
  valid=[]
  try:raw=json.loads((rec.get('content') or '').strip().removeprefix('```json').removesuffix('```'))['laws']
  except (KeyError,ValueError):raw=[]
  for law in raw:
   try:l=canon(law)
   except (AssertionError,KeyError,IndexError,TypeError):continue
   if l not in valid and (key.startswith('order') or l not in seed):valid.append(l)
  calls.append([key,rec['seconds'],(rec.get('usage') or {}).get('total_tokens'),len(raw),len(valid),json.dumps(valid)])
  if len(valid)<3:continue
  for i,w in enumerate(W):
   if not key.startswith('order') and key not in ['none',order[i]]:continue
   ls=valid[:3] if key.startswith('order') else seed+valid[:3]
   try:idx,sq,t=select(ls,w)
   except (AssertionError,np.linalg.LinAlgError):continue
   results.append([key if key in ['none'] or key.startswith('order') else 'feedback',key,i,len(ls),idx+1,sq,t,json.dumps(ls[idx])])
 pd.DataFrame(calls,columns='key seconds tokens raw valid candidates'.split()).to_csv(out/'repeat_calls.csv',index=False)
 d=pd.DataFrame(results,columns='method key fold k pick mse seconds law'.split())
 d.to_csv(out/'repeat_scores.csv',index=False)
 print(d.groupby('method').mse.agg(['count',lambda x:np.sqrt(x.mean())]))
