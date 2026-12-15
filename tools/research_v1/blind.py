"""Blinded operator pilot. Only public physical definitions are transmitted."""
import os,time,requests,json,hashlib
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
out=Path('output/research_v1')/'blind'
out.mkdir(exist_ok=True)
models=['deepseek-chat','gpt-5.4-mini','gemini-3.8-flash','qwen3-max']
prompt="""Discover a compact vector law for d(t)/d(measured depth) during rotary near-vertical drilling in layered rock. t is the unit tangent. Unit vectors n (bedding normal pointing down), v (vertical down), s (horizontal strike, either sign), d (in-plane down dip), h (horizontal down dip). w=weight on bit/100 kN, r=rpm/100, positive. Predict bending with 1 or 2 separately fitted signed coefficients in inverse metres. Each operator has vector part perpendicular projection of one vector onto the plane normal to t. Design its scalar multiplier freely as a product of up to four factors with repetition. Allowed factors: w, sqrtw, satw=w/(1+w), r, invr=1/r, cn, cv, cs, cd, ch (dot of t with respective vector), sinD, cosD (D=bedding dip), sinI (I=inclination). Empty product is 1. Respect invariance to reversing s. No field scores available. Propose 5 distinct laws ranked for out-of-well prediction. Output only JSON object with key laws. Each law is a list of 1 or 2 operator arrays. Each operator array starts with vector name then zero to four factor names, all strings. No prose."""
def ask(model,prompt,limit=960):
 spec=dict(model=model,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=limit)
 key=hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:16]
 f=out/(model+'_'+key+'.json')
 if f.exists():return json.loads(f.read_text(encoding='utf8'))
 if os.getenv('PAPER2_ALLOW_NETWORK')!='1':
  raise RuntimeError('Cache miss. Live calls require explicit consent.')
 u=os.environ['PAPER2_LLM_BASE_URL'].rstrip('/').removesuffix('/v1')
 if u!='https://api.zhizengzeng.com':raise ValueError('Unexpected host')
 t=time.monotonic()
 rec=dict(spec=spec)
 try:
  res=requests.post(u+'/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['PAPER2_LLM_API_KEY']},json=spec,timeout=90,allow_redirects=False)
  rec['status']=res.status_code
  if res.ok:
   data=res.json()
   rec.update(reported=data.get('model'),usage=data.get('usage'),content=data['choices'][0]['message']['content'],finish=data['choices'][0]['finish_reason'])
 except Exception as e:rec['error']=type(e).__name__
 rec['seconds']=time.monotonic()-t
 f.write_text(json.dumps(rec,indent=2),encoding='utf8')
 return rec
if __name__=='__main__':
 for m in models:
  rec=ask(m,prompt)
  print(m,rec.get('status'),rec.get('finish'),round(rec['seconds'],2),(rec.get('usage') or {}).get('total_tokens'),flush=True)
