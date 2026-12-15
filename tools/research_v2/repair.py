from disp_full import *
import re
def parse(r):
 s=r.get('content') or ''
 q=re.findall(r'\{\s*"choice"\s*:\s*"?([1-8])"?\s*\}',s)
 return q[0] if len(q)==1 else None
def collect():
 batches=[]
 for tag in ['disp','disp1024','repair']:
  records={}
  for f in (root/tag).glob('*.json'):
   d=json.loads(f.read_text(encoding='utf8'));s=d['spec']
   records[s['model'],s['messages'][0]['content']]=d
  batches.append(records)
 return batches
def jobs():
 _,high,rep=collect()
 for m,q in high:
  if not parse(high[m,q]) and (m,q) not in rep:yield m,q
def send(pair):
 m,q=pair
 r=blind.ask(m,q,4096)
 print(r.get('status'),r.get('finish'),bool(parse(r)),flush=True)
if __name__=='__main__':
 blind.out=root/'repair';blind.out.mkdir(exist_ok=True)
 with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(send,list(jobs())))
