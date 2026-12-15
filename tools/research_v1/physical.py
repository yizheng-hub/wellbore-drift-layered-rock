from blind import ask,prompt
models=['deepseek-chat','gpt-5.4-mini','gemini-2.5-flash']
physical=prompt+""" Think in terms of a symmetric direction-dependent drillability tensor acting on the tangent, removing its parallel component. Isotropic components cannot cause bending. Avoid redundant terms, prefer low-degree expressions and smooth limiting behaviour. Include both axially symmetric and orthotropic hypotheses. Each axis reversal must preserve predicted bending. A law is an ARRAY OF ARRAYS even for one term. Use exactly five laws. No scores or prior solution are provided."""
if __name__=='__main__':
 for m in models:
  r=ask(m,physical)
  print(m,r.get('status'),r.get('finish'),round(r['seconds'],2),(r.get('usage') or {}).get('total_tokens'),flush=True)
