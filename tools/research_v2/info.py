from transfer import *
sys.path.insert(0,'tools')
from paper2_eqgpt_gao_residual_20261203 import read,BASE,PHYSICS,sections_and_edges,PATHS
phys=read(PHYSICS);_,_,loads=sections_and_edges()
rows=[]
for region,d in phys['natural'].items():
 for stage in ['design','design_earlier']:
  for uid,info in d[stage]['inputs'].items():
   j=list(S).index(uid);s=sec[j]
   tr=tuple(i for i,w in enumerate(W) if w in info['train'])
   assert group[j] not in tr
   length=info['planned_length_m'];donors=[list(S).index(x['interval']) for x in info['individual_donors']]
   if not donors or not length:continue
   assert set(group[donors]).issubset(tr)
   m=a.forecast(set(info['train']),a.sections,a.edges)
   seq=a.nodes[s['source_file'],s['sheet']];pre=max(p['MD'] for p in seq if p['valid'] and p['MD']<=s['start_MD_m'])
   t=a.legacy.interpolate_node(seq,pre)['t']
   for step in range(6):
    A={}
    for k in donors:
     z=sec[k] if step<2 else s
     p=[dict(lo=0.,hi=length if step<3 else L[j],wob=loads[sec[k]['interval_id']])] if step<4 else s['profiles']
     init=T[j] if step==5 else t if step else np.array([0.,0.,1.])
     v=a.two.predict(dict(z,profiles=p,initial_tangent=init),m)
     A.setdefault(group[k],[]).append(v)
    v=np.mean([np.mean(r,0) for r in A.values()],0)
    err=np.linalg.norm(v-Y[j]);angle=np.degrees(np.arctan2(abs(v[0]*Y[j,1]-v[1]*Y[j,0]),v@Y[j])) if min(np.linalg.norm(v),np.linalg.norm(Y[j]))>=.01 else np.nan
    rows.append([region,stage,ids[j],code[j],step,err**2,angle,err<=.005*L[j] and angle<=15])
d=pd.DataFrame(rows,columns='split stage section well step sq angle joint'.split());d.to_csv(root/'information.csv',index=False)
print(np.sqrt(d.groupby(['split','stage','step']).sq.mean().unstack()).round(3).to_string())
print(d.groupby(['split','stage']).size()/6)
from paper2_eqgpt_gao_residual_20261203 import OUT
z=read(OUT/'eqgpt_gao_residual_20261203.json')['cases']['natural_whole_well/design']['rows']
print('max endpoint convention difference',max(np.linalg.norm(Y[list(S).index(t['interval'])]-[t['actual_E_m'],t['actual_N_m']]) for t in z))
