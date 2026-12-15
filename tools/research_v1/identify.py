from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import sys,numpy as np,pandas as pd
sys.path.insert(0,'src')
import paper2_persistence_audit as a
out=Path('output/research_v1')
sec={s['interval_id']:s for s in a.sections}
def fit(train):
    edges=[e for e in a.edges if e['well'] in train]
    x,y,w=a.two.design(a.edges,a.sections,train,'length')
    down=[]
    for e in edges:
        t=np.asarray(e['t'])
        d=np.cross(e['normal'],a.two.strike(sec[e['interval_id']]['down_dip_azimuth_deg']))
        down.append((t@d)*(d-(t@d)*t)*e['wob']/100)
    z=np.dstack([x,np.array(down)])
    assert np.abs(z.sum(2)).max()<1e-12
    X=(z*np.sqrt(w[:,None,None])).reshape(-1,3)
    Y=(y*np.sqrt(w[:,None])).ravel()
    assert np.linalg.matrix_rank(X)==2
    U=X[:,:2]
    beta=np.linalg.lstsq(U,Y,rcond=None)[0]
    alt=np.linalg.lstsq(X[:,[0,2]],Y,rcond=None)[0]
    np.testing.assert_allclose(alt,[beta[0]-beta[1],-beta[1]],atol=1e-12)
    return [*beta,*alt,np.linalg.cond(U),np.linalg.cond(U/np.linalg.norm(U,axis=0)),np.linalg.svd(X,compute_uv=False)[-1]]
def code(w):return next(a.CORE_MAP[s['well_code']] for s in a.sections if s['well']==w)
rows=[];audit=[]
from itertools import combinations
for n in range(2,5):
 for tr in combinations(sorted(a.m.WELLS),n):
    rows.append(['+'.join(sorted(map(code,tr))),*fit(set(tr))])
df=pd.DataFrame(rows,columns='train normal strike equivalent_normal equivalent_dip cond standardized_cond null_sv'.split())
print(df.round(6).to_string(index=False));df.to_csv(out/'identifiability.csv',index=False)
for w in sorted(a.m.WELLS):
 train=a.m.WELLS-{w}
 models={k:a.m.fit(k,a.edges,a.sections,train) for k in ['normal_strike_natural','eta_natural','normal_vertical_natural']}
 for s in a.sections:
    if s['well']!=w:continue
    lo=s['start_MD_m']
    seq=a.nodes[s['source_file'],s['sheet']]
    pre=max((q['MD'] for q in seq if q['valid'] and q['MD']<=lo),default=None)
    if pre is None:continue
    t=a.legacy.interpolate_node(seq,pre)['t']
    for origin,init in [('V0',s['initial_tangent']),('previous',t)]:
     for k in ['tangent',*models]:
        est=s['length_m']*np.array(init[:2]) if k=='tangent' else a.m.natural_predict(dict(s,initial_tangent=init),models[k])
        audit.append([code(w),s['interval_id'].split(':')[-1],lo-pre,len(s['start_bracket_rows']),origin,k,np.linalg.norm(est-s['true_EN_m'])**2])
d=pd.DataFrame(audit,columns='well section lag brackets origin model squared'.split())
assert len(d)==19*8
d.to_csv(out/'entry_audit.csv',index=False)
print(d.groupby('section').lag.first().describe())
print(np.sqrt(d.groupby(['origin','model','well']).squared.mean().groupby(level=[0,1]).mean()))
