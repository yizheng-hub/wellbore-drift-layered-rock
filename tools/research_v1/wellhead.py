import sys,numpy as np,pandas as pd
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
sys.path[:0]=['tools','src']
from scipy.integrate import solve_ivp
import json
FROZEN=Path('output/knowledge_discovery/four_well_three_interval_restore_20261101')
VERTICAL=np.array([0.,0.,1.])
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def unit(x):return x/np.linalg.norm(x)
def integrate(profiles, tangent, model):
    """Integrate east/north increment and tangent over the supplied MD profiles."""
    state = np.r_[0., 0., tangent]
    for p in profiles:
        length = p['hi'] - p['lo']
        assert length > 0
        normal = p['normal']
        strike = None if normal is None else np.asarray(a.two.strike(p['phi']))
        wob_ratio = p['wob'] / 100.

        def rhs(_, y):
            t = unit(y[2:])
            if normal is None:
                dt = np.zeros(3)
            else:
                cn, cs = normal @ t, strike @ t
                if model['kind'] == 'gao_natural':
                    h = model['h']
                    gn = model['gain_per_m'] * wob_ratio * h * cn / (1 - h * cn**2)
                    gs = 0.
                else:
                    gn = model.get('eta_n_per_m', 0.) * wob_ratio * cn
                    gs = model.get('eta_s_per_m', 0.) * wob_ratio * cs
                dt = gn * (normal - cn * t) + gs * (strike - cs * t)
            cz = t[2]
            dt += model.get('eta_v_per_m', 0.) * cz * (VERTICAL - cz * t)
            return np.r_[t[:2], dt]

        solution = solve_ivp(rhs, (0., length), state, method='DOP853', rtol=1e-11, atol=1e-12)
        assert solution.success
        state = solution.y[:, -1]
        state[2:] = unit(state[2:])
    return state[:2], state[2:]
import paper2_persistence_audit as a
out=Path('output/research_v1')
i=FROZEN/'internal'
labels=load(i/'完整区间标签与原件依据.json')
rows=[]
for f in load(FROZEN/'训练内结构选择与系数_脱敏.json'):
 w=f['test_well_code'];m=f['coefficients']
 data=load(i/f'{w}_完整区间独立输入.json')
 L=data['targets_MD']['T']
 y=np.array(next(d['true_EN_m'] for d in labels if d['well_code']==w and d['segment']=='0_to_T'))
 p=[q for q in data['profiles'] if q['hi']<=L]
 assert p[0]['lo']==0 and p[-1]['hi']==L
 for mode,P in [('actual',p),('train_load',[dict(q,wob=data['training_WOB_fill_kN']) for q in p])]:
  def run(h):
   return integrate(P,np.r_[h,np.sqrt(1-h@h)],m)[0]
  x=run(np.zeros(2))

  for cap in (0,.1,.25,.5):
   h=-x/max(L,np.linalg.norm(x)/np.sin(np.deg2rad(cap))) if cap else np.zeros(2)
   r=run(h)
   rows.append([a.CORE_MAP[w],mode,L,cap,*x,*y,np.linalg.norm(x-y),np.linalg.norm(x),np.linalg.norm(r),*r])
df=pd.DataFrame(rows,columns='well mode MD cap E N trueE trueN replay_error initial simulated shiftedE shiftedN'.split())
df.to_csv(out/'wellhead.csv',index=False)
print(df.groupby(['mode','cap'])[['replay_error','initial','simulated']].agg(lambda x:np.sqrt(np.mean(x*x))))
print(df[df.cap==.5][['well','mode','initial','simulated']])
