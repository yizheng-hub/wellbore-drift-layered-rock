from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import json,pandas as pd
out=Path('output/research_v1')
d=Path('intermediate/frozen/natural_interval_screening_20261031/internal')
X=json.loads((d/'primary_逐条日志账本.json').read_text(encoding='utf-8-sig'))
G=pd.read_csv(d/'primary_产状匹配可用段.csv')
D=pd.read_csv(d/'18井资料交集与排除原因.csv')
assert len(G)==19 and abs(G.length_m.sum()-5454.419)<.001 and len(D)==18
r={x['record_id']:x for x in X}
rows=[]
import sys
sys.path.insert(0,'src')
import paper2_persistence_audit as a
for g in a.sections:
 for p in g['profiles']:
  key=p['record_id']
  x=r[key]
  assert x['well']==g['well']
  fields=x['raw_fields']
  text=str(x['engineering_summary'])+str(x['main_work'])
  rows.append(dict(well=a.CORE_MAP[g['well_code']],lo=p['lo'],hi=p['hi'],section=g['interval_id'].split(':')[-1],record=key,bit=fields.get('钻头尺寸'),density=fields.get('密度g/cm3'),flow=fields.get('排量L/s'),pump=fields.get('泵压MPa'),rpm=x['rpm_mid'],wob=x['wob_mid_kN'],bha_mention='钻具组合' in text,bit_mention='钻头' in text,passive=x['passive_configuration_recorded']))
df=pd.DataFrame(rows)
df.to_csv(out/'record_covariates.csv',index=False)
q=df.drop_duplicates('record')
print(len(X),len(q),len(df),q.bit.astype(str).value_counts().head(12),q.count(),q[['bha_mention','bit_mention','passive']].sum())
print('No matched well breakdown',D.groupby([D.nearvertical_natural_m>0,D.usable_geology_segments>0]).size())
