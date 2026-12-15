import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import pandas as pd,numpy as np
v=Path('output/research_v1')
def read(x):return pd.read_csv(v/(x+'.csv'))
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':10,'pdf.fonttype':42})
b,o,p,g='#3465A4','#C17B33','#84639C','#555555'
fig,axs=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
a,c,d,e=axs.flat
r=read('rotation')
for key,label,color in [('axis','Strike only',b),('whole','Whole frame',o)]:
 q=r[(r['mode']==key)&(r.angle<=180)]
 a.plot(q.angle,q.pooled,'o-',color=color,label=label,ms=4)
a.set(title='A   Rotation of geological axes',xlabel='Rotation (degrees)',ylabel='Well-balanced endpoint RMSE (m)',xticks=range(0,181,30))
a.legend(frameon=False,loc='lower center')
s=read('scale_noise').query("scenario=='base' and method=='integrate' and axis=='strike'")
c.plot(s.L,s['median'],'o-',color=b,label='Integrated curvature')
r=read('augmented').pivot(index='L',columns='model',values='strike').loc[[30,60,90,150]]
for n,t,col,l in [('M3','M4',o,'History + operations'),('mudN','mudNS',p,'Also density and flow')]:
 c.plot(r.index,100*(1-r[t]/r[n]),'o-',color=col,label=l)
c.set(title='B   Increment from strike',xlabel='Drilled length (m)',ylabel='Along-strike RMSE reduction (%)',xticks=r.index,ylim=(-4,23))
c.axhline(0,color=g,lw=.7);c.legend(frameon=False,loc='upper left')
q=read('blind/matched_pool')
z=q.groupby(['case',q.set_id==0]).recovery.mean().unstack().sort_values(True)
for i,(k,x) in enumerate(z.iterrows()):
 d.plot(x.values*100,[i,i],color='#b0b0b0')
for k,l,col in [(False,'Random',g),(True,'LLM pool',b)]:d.scatter(z[k]*100,range(len(z)),color=col,label=l,zorder=3)
d.set(yticks=range(8),yticklabels=z.index,xlabel='Clean response recovered (%)',title='C   Known mechanisms, 25% noise',xlim=(-3,104))
d.legend(frameon=False,loc='upper left')
z=read('mapped_summary').query("case=='closed/design'").set_index('method')
for i,(key,l) in enumerate([('entry','Vertical'),('regional','Regional'),('gao_exact','Gao'),('project_region_exact','Projection'),('NS_donor','N + S transfer')]):
 x=z.loc[key]
 e.scatter(x.rmse,x.passed*10,color=[g,g,g,o,b][i],s=44)
 e.annotate(l,(x.rmse,x.passed*10),xytext=(6,2),textcoords='offset points')
e.set(title='D   Ten mapped intervals',xlabel='Horizontal endpoint RMSE (m)',ylabel='Joint pass rate (%)',xlim=(2.9,8.9),ylim=(-5,90))
e.axhline(80,ls='--',color=g,lw=.9);e.text(3,82,'Engineering target')
for ext in ['pdf','png']:fig.savefig(v/('evidence.'+ext),dpi=210)
fig.savefig(v/'preview.png',dpi=85)
