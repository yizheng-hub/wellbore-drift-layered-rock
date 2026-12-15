from pathlib import Path
Path('output/research_v2').mkdir(parents=True,exist_ok=True)
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
v=Path('output/research_v2')
def get(n):return pd.read_csv(v/(n+'.csv'))
plt.rcParams.update({'font.family':'Times New Roman','font.size':9})
fig,ax=plt.subplots(2,2,figsize=(7,4.55),layout='constrained')
plt.rcParams.update({'font.family':'Times New Roman','font.size':9})
a,b,c,d=ax.ravel();blue='#426C9D';orange='#B67B39';purple='#8868A2'
q=get('disp_summary').query('cap==1024').groupby('level')[['dip','valid']].sum()
u=np.arange(4)
a.barh(u,q.dip,color=blue,height=.65,label='Dip')
a.barh(u,q.valid-q.dip,left=q.dip,color=orange,height=.65,label='Strike')
a.barh(u,24-q.valid,left=q.valid,color='#dddddd',height=.65,label='Missing')
for j,x in enumerate(q.dip):a.text(x/2,j,str(x),color='white',va='center',ha='center')
a.set(yticks=u,yticklabels=['Anonymous','Geometry','Drilling','Orthotropy'],xticks=range(0,25,4),xlim=(0,24),ylim=(3.6,-1.35),xlabel='Scheduled choices')
a.legend(loc='upper left',frameon=False,ncol=3,handlelength=1,columnspacing=.7,fontsize=8)
r=get('transfer');r=r[(r['size']==3)&r.model.isin(['actual','optimized','average'])]
x=r.groupby(['well','model']).sq.mean().unstack().pow(.5)
for name,col,lab,marker in [('optimized',orange,'Fitted axis','s'),('average',purple,'Mean axis','^')]:
 offsets=x[name]-x.actual
 b.scatter(u,offsets,color=col,label=lab,marker=marker,zorder=3)
 b.vlines(u,0,offsets,color=col,lw=1)
b.axhline(0,color='k',lw=.6);b.set(xticks=u,xticklabels=x.index,ylabel='Fixed minus local RMSE (m)',ylim=(-.1,.82))
b.legend(loc='upper left',frameon=False,fontsize=8)
t=get('evolution').query("axis=='strike'").groupby('L')[['carry_sq','n_sq','ns_sq']].mean().pow(.5)*1000
for j,(name,label,col) in enumerate([('carry_sq','Persistence','#666666'),('n_sq','Normal',orange),('ns_sq','Normal + strike',blue)]):
 c.plot(t.index,t[name],[':s','--^','-o'][j],color=col,label=label,ms=4)
c.set(xticks=t.index,xlabel='Drilled length (m)',ylabel='Ratio RMSE (× 10⁻³)',ylim=(2.6,8.4))
c.legend(loc='upper left',frameon=False,fontsize=8)
z=pd.read_csv(v.parent/'research_v1/augmented.csv').query('L==150').set_index('model')
for i,(key,k2) in enumerate([('M3','M4'),('mudN','mudNS')]):
 for j,(m,col) in enumerate([('strike',blue),('strike_equal',orange)]):
  r1,r2=z.loc[key,m],z.loc[k2,m];y=3-(i*2+j)
  d.plot([r2,r1],[y,y],color=col,lw=2)
  d.scatter([r2,r1],[y,y],edgecolor=col,facecolors=[col,'white'],s=32,zorder=3)
  d.text(r2-.013,y,f'{r2:.3f}',ha='right',va='center',fontsize=8)
  d.text(r1+.013,y,f'{r1:.3f}',va='center',fontsize=8)
d.set(xlim=(.42,1.065),ylim=(-.5,3.6),yticks=[3,2,1,0],yticklabels=['A · Origin','A · Well','B · Origin','B · Well'],xlabel='Along-strike RMSE at 150 m (m)')
for x,l in zip([a,b,c,d],['(a) Displacement axis selection','(b) Local and fixed axes','(c) Strike-to-normal tangent ratio','(d) Strike under matched controls']):
 x.spines[['top','right']].set_visible(False);x.set_title(l,loc='left',weight='bold',fontsize=10);x.tick_params(labelsize=8);x.xaxis.label.set_size(9);x.yaxis.label.set_size(9)
for f,dpi in [('FigS9.png',500),('preview.png',120),('FigS9.pdf',300)]:fig.savefig(v/f,dpi=dpi)
