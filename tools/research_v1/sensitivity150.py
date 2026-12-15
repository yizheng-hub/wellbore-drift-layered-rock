from ridge import *
rows=[]
for omitted in [None,*sorted(S)]:
 d=D[(D.L==150)&(D.section!=omitted)].reset_index(drop=True)
 X=np.stack([features(r) for r in d.itertuples()]);Y=np.stack(d.y);W=d.well.to_numpy()
 if len(set(W))<3:continue
 for w in sorted(set(W)):
  tr=W!=w;te=~tr
  for name,cols in [('M2',7),('M3',8),('M4',9)]:
   B=X[:,:,:cols]
   def loss(alpha):
    return np.mean([np.mean(np.sum((pred(B,Y,W,tr&(W!=v),W==v,alpha)-Y[W==v])**2,axis=1)) for v in sorted(set(W[tr]))])
   alpha=min([.001,.01,.1,1.,10.],key=loss)
   e=pred(B,Y,W,tr,te,alpha)-Y[te];p=d.phi[te].values
   rows.append([omitted or 'all',w,name,te.sum(),alpha,np.mean(np.sum(e*e,1)),np.mean((e[:,0]*np.cos(p)-e[:,1]*np.sin(p))**2)])
u=pd.DataFrame(rows,columns='drop well model n alpha en strike'.split())
u.to_csv(out/'sensitivity150.csv',index=False)
for wt in [1,u.n]:
 g=u[['en','strike']].mul(wt,axis=0).groupby([u['drop'],u.model]).mean() if isinstance(wt,int) else u[['en','strike']].mul(wt,axis=0).groupby([u['drop'],u.model]).sum().div(u.groupby(['drop','model']).n.sum(),axis=0)
 print(np.sqrt(g.loc[['all','G0007']]))
 print(g.unstack()['strike'].eval('M4<M3').value_counts())
