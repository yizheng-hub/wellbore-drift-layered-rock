from scale import *
L=np.array([30,60,90,150])
def slope(y):
 z=np.log(L);z-=z.mean()
 return np.log(y)@z/(z@z)
print('observed',[(key,slope(g.rms.values)) for key,g in df.groupby('axis')])
rng=np.random.default_rng(831)
rows=[]
for rho in [0,.6,1]:
 # independent synthetic paths. 5 m curvature steps, same records across lengths
 sig=1e-4
 k=rng.normal(size=(500,104))*sig
 r=np.zeros_like(k);v=r.copy();res=[]
 for i in range(1,31):
  r+=5*v+12.5*k;v+=5*k
  if i*5 in L:res.append(np.sqrt((r*r).mean(axis=1)))
  k=rho*k+np.sqrt(1-rho*rho)*sig*rng.normal(size=k.shape)
 rows.append([str(rho),*np.percentile(slope(np.stack(res,axis=1)),[5,50,95])])
z=pd.DataFrame(rows,columns=['rho','q05','q50','q95']);z.to_csv(out/'scale_controls.csv',index=False);print(z)
