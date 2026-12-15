from transfer import *
from scipy.optimize import minimize,minimize_scalar
@functools.lru_cache(None)
def data(tr):
 X,y,q,ii=train(tr)
 c=np.array([[(E[i]@N[edge[i]])**2,(E[i]@strike(phi[edge[i]]))**2] for i in ii])
 return X,y,q,c
def go(h,tr,te):
 X,y,q,c=data(tr)
 f=np.array([h[0],(h[0]-h[1])/(1-h[1])]);den=1-c@f
 z=(X@f)/den[:,None]
 gain=max(0,(q[:,None]*z*y).sum()/max(1e-30,(q[:,None]*z*z).sum()))
 v=np.stack([ns(j,gain*f,strike(phi[j]),tuple(f)) for j in te])
 return np.linalg.norm(v-Y[te],axis=1),[gain,den.std()/den.mean(),den.min(),den.max(),*(gain*f/den.mean()),np.sqrt((q[:,None]*(gain*z-y)**2).sum())]
def loss(h,tr):return np.mean([go(h,omit(tr,w),index([w]))[0].mean() for w in tr])
def profile():
 grid=[-.5,-.2,0,.05,.1,.2,.4,.6,.8,.9,.95]
 rows=[];surface=[]
 for m in [3,2]:
  for tr in itertools.combinations(folds,m):
   te=index(tuple(set(folds)-set(tr)));tag=''.join(map(str,tr))
   vals={h:loss(h,tr) for h in itertools.product(grid,repeat=2) if m==3 or h[0]==h[1]}
   for h,s in vals.items():surface.append([tag,*h,s])
   ti=min((h for h in vals if h[0]==h[1]),key=vals.get)
   x=minimize_scalar(lambda z:loss((z,z),tr),bounds=(0.000001,.95),method='bounded')
   methods={'TI':min([ti,(x.x,x.x)],key=lambda h:loss(h,tr))}
   if m==3:
    top=sorted(vals,key=vals.get)
    methods['grid']=top[0]
    sols=[top[0]]
    for seed in top[:3]+[(.0005,.005),(.05,.5)]:
     opt=minimize(lambda z:loss(z,tr),seed,bounds=[(-.5,.95)]*2,method='Nelder-Mead',options={'maxiter':100,'xatol':1e-7,'fatol':1e-7})
     sols.append(tuple(opt.x));surface.append([tag,*opt.x,opt.fun])
    methods['orth']=min(sols,key=lambda h:loss(h,tr))
   for name,h in methods.items():
    er,diag=go(h,tr,te);val=loss(h,tr)
    for j,e in zip(te,er):rows.append([tag,m,name,code[j],ids[j],*h,val,e**2,*diag])
   print(tag,methods,flush=True)
 pd.DataFrame(surface,columns='training h1 h2 inner'.split()).to_csv(root/'profile22.csv',index=False)
 d=pd.DataFrame(rows,columns='training size model well section h1 h2 inner sq gain cv minimum maximum etaN etaS train_curvature'.split())
 d.to_csv(root/'classic.csv',index=False)
 g=np.sqrt(d.groupby(['size','model','well']).sq.mean().groupby(['size','model']).mean());print(g)
 np.testing.assert_allclose(g.loc[3,'grid'],4.153538,atol=1e-6)
if __name__=='__main__':profile()
