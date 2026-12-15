from transfer import *
ds=np.array([e['ds'] for e in a.edges]);md=np.array([e['MD_start'] for e in a.edges])
X,y,q,_=train(folds);beta=ls(X,y,q)
sigma=np.array([np.sqrt(np.mean(y[group[edge]==i,:2]**2)) for i in folds])
mask=edge[:-1]==edge[1:]
rho=np.corrcoef(y[:-1,:2][mask].ravel(),y[1:,:2][mask].ravel())[0,1]
ss=np.stack([strike(phi+j*np.pi/12) for j in range(12)])
D=a.windows();orig=[]
for r in D[D.L==150].itertuples():
 j=ids.index(r.section);k=np.where((edge==j)&np.isclose(md,r.md,atol=1e-5,rtol=0))[0];assert len(k)==1
 orig.append(k[0])
orig=np.array(orig)
pf=np.array([[j,*p] for j,ps in enumerate(profiles) for p in ps])
@njit
def moment(t,n):
 c=n@t
 return c*(n-c*t)
@njit
def step(t,n,s,h,b,c):
 u=unit(t+.5*h*(b*moment(t,n)+c*moment(t,s)))
 return u,unit(t+h*(b*moment(u,n)+c*moment(u,s)))
@njit
def propagate(j,t,s,b,c):
 x=t*0
 for a,l,w in pf:
  if int(a)!=j:continue
  k=int(np.ceil(l/8.))
  for _ in range(k):
   u,t=step(t,N[j],s,l/k,w*b,w*c);x+=l/k*u
 return x
@njit
def coeff(data):
 a,b,c,d,e=data
 det=max(a*c-b*b,1e-26)
 return (c*d-b*e)/det,(a*e-b*d)/det
@njit
def one(mode,z,axis,real):
 t0=E.copy();K=y.copy();obs=Y.copy()
 if not real:
  obs[:]=0.
  for i,j in enumerate(edge):
   if i==0 or edge[i-1]!=j:
    t=T[j].copy();r=z[i].copy()
   else:r=rho*r+np.sqrt(1-rho*rho)*z[i]
   t0[i]=t;w=group[j];old=t.copy()
   if mode==0:
    t=unit(T[j]+0.0008*z[i])
   else:
    s=ss[0,j] if mode==5 else axis[w]
    bn=0. if mode==2 else beta[0]
    bs=0. if mode<3 else beta[1]
    _,t=step(t,N[j],s,ds[i],bn*wob[i],bs*wob[i])
    t=unit(t+ds[i]*sigma[w]*r)
   obs[j]+=ds[i]*.5*(old[:2]+t[:2])
   K[i]=(t-old*(old@t))/ds[i]
 loss=np.zeros((12,4));pars=np.zeros((4,3));stable=True;select=0
 for aidx in range(12):
  m=np.zeros((4,5))
  for i,j in enumerate(edge):
   t=t0[i];A=wob[i]*moment(t,N[j]);B=wob[i]*moment(t,ss[aidx,j])
   m[group[j]]+=q[i]*np.array([A@A,A@B,B@B,A@K[i],B@K[i]])
  total=m.sum(axis=0)
  if aidx==0:
   for subset in range(1,16):
    v=total*0;count=0
    for w in range(4):
     if (subset>>w)&1:v+=m[w];count+=1
    if count>=2:
     b,c=coeff(v);stable=stable and b>0 and c<0
  for w in range(4):
   v=total-m[w];b,c=coeff(v)
   if aidx==0:
    pars[w]=np.array([b,c,v[3]/v[0]])
    comparison=0.
    for u in range(4):
     if u==w:continue
     g=v-m[u];h,k=coeff(g);delta=0.;cnt=0
     for j in range(len(T)):
      if group[j]!=u:continue
      cnt+=1
      delta+=np.linalg.norm(propagate(j,t0[first[j]],ss[0,j],h,k)[:2]-obs[j])-np.linalg.norm(propagate(j,t0[first[j]],ss[0,j],g[3]/g[0],0.)[:2]-obs[j])
     comparison+=delta/cnt
    select+=int(comparison<0)
   for j in range(len(T)):
    if group[j]==w:
     e=propagate(j,t0[first[j]],ss[aidx,j],b,c)[:2]-obs[j]
     loss[aidx,w]+=e@e
 near=0
 for w in range(4):
  a0=np.argmin(loss[:,w])
  if a0<=1 or a0==11:near+=1
 errors=np.zeros(2)
 for k in orig:
  j=edge[k];s=ss[0,j];t=t0[k];b,c,h=pars[group[j]];x=0.;d=0.
  for i in range(k,len(edge)):
   l=min(ds[i],150-d);x+=l*((t0[i]@s)+.5*l*(K[i]@s));d+=l
   if d>=149.999999:break
  for model in range(2):
   u=t.copy();v=0.
   for _ in range(30):
    mid,u=step(u,N[j],s,5.,wob[k]*(h if model==0 else b),wob[k]*(0. if model==0 else c))
    v+=5*(mid@s)
   errors[model]+=(v-x)**2
 return 100*(1-np.sqrt(errors[1]/errors[0])),near,stable,select
first=np.array([np.where(edge==j)[0][0] for j in range(19)])
rng=np.random.default_rng(872)
rows=[];fixed=strike(np.full(4,meanaxis(folds)))
print('real reconstructed',one(0,E,fixed,True),'rho',rho,flush=True)
for i in range(1000):
 z=rng.normal(size=E.shape);z[:,2]=0
 random_axis=strike(rng.uniform(0,np.pi,4))
 for k,name in enumerate(['tangent','normal','AR','fixed','well','NS']):
  rows.append([i,name,*one(k,z,random_axis if k==4 else fixed,False)])
 if (i+1)%100==0:print(i+1,flush=True)
d=pd.DataFrame(rows,columns='seed mechanism gain near stable selected'.split())
d['joint']=(d.gain>=17.798937)&(d.near==4)&d.stable
d.to_csv(root/'null.csv',index=False)
print(d.assign(gain=d.gain>=17.798937,near=d.near==4).groupby('mechanism').mean())
