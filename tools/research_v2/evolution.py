from transfer import *
def evolve(t,n,s,b,H):
 r=t+np.expm1(b[0]*H)*(n@t)*n+np.expm1(b[1]*H)*(s@t)*s
 return r/np.linalg.norm(r)
rng=np.random.default_rng(27)
b=ls(*train(folds)[:3])
for j in range(len(T)):
 s=strike(phi[j]);n=N[j];t=T[j];R=np.linalg.qr(rng.normal(size=(3,3)))[0]
 np.testing.assert_allclose(evolve(t,n,s,b,0.),t,atol=1e-12)
 np.testing.assert_allclose(evolve(n,n,s,b,90),n,atol=1e-12)
 np.testing.assert_allclose(R@evolve(t,n,s,b,90),evolve(R@t,R@n,-R@s,b,90),atol=1e-12)
 x=np.zeros(3);H=0
 for length,w in profiles[j]:
  z,q=np.polynomial.legendre.leggauss(48)
  x+=length/2*q@np.stack([evolve(t,n,s,b,H+length*w*(p+1)/2) for p in z]);H+=length*w
 np.testing.assert_allclose(x[:2],ns(j,b,s),atol=2e-6)
print(b,1/(b[0]-b[1]),1/b[0])
D=a.windows();r=[]
for k in D[D.L==150].itertuples():
 j=ids.index(k.section);n=N[j];s=strike(phi[j]);d=np.cross(n,s)
 f=sec[j];seq=a.nodes[f['source_file'],f['sheet']]
 def obs(md):return a.legacy.interpolate_node(seq,md)['t']
 t=obs(k.md);X,y,w,_=train(omit(folds,group[j]));b=ls(X,y,w);single=np.r_[ls(X[:,:,:1],y,w),0]
 load=next(p['wob']/100 for p in f['profiles'] if p['lo']<=k.md<p['hi'])
 for h in [30,60,90,150]:
  end=obs(k.md+h)
  for u,name in [(s,'strike'),(d,'dip')]:
   def ratio(t):return (t@u)/(t@n)
   assert abs(end@n)>.5 and abs(t@n)>.5
   y0=ratio(t);y1=ratio(end);yp=ratio(evolve(t,n,s,b,h*load));yn=ratio(evolve(t,n,s,single,h*load))
   np.testing.assert_allclose(yp,y0*np.exp(((b[1] if name=='strike' else 0)-b[0])*h*load),atol=1e-11)
   r.append([k.well,k.section,k.md,h,name,y0,y1,yp,yn,(y1-y0)**2,(y1-yp)**2,(y1-yn)**2,abs(y1)<abs(y0)])
z=pd.DataFrame(r,columns='well section md L axis entry measured forecast normal carry_sq ns_sq n_sq shrinks'.split())
z.to_csv(root/'evolution.csv',index=False)
print(np.sqrt(z.groupby(['axis','L'])[['carry_sq','ns_sq','n_sq']].mean())*1000)
print(z[z.L==150].groupby(['axis','well']).shrinks.mean())
