from core import *
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
E=np.stack([e['t'] for e in a.edges])
wob=np.array([e['wob']/100 for e in a.edges])
layers=np.array([s['surface_top'] for s in sec])
def axial(p):return np.angle(np.mean(np.exp(2j*np.asarray(p))))/2
def meanaxis(tr):return axial([axial(phi[group==i]) for i in tr])
def rate(tr):return np.mean([(Y[group==w]/L[group==w,None]).mean(0) for w in tr],0)
def centroid(tr):return np.mean([T[group==w,:2].mean(0) for w in tr],0)
def predict(tr,te,p,normal=False):
 X,y,q,ii=train(tr);B=X.copy();axes=strike(p)
 t=E[ii];s=axes[edge[ii]];c=(s*t).sum(1,keepdims=True)
 B[:,:,1]=wob[ii,None]*c*(s-c*t)
 b=np.r_[ls(B[:,:,:1],y,q),0] if normal else ls(B,y,q)
 return np.stack([ns(j,b,axes[j]) for j in te]),b
def fixed(tr):
 def loss(theta):
  scores=[]
  for w in tr:
   te=index([w]);v,_=predict(omit(tr,w),te,np.full(len(L),theta))
   scores.append(np.linalg.norm(v-Y[te],axis=1).mean())
  return np.mean(scores)
 return min(np.arange(12)*np.pi/12,key=loss)
def run():
 rows=[];rng=np.random.default_rng(427)
 for m in [3,2]:
  for tr in itertools.combinations(folds,m):
   te=index(tuple(set(folds)-set(tr)));ti=index(tr)
   same=[tuple(w for w in tr if np.any((group==w)&(layers==layers[j]))) for j in te]
   theta=fixed(tr) if m==3 else 0
   method={'actual':phi,'normal':phi}
   if m==3:
    for name,p in [('east',0),('north',np.pi/2),('average',meanaxis(tr)),('optimized',theta)]:
     method[name]=np.full(len(L),p)
    z=phi.copy()
    for j,tw in zip(te,same):z[j]=axial([axial(phi[(group==w)&(layers==layers[j])]) for w in tw]) if tw else meanaxis(tr)
    method['same']=z
    for h in range(100):
     z=phi.copy()
     for j in te:z[j]=rng.choice(phi[group==rng.choice(tr)])
     method['donor'+str(h)]=z
   results={};params={}
   for name,p in method.items():results[name],params[name]=predict(tr,te,p,name=='normal')
   results['entry']=L[te,None]*T[te,:2];results['regional']=L[te,None]*rate(tr)
   results['layer_mean']=np.stack([L[j]*np.mean([(Y[(group==w)&(layers==layers[j])]/L[(group==w)&(layers==layers[j]),None]).mean(0) for w in tw],0) if tw else L[j]*rate(tr) for j,tw in zip(te,same)])
   lin=Ridge(alpha=1).fit(T[ti,:2]*100,Y[ti]/L[ti,None])
   results['linear']=lin.predict(T[te,:2]*100)*L[te,None]
   for name,v in results.items():
    for j,x,tw in zip(te,v,same):
     u=x-Y[j]
     rows.append([m,''.join(str(i) for i in tr),code[j],ids[j],name,u@u,*params.get(name,[np.nan]*2),np.rad2deg(method[name][j])%180 if name in method else np.nan,len(tw),np.linalg.norm(T[j,:2]-centroid(tr)),L[j],abs(T[j]@strike(phi[j])),sec[j]['dip_deg'],np.rad2deg(np.arccos(T[j,2])),np.cos(np.arctan2(*T[j,:2])-phi[j])])
 d=pd.DataFrame(rows,columns='size training well section model sq bn bs axis donors distance length across dip inc relative'.split())
 d.to_csv(root/'transfer.csv',index=False)
 for m in [2,3]:
  r=d[d['size']==m];g=np.sqrt(r.groupby(['model','well']).sq.mean().groupby('model').mean())
  print(m,g[~g.index.str.startswith('donor')],g[g.index.str.startswith('donor')].describe())
  if m==3:
   assert abs(g.actual-3.165869)<1e-6
   z=r.pivot(index='section',columns='model',values='sq');ref=r[r.model=='actual'].set_index('section')
   for c in ['distance','length','across','dip','inc','relative']:print(c,spearmanr(ref.loc[z.index,c],z.regional-z.actual).statistic)
 print('axial R',abs(np.mean(np.exp(2j*phi))))
if __name__=='__main__':run()
