from ridge import D,features,pred,np,pd,out
rows=[]
for L in [30,60,90,150]:
 d=D[D.L==L].reset_index(drop=True)
 X=np.stack([features(r) for r in d.itertuples()]);Y=np.stack(d.y);W=d.well.to_numpy()
 for w in sorted(set(W[d.common])):
  te=(W==w)&d.common.to_numpy();tr=W!=w
  phi=d.phi[te].to_numpy()
  for alpha in [.001,.01,.1,1,10]:
   for j in [None,8,9,10,11]:
    B=X[:,:,list(range(8))+([] if j is None else [j])]
    err=pred(B,Y,W,tr,te,alpha)-Y[te]
    rows.append([L,w,te.sum(),alpha,str(j),np.mean(np.sum(err**2,axis=1)),np.mean((err[:,0]*np.cos(phi)-err[:,1]*np.sin(phi))**2)])
z=pd.DataFrame(rows,columns='L well n alpha term en strike'.split())
z.to_csv(out/'paired_penalty.csv',index=False)
for weight in [1,z.n]:
 m=z[['en','strike']].mul(weight,axis=0).groupby([z.L,z.alpha,z.term]).sum().unstack()
 for c in ['en','strike']:
  print(c,(m[c]['8']<m[c]['None']).groupby(level=0).sum().tolist())
