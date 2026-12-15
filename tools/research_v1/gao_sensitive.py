from gao_grid import *
rows=[]
for mesh in [[-.5,-.2,0,.05,.1,.2,.4,.6,.8,.9,.95],[.05,.1,.2,.4,.6,.8,.9,.95]]:
 for i,w in enumerate(W):
  tr=tuple(v for v in W if v!=w)
  def loss(h):
   return np.mean([run(h,tuple(j for j in tr if j!=v),v)[0] for v in tr])
  h=min(itertools.product(mesh,repeat=2),key=loss)
  rows.append([len(mesh),i,*h,loss(h),*run(h,tr,w)])
z=pd.DataFrame(rows,columns=d.columns);z.to_csv(root/'gao_sensitive.csv',index=False)
print(z);print(np.sqrt(z.groupby('model').mse.mean()))
