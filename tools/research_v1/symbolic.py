from pathlib import Path
Path('output/research_v1').mkdir(parents=True,exist_ok=True)
import time
from pysr import PySRRegressor
from synthetic import W,design,N,Sx,V,a,np,pd
X=design([N,Sx,V])*100
_,y,wt=a.two.design(a.edges,a.sections,set(W),'length')
Y=y.ravel()*1e4
g=np.repeat([e['well'] for e in a.edges],3)
u=np.repeat(wt*4,3)
rows=[]
for j,w in enumerate(W):
 tr=g!=w;te=~tr
 t=time.perf_counter()
 m=PySRRegressor(niterations=15,populations=5,population_size=30,maxsize=11,binary_operators=['+','-','*'],unary_operators=[],model_selection='accuracy',random_state=310+j,deterministic=True,parallelism='serial',progress=False,verbosity=0,temp_equation_file=True,update=False)
 m.fit(X[tr],Y[tr],weights=u[tr],variable_names=['normal','strike','vertical'])
 b=np.linalg.lstsq(X[tr,:2]*np.sqrt(u[tr,None]),Y[tr]*np.sqrt(u[tr]),rcond=None)[0]
 rows.append([j,str(m.sympy()),time.perf_counter()-t,*[np.sqrt(u[te]@((p-Y[te])**2))*1e-4 for p in (m.predict(X[te]),X[te,:2]@b)]])
 print(rows[-1],flush=True)
pd.DataFrame(rows,columns='fold law seconds pysr ns'.split()).to_csv(Path('output/research_v1')/'pysr_scores.csv',index=False)
