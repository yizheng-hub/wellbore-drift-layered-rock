from pathlib import Path
Path('output/research_v2').mkdir(parents=True,exist_ok=True)
import sys,random,itertools,concurrent.futures,json
root=Path('output/research_v2')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research_v1'))
import blind
cache=root/'calls'
blind.out=cache
models=['gpt-5.4-mini','deepseek-chat','gemini-2.5-flash']
def mapping(i):
 a=list('nsdvh');random.Random(553+i).shuffle(a)
 return dict(zip('ABCDE',a))
def prompt(i,l):
 m=mapping(i)
 ids={x:k for k,x in m.items()}
 names=dict(n='downward bedding normal',s='horizontal strike',d='in-plane down dip',v='vertical down',h='horizontal down dip')
 s='Propose five distinct ranked short vector laws predicting rate of change of unit tangent t per metre. Each law has one or two additive terms with independently fitted signed inverse-metre coefficients. Each term is an array starting with one vector ID from A B C D E followed by zero to four dimensionless scalar factors multiplied together. Allowed factors a b sqrta sata invb sinD cosD sinI cA cB cC cD cE. a,b are positive normalized inputs, sata=a/(1+a), sqrta=sqrt(a), invb=1/b. cX denotes dot(t,X). D and I in trig factors are angles. Vector output uses the perpendicular component X-dot(t,X)t. No response values. '
 if l>=1:s+=f"Unit vectors {ids['n']},{ids['s']},{ids['d']} form an orthonormal frame. {ids['v']},{ids['s']},{ids['h']} form another. D is angle between {ids['n']} and {ids['v']}, I between t and {ids['v']}. Invariant to reversing {ids['s']}. "
 if l>=2:s+='Near-vertical rotary drilling in layered rock, predicting natural bending. a is weight on bit / 100 kN, b rotation speed / 100 rpm. '+', '.join(k+'='+names[x] for k,x in m.items())+'. '
 if l>=3:s+='Use a qualitative orthotropic drillability prior: resistance to cutting can differ along principal material directions, with transverse response related to loading and alignment. '
 return s+'Return only JSON {"laws":[[["X","factor"],["Y","factor"]],...]} with valid IDs replacing placeholders, exactly 5 laws, no prose.'
def run(job):
 i,l,k=job
 r=blind.ask(models[k],prompt(i,l),960)
 print(i,l,k,r.get('status'),r.get('error'),flush=True)
if __name__=='__main__':
 cache.mkdir(exist_ok=True)
 jobs=list(itertools.product(range(5),range(4),range(3)));random.Random(411).shuffle(jobs)
 with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(run,jobs))
