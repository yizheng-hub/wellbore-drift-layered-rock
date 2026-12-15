from acquire import *
blind.out=root/'rankcalls'
names=[x+y for y in '120' for x in ['N','NS','NV']]
def question(o,l):
 labels=dict(zip('123456789',names[o:]+names[:o]))
 scale={'1':'u','2':'sqrt(u)','0':'1'}
 rows=[i+' '+scale[x[-1]]+'*(aX'+('+bY' if 'S' in x else '')+')'+('+gZ' if 'V' in x else '') for i,x in labels.items()]
 q='Rank nine candidate vector laws for transfer to unseen groups. Predict rate of change of unit tangent per metre. X,Y,Z dimensionless vector features, u positive normalized scalar. a,b independent signed fitted coefficients, g nonnegative, all inverse metres. Favor parsimonious generalizable laws. '
 if l>=1:q+='Each feature for unit axis p equals dot(p,t)*(p-dot(p,t)*t), t unit tangent. X and Y axes are orthogonal, Z is vertical, t near vertical. '
 if l>=2:q+='Predict natural curvature of near-vertical rotary boreholes through layered rock. X axis is bedding normal, Y strike, u normalized weight on bit. '
 if l>=3:q+='In orthotropic rock, resistance to cutting may vary along principal material directions. Transverse response may depend on applied loading and alignment. '
 return q+'No observed scores. Output only JSON {"rank":[...]} listing all nine integer IDs best first.\n'+'\n'.join(rows),labels
def send(job):
 o,l,k=job
 r=blind.ask(models[k],question(o,l)[0],220)
 print(o,l,k,r.get('status'),r.get('error'),flush=True)
if __name__=='__main__':
 blind.out.mkdir(exist_ok=True)
 jobs=list(itertools.product(range(9),range(4),range(3)));random.Random(855).shuffle(jobs)
 with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(send,jobs))
