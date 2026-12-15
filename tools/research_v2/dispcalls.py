from acquire import *
blind.out=root/'disp'
def question(o,l):
 x,y=('U','V') if o in (0,3,4,7) else ('V','U')
 order=list(range(8));random.Random(729).shuffle(order)
 labels=dict(zip('12345678',order[o:]+order[:o]))
 rows=[' '.join([i,['exp(-qz)','1/(1+qz)'][j//4],['sin(2D)','2sin(D)'][j//2%2],[x,y][j%2]]) for i,j in labels.items()]
 q='Choose one equation for net 2D displacement expected to transfer across groups. Integrate f(z)*T + (1-f(z))*b*g(D)*A over length, q nonnegative fitted per length, b fitted signed coefficient. T input 2D slope, D angle, U and V unit vectors. '
 if l>=1:q+=f'U and V horizontal and orthogonal. A tilted plane differs from horizontal by D. {x} is perpendicular to its horizontal contours and {y} is parallel to them. T is the horizontal part of the initial unit tangent. '
 if l>=2:q+=f'Near-vertical rotary drilling through layered rock; natural wellbore drift. D bedding dip; {x} down dip, {y} strike. '
 if l>=3:q+='Drillability can differ across and along bedding. Consider directional symmetries and entry memory. '
 return q+'No measured scores. Output JSON {"choice":integer} with one ID. Rows ID f g A:\n'+'\n'.join(rows),labels
def send(job):
 o,l,k=job;r=blind.ask(models[k],question(o,l)[0],180);print(o,l,k,r.get('status'),flush=True)
if __name__=='__main__':
 blind.out.mkdir(exist_ok=True)
 jobs=list(itertools.product(range(8),range(4),range(3)));random.Random(314).shuffle(jobs)
 with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(send,jobs))
