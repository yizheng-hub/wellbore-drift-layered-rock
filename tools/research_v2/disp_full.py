from dispcalls import *
blind.out=root/'disp1024'
def send_full(job):
 o,l,k=job;r=blind.ask(models[k],question(o,l)[0],1024);print(o,l,k,r.get('status'),flush=True)
if __name__=='__main__':
 blind.out.mkdir(exist_ok=True)
 jobs=list(itertools.product(range(8),range(4),range(3)));random.Random(314).shuffle(jobs)
 with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(send_full,jobs))
