"""Joint engineering hit rates and a donor-fitted two-axis relaxation law."""
from collections import Counter
from itertools import product
import warnings
import numpy as np
from paper2_all_layer_bedding_equilibrium import INPUT, OUT, legacy, prepare, score, prediction_row, write_new
from paper2_regional_axis_same_amplitude_attribution import axis

TIMES=(50.,200.,800.,1000000.)


def features(s,u):
    return s["length_m"],np.array([u,[-u[1],u[0]]])@s["initial_tangent"][:2]


def predict(s,u,tp,ts,v):
    L,h=features(s,u)
    a=-np.expm1(-L/np.array([tp,ts]))*np.array([tp,ts])
    xy=a*h
    xy[0]+=(L-a[0])*v
    return xy@np.array([u,[-u[1],u[0]]])


def fit(train):
    wells=Counter(s["well"] for s in train)
    u=-np.mean([np.mean([axis(s) for s in train if s["well"]==w],axis=0) for w in wells],axis=0)
    u/=np.linalg.norm(u)
    wt=np.array([1/wells[s["well"]] for s in train])
    best=None
    for tp,ts in product(TIMES,repeat=2):
        L=np.array([s["length_m"] for s in train])
        c=L+tp*np.expm1(-L/tp)
        anchor=np.array([predict(s,u,tp,ts,0) for s in train])
        y=np.array([s["true_EN_m"] for s in train])
        v=float(np.clip(np.sum(wt*c*((y-anchor)@u))/np.sum(wt*c*c),0,np.sin(np.deg2rad(3))))
        z=anchor+v*c[:,None]*u
        # Per-unit-length loss and directional loss, normalized to the stated study tolerances.
        az=np.arctan2(abs(z[:,0]*y[:,1]-z[:,1]*y[:,0]),np.sum(z*y,axis=1))
        loss=np.average(np.hypot(np.linalg.norm(y-z,axis=1)/(.005*L),az/np.deg2rad(15)),weights=wt)
        if best is None or loss<best[0]:best=(loss,tp,ts,v)
    return u,*best[1:]


def assess(rows,lengths):
    out={}
    for n in sorted({r["model"] for r in rows}):
        rs=[r for r in rows if r["model"]==n]
        err=np.array([100*np.sqrt(r["vector_squared_error_m2"])/lengths[r["interval"]] for r in rs])
        ang=np.array([r["direction_abs_error_deg"] if r["direction_abs_error_deg"] is not None else np.inf for r in rs])
        wins={}
        for m,deg in ((.25,10),(.5,15),(1,30)):
            ok=(err<=m)&(ang<=deg)
            by={w:[int(ok[[i for i,r in enumerate(rs) if r["well"]==w]].sum()),sum(r["well"]==w for r in rs)] for w in sorted({r["well"] for r in rs})}
            wins[f"{m}/{deg}"]=dict(hit=int(ok.sum()),n=len(rs),well_mean=float(np.mean([a/b for a,b in by.values()])),by=by)
        ratios=np.maximum(err/.5,ang/15)
        mult=float(np.sort(ratios)[int(np.ceil(.8*len(rs)))-1])
        out[n]=dict(wins=wins,scale_for_80=mult if np.isfinite(mult) else None)
    return out


def main():
    raw=legacy.load(INPUT/"验证自然段与独立输入.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nodes,_=legacy.raw_nodes(raw)
    data,_,_=prepare(raw,nodes,set(),"entry")
    lengths={s["interval_id"]:s["length_m"] for s in data}
    base=legacy.load(OUT/"district_vector_transfer.json")
    folds=legacy.load(OUT/"all_layer_bedding_equilibrium_sensitivity.json")
    out={}
    windows=legacy.load(OUT/"matched_operation_horizon_influence.json")["windows"]
    parents={s["interval_id"]:s for s in data}
    for mode in ("whole_well","spatial"):
        rows=list(base[mode]["rows"]); pars={}; short={}
        for g,f in folds[mode]["fits"].items():
            u,tp,ts,v=fit([s for s in data if s["well"] in f["train"]])
            pars[g]=[u.tolist(),tp,ts,v]
            for s in data:
                if s["well"] in f["test"]:rows.append(prediction_row("two_axis",s,predict(s,u,tp,ts,v)))
            for w in windows:
                if w["well"] not in f["test"]:continue
                L=w["length"]; p=parents[w["interval"].rsplit("@",1)[0]]
                for src,o in w["obs"].items():
                    e=np.array(o["entry"]); s=dict(p,interval_id=w["interval"],length_m=L,initial_tangent=e/L,true_EN_m=o["actual"])
                    rr=short.setdefault(f"{L}_{src}",[])
                    for n,z in (("entry",e),("two_axis",predict(s,u,tp,ts,v))):rr.append(prediction_row(n,s,z))
        joint=assess(rows,lengths)
        out[mode]=dict(scores=score(rows),joint=joint,params=pars,rows=rows,short={})
        for key,rr in short.items():
            L=int(key.split("_")[0])
            out[mode]["short"][key]=assess(rr,{r["interval"]:L for r in rr})
        print(mode)
        for n,a in joint.items():print(n,np.round(out[mode]["scores"][n],2),[(p,x["hit"],round(x["well_mean"],2)) for p,x in a["wins"].items()],round(a["scale_for_80"],2))
        for key,rec in out[mode]["short"].items():print(key,[(n,x["wins"]["0.5/15"]["hit"],x["wins"]["0.5/15"]["n"]) for n,x in rec.items()])
    write_new(OUT/"district_two_axis_joint_target.json",out)
if __name__=="__main__":
    main()
