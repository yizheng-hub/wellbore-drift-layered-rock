"""Linearize Gao-Liu Eq.12 about the vertical and integrate horizontal displacement analytically."""

from itertools import product
import warnings

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_confirmed_entrance import prepare
from paper2_dated_wob import dated_wob
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_directional_memory import OUT, KEYS, verify_pairs
from paper2_drift_graph import STRIKE_SCALE, strike
from paper2_gao_full_benchmark import Benchmark, integrate, tensor_inverse
from paper2_graph_field_validation import prediction_row
from paper2_memory_factor_ablation import calibrate
from paper2_relaxed_physics_law import region, with_wob
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics
from paper2_triassic_survey_attribution import poses_and_labels
from paper2_triassic_updip_compass import angle, diff


def scalar_kernels(k,L):
    x=k*L
    phi1=np.ones_like(x)
    phi2=np.full_like(x,.5)
    small=np.abs(x)<1e-4
    phi1[small]+=x[small]/2+x[small]**2/6+x[small]**3/24
    phi2[small]+=x[small]/6+x[small]**2/24+x[small]**3/120
    phi1[~small]=np.expm1(x[~small])/x[~small]
    phi2[~small]=(np.expm1(x[~small])-x[~small])/x[~small]**2
    return L*phi1,L**2*phi2


def linearized(s,shape,gain,b,rate,centered=False):
    h=np.asarray(s["initial_tangent"][:2])
    l=s["length_m"]
    a=tensor_inverse(s["normal"],strike(s["down_dip_azimuth_deg"]),shape)
    cp=a[:2,2]/a[2,2]
    jac=np.eye(2)-a[:2,:2]/a[2,2]+2*np.outer(cp,cp)
    g=gain*s["profiles"][0]["wob"]/100.
    f=g*(jac@(h-b) if centered else -cp+jac@h)+rate*(b-h)
    eig,Q=np.linalg.eigh(g*jac-rate*np.eye(2))
    g1,g2=scalar_kernels(eig,l)
    f_local=Q.T@f
    v=l*h+Q@(g2*f_local)
    # Componentwise monotonicity in the eigenframe bounds the continuous peak inclination.
    h1=Q.T@h
    bound=np.linalg.norm(np.maximum(abs(h1),abs(h1+g1*f_local)))
    return v,float(bound)


def predict(s,m):
    rate0=1./m["tau_m"]
    dip2=np.sin(np.deg2rad(s["dip_deg"]))**2
    rate=rate0+m["gamma"]*s["profiles"][0]["wob"]/100.*dip2/(dip2+STRIKE_SCALE)
    b=np.array(m["regional"])
    h=np.array(s["initial_tangent"][:2])
    l=s["length_m"]
    passive=b*l+(-np.expm1(-rate*l))/rate*(h-b)
    up=(s["down_dip_azimuth_deg"]+180.)%360.
    theta=np.deg2rad(up+float(diff(angle(passive),up))/2.)
    u=np.array([np.sin(theta),np.cos(theta)])
    u0=np.array([np.sin(np.deg2rad(up)),np.cos(np.deg2rad(up))])
    classic,peak=integrate(s,m["shape"],m["gain"])
    vals={"gao_eq12":classic,"entry_tangent":l*h,"regional_mean":l*b,"passive":passive,
          "midpoint_passive":np.linalg.norm(passive)*u,"midpoint_exact_force_size":np.linalg.norm(classic)*u,
          "updip_exact_force_size":np.linalg.norm(classic)*u0}
    details={}
    for n,r,center in (("linear_force",0.,False),("coupled_fixed",rate0,False),("coupled_variable",rate,False),
                       ("coupled_centered",rate,True)):
        v,bound=linearized(s,m["shape"],m["gain"],b,r,center)
        guarded=passive if bound>np.sin(np.deg2rad(3.))+1e-9 else v
        vals[n]=v
        vals["guard_"+n]=guarded
        vals["midpoint_"+n+"_size"]=np.linalg.norm(guarded)*u
        details[n]={"peak_horizontal_bound":bound,"guard_triggered":bool(bound>np.sin(np.deg2rad(3.))+1e-9)}
    return [prediction_row(n,s,v) for n,v in vals.items()],{"interval":s["interval_id"],"exact_peak_deg":peak,**details}


def fit(train,pool,edge,tau):
    ids={s["interval_id"] for s in train}
    bench=Benchmark(train,[e for e in edge if e["interval_id"] in ids])
    shape=bench.select(bench.wells)["gao_eq12_any"]
    return {"shape":shape,"gain":bench.gain(bench.wells,shape),"regional":region(pool).tolist(),
            "tau_m":tau,"gamma":calibrate(pool,pool,tau)[-1]}


def stats(points):
    verify_pairs(points)
    return {r["model"]:[r[k] for k in KEYS] for r in metrics(points)}


def main():
    paths=(INPUT/"验证自然段与独立输入.json",FROZEN/"primary_逐条日志账本.json",OUT/"confirmed_entry_and_development_surveys.json",
           ARCHIVE/"archive_admission.json",NEW/"triassic_archive_source_check/internal/evidence.json",OUT/"dated_wob.json",
           RESEARCH/"stratified_knowledge_test/internal/summary.json",OUT/"joint_response.json")
    raw,logs,ref,admit,obs,dates,geo,joint=map(legacy.load,paths)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        nodes,_=legacy.raw_nodes(raw)
    train,edges,_=prepare(raw,nodes,set(),"entry")
    prior=dated_wob(train,logs)
    train=[with_wob(s,prior[s["interval_id"]]["wob_kN"]) for s in train]
    edges=[{**e,"wob":prior[e["interval_id"]]["wob_kN"]} for e in edges]
    zones={r["well"]:r["zone"] for r in geo["source_checks"]}
    refs=ref["variants"]["entry_confirmed"]["development"]
    tau=joint["tau_m"]
    holds={}
    for mode in ("whole_well","spatial"):
        groups={s["well_code"]:(zones[s["well_code"]] if mode=="spatial" else s["well_code"]) for s in train}
        for scope in ("all_layers","triassic"):
            points,details,fits=[],[],{}
            for group in sorted(set(groups.values())):
                pool=[s for s in train if groups[s["well_code"]]!=group]
                before=[s for s in pool if scope=="all_layers" or s["surface_top"]==T]
                targets=[s for s in train if groups[s["well_code"]]==group and (scope=="all_layers" or s["surface_top"]==T)]
                if not targets:
                    continue
                m=fit(before,pool,edges,tau)
                fits[group]=m
                for s in targets:
                    rs,d=predict(s,m)
                    points.extend(rs); details.append(d)
            scores=stats(points)
            if scope=="all_layers":
                assert np.allclose(scores["gao_eq12"],refs[mode]["all"]["gao_eq12"])
            holds[mode+"_"+scope]={"fits":fits,"scores":scores,"predictions":points,"limits":details}
    obs={r["interval"]:r for r in obs["intervals"]}
    cases={}
    for scope in ("all_layers","triassic"):
        m=fit([s for s in train if scope=="all_layers" or s["surface_top"]==T],train,edges,tau)
        cells=[]
        for s in admit["admitted_intervals"]:
            uid=s["interval_id"]
            if uid not in obs:
                continue
            s=with_wob(s,dates["sets"]["archive"][uid]["wob_kN"])
            beta,phi=np.deg2rad([s["dip_deg"],s["down_dip_azimuth_deg"]])
            s["normal"]=[-np.sin(beta)*np.sin(phi),-np.sin(beta)*np.cos(phi),np.cos(beta)]
            cells.append([predict({**s,"true_EN_m":opt["actual"],"initial_tangent":opt["tangent"]},m)
                          for opt in poses_and_labels(s,obs[uid])])
        cases[scope]={"fit":m,"cells":cells,"cases":[{"sources":idx,"scores":stats([r for c,i in zip(cells,idx) for r in c[i][0]])}
                                            for idx in product(*(range(len(c)) for c in cells))]}
    write_new(OUT/"linear_force_amplitude.json",{"scope":"First-order horizontal Jacobian of the orthotropic force about the vertical, integrated analytically in its two eigenaxes. Exact and approximate force branches use identical parameters and prior WOB. An additional passive return to the regional rate is evaluated with and without centering the force. Optional angular midpoint uses only up-dip and passive forecast direction.",
             "development":holds,"archive":cases,"sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in paths}})


if __name__=="__main__":
    main()

