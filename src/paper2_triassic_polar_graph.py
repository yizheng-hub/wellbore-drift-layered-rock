"""Evaluate a Triassic up-dip sector graph with separate direction and drift magnitude nodes."""

from collections import defaultdict
from itertools import product

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_directional_memory import OUT, KEYS, verify_pairs
from paper2_drift_graph import STRIKE_SCALE
from paper2_graph_field_validation import prediction_row
from paper2_memory_factor_ablation import calibrate
from paper2_relaxed_physics_law import region, with_wob
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics
from paper2_triassic_survey_attribution import poses_and_labels
from paper2_triassic_updip_compass import angle, diff


DIRECTIONS=("passive","updip","halfway","sector")
SIZES=("passive","entry","scalar_decay","layer_rate")
GRAPHS=tuple(a+"/"+b for a,b in product(DIRECTIONS,SIZES))


def fit(pool,tau):
    groups=defaultdict(list)
    for s in pool:
        if s["surface_top"]==T:
            groups[s["well"]].append(s)
    speed=float(np.mean([sum(np.linalg.norm(s["true_EN_m"]) for s in rs)/sum(s["length_m"] for s in rs) for rs in groups.values()]))
    gamma=calibrate(pool,pool,tau)[-1] if len({s["well"] for s in pool})>=2 else 0.
    return {"gamma":gamma,"tau_m":tau,"regional":region(pool).tolist(),"triassic_speed":speed}


def polar_vectors(s,model):
    b=np.asarray(model["regional"])
    h=np.asarray(s["initial_tangent"][:2])
    length=s["length_m"]
    dip2=np.sin(np.deg2rad(s["dip_deg"]))**2
    rate=1./model["tau_m"]+model["gamma"]*s["profiles"][0]["wob"]/100.*dip2/(dip2+STRIKE_SCALE)
    memory=-np.expm1(-rate*length)/rate
    passive=length*b+memory*(h-b)
    up=(s["down_dip_azimuth_deg"]+180.)%360.
    theta=angle(passive) if np.linalg.norm(passive)>1e-12 else up
    gap=float(diff(theta,up))
    angles={"passive":theta,"updip":up,"halfway":up+gap/2.,"sector":up+np.clip(gap,-45.,45.)}
    speed=model["triassic_speed"]
    mag={"passive":np.linalg.norm(passive),"entry":length*np.linalg.norm(h),
         "scalar_decay":memory*np.linalg.norm(h)+(length-memory)*speed,"layer_rate":length*speed}
    out={}
    for a,theta in angles.items():
        u=np.array([np.sin(np.deg2rad(theta)),np.cos(np.deg2rad(theta))])
        out.update({a+"/"+k:v*u for k,v in mag.items()})
    return out


def rows(s,model):
    return [prediction_row(n,s,v) for n,v in polar_vectors(s,model).items()]


def select(pool,tau):
    predictions=[]
    for s in (p for p in pool if p["surface_top"]==T):
        before=[p for p in pool if p["well"]!=s["well"]]
        if not any(p["surface_top"]==T for p in before):
            continue
        predictions.extend(rows(s,fit(before,tau)))
    scores={r["model"]:r for r in metrics(predictions)}
    anchors=("passive/passive","updip/layer_rate")
    def priority(g):
        return (max(scores[g][k]/min(scores[n][k] for n in anchors) for k in KEYS),GRAPHS.index(g))
    return min(GRAPHS,key=priority)


def evaluate(points,choices):
    verify_pairs(points)
    scores={r["model"]:[r[k] for k in KEYS] for r in metrics(points)}
    random_mean=np.mean([scores[n] for n in GRAPHS],axis=0)
    return {"scores":scores,"LLM_delta_vs_uniform_one_graph":[(scores[n]-random_mean).tolist() for n in choices],"predictions":points}


def main():
    paths=(INPUT/"验证自然段与独立输入.json",OUT/"dated_wob.json",OUT/"joint_response.json",
           ARCHIVE/"archive_admission.json",NEW/"triassic_archive_source_check/internal/evidence.json",
           NEW/"entry_and_survey/internal/entry_history.json")
    raw,dated,joint,admission,observed,history=map(legacy.load,paths)
    props=[OUT/f"polar_proposal_{seed}.json" for seed in (314,527,803)]
    choices=[legacy.load(p)["choice"] for p in props]
    choices=[c["direction"]+"/"+c["magnitude"] for c in choices]
    assert all(g in GRAPHS for g in choices)
    train=[with_wob(s,dated["sets"]["development"][s["interval_id"]]["wob_kN"]) for s in raw]
    tau=joint["tau_m"]
    holds={}
    for mode,r in joint["development"].items():
        labels={p["well"]:p["fold"] for p in r["predictions"] if "fold" in p}
        base=[p for p in r["predictions"] if p["layer"]==T and p["model"] in ("entry_tangent","regional_mean","gao_eq12","pressure","constant","frozen_candidate","variable_decay")]
        if mode=="whole_well":
            base.extend({**p,"model":"T_only_"+p["model"]} for p in history["development_loo"]["predictions"] if p["model"] in ("gao_eq12_last_station","last_station"))
        points,fits=[],{}
        for group in sorted(set(labels.values())):
            before=[s for s in train if labels[s["well_code"]]!=group]
            model=fit(before,tau)
            choice=select(before,tau)
            fits[group]={**model,"selected_graph":choice}
            for s in (p for p in train if labels[p["well_code"]]==group and p["surface_top"]==T):
                trial=rows(s,model)
                points.extend(trial+[{**p,"model":"nested_selection"} for p in trial if p["model"]==choice])
        holds[mode]={"fits":fits,**evaluate(points+base,choices)}
    model=fit(train,tau)
    choice=select(train,tau)
    obs={r["interval"]:r for r in observed["intervals"]}
    sections={s["interval_id"]:s for s in admission["admitted_intervals"]}
    cells=[]
    keep=("entry_tangent","regional_mean","layer_mean","gao_eq12","pressure","constant","frozen_candidate","variable_decay")
    for variants in joint["archive"]["all_layers"]["cells"]:
        uid=variants[0]["predictions"][0]["interval"]
        s=with_wob(sections[uid],dated["sets"]["archive"][uid]["wob_kN"])
        options=[]
        for ref,opt in zip(variants,poses_and_labels(s,obs[uid]),strict=True):
            assert ref["source"]==[opt["file"],opt["sheet"]]
            q={**s,"true_EN_m":opt["actual"],"initial_tangent":opt["tangent"]}
            trial=rows(q,model)
            options.append(trial+[{**p,"model":"nested_selection"} for p in trial if p["model"]==choice]+
                           [p for p in ref["predictions"] if p["model"] in keep])
        cells.append(options)
    cases=[]
    for idx in product(*(range(len(q)) for q in cells)):
        cases.append({"sources":idx,**evaluate([r for c,i in zip(cells,idx) for r in c[i]],choices)})
    write_new(OUT/"triassic_polar_graph.json",{"scope":"Sixteen explicit polar graphs in the T layer, four direction nodes and four magnitude nodes. One graph per blinded LLM proposal. A separate nested search minimizes the worst normalized position/direction error on training wells. Sector width is the predefined engineering 45-degree class boundary. Each archive source reuses the same model.",
            "choices":choices,"development":holds,"archive_fit":{**model,"selected_graph":choice},"archive":cases,
            "sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in (*paths,*props)}})


if __name__=="__main__":
    main()

