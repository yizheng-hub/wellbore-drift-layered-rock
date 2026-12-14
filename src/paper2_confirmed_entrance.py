"""Recheck near-vertical eligibility at the last observable entry station and refit on matched intervals."""

from bisect import bisect_left
from itertools import product
import warnings

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_dated_wob import dated_wob
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_directional_memory import OUT, KEYS, verify_pairs
from paper2_gao_full_benchmark import Benchmark, integrate
from paper2_graph_field_validation import prediction_row
from paper2_memory_factor_ablation import calibrate, MODS, rows as decay_rows
from paper2_relaxed_physics_law import region, with_wob
from paper2_start_pose_audit import previous_station
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_archive_source_check import load_alternatives
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics
from paper2_triassic_survey_attribution import poses_and_labels
from paper2_triassic_polar_graph import fit as polar_fit, rows as polar_rows


def rebuild(s,seq,lo,hi):
    profiles=[{**p,"lo":max(lo,p["lo"]),"hi":min(hi,p["hi"])} for p in s["profiles"] if min(hi,p["hi"])-max(lo,p["lo"])>1e-7]
    assert abs(sum(p["hi"]-p["lo"] for p in profiles)-(hi-lo))<1e-6
    cuts=sorted({lo,hi}|{p["MD"] for p in seq if lo<p["MD"]<hi}|{v for p in profiles for v in (p["lo"],p["hi"])})
    states=[legacy.interpolate_node(seq,md) for md in cuts]
    before=previous_station(seq,lo)
    q={**s,"start_MD_m":lo,"end_MD_m":hi,"length_m":hi-lo,"profiles":profiles,"initial_tangent_available_MD_m":before["MD"],
       "initial_tangent":legacy.tangent(before["DEVI"],before["AZIM"]),
       "true_EN_m":[states[-1][k]-states[0][k] for k in ("E","N")]}
    edges=[]
    for a,b in zip(states,states[1:]):
        ds=b["MD"]-a["MD"]
        ei,ea=legacy.bit_basis(a["t"])
        curv=(b["t"]-a["t"])/ds
        edges.append({"interval_id":s["interval_id"],"well":s["well"],"ds":ds,"normal":s["normal"],"t":a["t"],"ei":ei,
                      "ea":ea,"ki":ei@curv,"ka":ea@curv})
    return q,edges


def prepare(original,raw,flags,policy):
    data,edges,audit=[],[],[]
    for s in original:
        key=(s["source_file"],s["sheet"])
        if s["well_code"] in flags:
            key,= [k for k in raw if k[1]==s["sheet"] and "多点" in k[0] and legacy.strict.filewell(legacy.Path(k[0]))==s["well"]]
        seq=raw[key]
        lo,hi=s["start_MD_m"],s["end_MD_m"]
        pose=previous_station(seq,lo)
        if policy!="original" and pose["DEVI"]>3.+legacy.EPS:
            lo=next(p["MD"] for p in seq if lo<p["MD"]<=hi and p["valid"] and p["DEVI"]<=3.+legacy.EPS)
        last=seq[bisect_left([p["MD"] for p in seq],hi)]
        if policy=="inside_brackets" and last["DEVI"]>3.+legacy.EPS:
            hi=max(p["MD"] for p in seq if p["valid"] and p["MD"]<hi and p["DEVI"]<=3.+legacy.EPS)
        q,e=rebuild({**s,"source_file":key[0],"sheet":key[1]},seq,lo,hi)
        assert hi-lo>=30.-legacy.EPS and (policy=="original" or previous_station(seq,lo)["DEVI"]<=3.+legacy.EPS)
        data.append(q)
        edges.extend(e)
        audit.append({"interval":s["interval_id"],"source":key,"previous_MD":pose["MD"],"entry_prior_inc_deg":pose["DEVI"],
                      "old_MD":[s["start_MD_m"],s["end_MD_m"]],"new_MD":[lo,hi],"new_prior_inc_deg":previous_station(seq,lo)["DEVI"]})
    return data,edges,audit


def train_models(train,edges,tau):
    ids={s["interval_id"] for s in train}
    bench=Benchmark(train,[e for e in edges if e["interval_id"] in ids])
    shape=bench.select(bench.wells)["gao_eq12_any"]
    return {"gao_shape":shape,"gao_gain":bench.gain(bench.wells,shape),"decay_gains":calibrate(train,train,tau),
            "regional":region(train),"polar":polar_fit(train,tau)}


def predict(s,m,tau):
    b=m["regional"]
    vals=decay_rows(s,b,tau,m["decay_gains"])
    g,peak=integrate(s,m["gao_shape"],m["gao_gain"])
    baselines={"regional_mean":s["length_m"]*b,"entry_tangent":s["length_m"]*np.asarray(s["initial_tangent"][:2]),"gao_eq12":g,
               "gao_guard":s["length_m"]*b if peak>3. else g}
    vals.extend(prediction_row(n,s,v) for n,v in baselines.items())
    if s["surface_top"]==T:
        vals.extend(r for r in polar_rows(s,m["polar"]) if r["model"] in ("halfway/passive","updip/passive","sector/layer_rate"))
    return vals


def scores(rows):
    verify_pairs(rows)
    return {m["model"]:[m[k] for k in KEYS] for m in metrics(rows)}


def development(data,edges,folds,tau):
    out={}
    for mode,assignment in folds.items():
        points=[]
        for group in sorted(set(assignment.values())):
            train=[s for s in data if assignment[s["well_code"]]!=group]
            m=train_models(train,edges,tau)
            for s in data:
                if assignment[s["well_code"]]==group:
                    points.extend(predict(s,m,tau))
        full=[p for p in points if "/" not in p["model"]]
        out[mode]={"all":scores(full),"triassic":scores([p for p in points if p["layer"]==T]),"predictions":points}
    return out


def main():
    paths=(INPUT/"验证自然段与独立输入.json",FROZEN/"primary_逐条日志账本.json",
           RESEARCH/"stratified_knowledge_test/internal/summary.json",OUT/"joint_response.json",
           ARCHIVE/"archive_admission.json",NEW/"triassic_archive_source_check/internal/evidence.json",OUT/"dated_wob.json")
    original,logs,strata,joint,admission,evidence,dated=map(legacy.load,paths)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        _,raw=load_alternatives(original)
    tau=joint["tau_m"]
    codes={s["well_code"] for s in original}
    zones={x["well"]:x["zone"] for x in strata["source_checks"]}
    folds={"whole_well":{w:w for w in codes},"spatial":{w:zones[w] for w in codes}}
    labs={r["interval"]:r for r in evidence["intervals"]}
    variants={}
    for name,flags,policy in [("original",set(),"original"),("entry_confirmed",set(),"entry"),("inside_brackets",set(),"inside_brackets"),
                              ("w01_multipoint",{"W01"},"entry"),("w51_multipoint",{"W51"},"entry"),
                              ("both_multipoint",{"W01","W51"},"entry")]:
        data,edges,audit=prepare(original,raw,flags,policy)
        h=dated_wob(data,logs)
        data=[with_wob(s,h[s["interval_id"]]["wob_kN"]) for s in data]
        edges=[{**e,"wob":h[e["interval_id"]]["wob_kN"]} for e in edges]
        dev=development(data,edges,folds,tau)
        full=train_models(data,edges,tau)
        cells=[]
        for s in admission["admitted_intervals"]:
            uid=s["interval_id"]
            if uid not in labs:
                continue
            s=with_wob(s,dated["sets"]["archive"][uid]["wob_kN"])
            b,p=np.deg2rad([s["dip_deg"],s["down_dip_azimuth_deg"]])
            s["normal"]=[-np.sin(b)*np.sin(p),-np.sin(b)*np.cos(p),np.cos(b)]
            cells.append([predict({**s,"initial_tangent":v["tangent"],"true_EN_m":v["actual"]},full,tau)
                          for v in poses_and_labels(s,labs[uid])])
        cases=[]
        for idx in product(*(range(len(c)) for c in cells)):
            cases.append({"sources":idx,"scores":scores([r for c,i in zip(cells,idx) for r in c[i]])})
        variants[name]={"audit":audit,"length_m":sum(s["length_m"] for s in data),"development":dev,
                        "archive_cases":cases,"shared_fit":{"gamma":dict(zip(MODS,full["decay_gains"])),"gao_shape":full["gao_shape"],"gao_gain":full["gao_gain"]}}
    for mode,r in variants["original"]["development"].items():
        prev={m["model"]:m for m in joint["development"][mode]["metrics"]}
        for n,base in (("wob_dip","variable_decay"),("gao_eq12","gao_eq12"),("regional_mean","regional_mean")):
            assert np.allclose(r["all"][n],[prev[base][k] for k in KEYS],atol=1e-8)
    write_new(OUT/"confirmed_entry_and_development_surveys.json",{"scope":"Forecast-eligible 3-degree entry measured at or before the origin. The delayed start and optional conservative end preserve all 19 physical intervals. Two whole-well multipoint survey source sensitivities. Exact Gao force and all shared parameters are recalibrated for every development source scenario. Archive classic comparison here uses the shared all-layer calibration.",
              "variants":variants,"raw_source_hashes":{p:legacy.strict.sha(legacy.ROOT/p) for p in sorted({item["source"][0] for v in variants.values() for item in v["audit"]})},
              "sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in paths}})


if __name__=="__main__":
    main()

