"""Separate local up-dip alignment from a field-wide compass preference in Triassic sections."""

from collections import defaultdict
from itertools import permutations, product

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_directional_memory import OUT
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE, NEW, T
from paper2_triassic_survey_attribution import poses_and_labels


def angle(v):
    return float(np.rad2deg(np.arctan2(v[0],v[1]))%360.)


def diff(a,b):
    return (np.asarray(a)-b+180.)%360.-180.


def mean_angle(degrees):
    x=np.deg2rad(degrees)
    return angle([np.sin(x).mean(),np.cos(x).mean()])


def assemble(s):
    return {"well":s["well_code"],"interval":s["interval_id"],"up":(s["down_dip_azimuth_deg"]+180.)%360.,
            "entry":angle(s["initial_tangent"][:2]),"observed":angle(s["true_EN_m"])}


def train_reference(rows):
    bywell=defaultdict(list)
    for r in rows:
        bywell[r["well"]].append(r)
    compass=mean_angle([mean_angle([r["observed"] for r in rs]) for rs in bywell.values()])
    offset=mean_angle([mean_angle([diff(r["observed"],r["up"]) for r in rs]) for rs in bywell.values()])
    return compass,float(diff(offset,0.))


def diagnostic(training,testing,holdout):
    rows=[]
    for r in testing:
        train=[s for s in training if not holdout or s["well"]!=r["well"]]
        compass,offset=train_reference(train)
        pred={"raw_updip":r["up"],"regional_bearing":compass,"updip_with_training_offset":r["up"]+offset,"entry":r["entry"]}
        rows.append({**r,"predicted_deg":pred,"error_deg":{k:abs(float(diff(r["observed"],p))) for k,p in pred.items()}})
    wells=sorted({r["well"] for r in rows})
    return {"well_count":len(wells),"sections":len(rows),"within_45deg_updip":sum(bool(abs(diff(r["observed"],r["up"]))<=45.) for r in rows),
            "within_45deg_of_compass":sum(r["error_deg"]["regional_bearing"]<=45. for r in rows),
            "equal_well_MAE_deg":{k:float(np.mean([np.mean([r["error_deg"][k] for r in rows if r["well"]==w]) for w in wells]))
                                  for k in rows[0]["error_deg"]},"rows":rows}


def permuted_alignment(groups):
    # Rotate assignment of the whole-well T direction; the two archived W11 segments stay together.
    stats=[]
    for cohort in groups:
        wells=sorted({r["well"] for r in cohort})
        dirs=[next(r["up"] for r in cohort if r["well"]==w) for w in wells]
        for w,d in zip(wells,dirs):
            assert all(abs(diff(r["up"],d))<1e-7 for r in cohort if r["well"]==w)
        raw=[[r["observed"] for r in cohort if r["well"]==w] for w in wells]
        stats.append([(sum(float(np.mean(abs(diff(obs,p)))) for obs,p in zip(raw,order)),len(wells)) for order in permutations(dirs)])
    values=np.array([sum(x[0] for x in chosen)/sum(x[1] for x in chosen) for chosen in product(*stats)])
    return {"local_updip_MAE_deg":values[0],"mean_permuted_MAE_deg":values.mean(),
            "local_minus_permuted_mean_deg":values[0]-values.mean(),"one_sided_exact_tail":float(np.mean(values<=values[0]+1e-9)),
            "assignments":len(values)}


def main():
    paths=(INPUT/"验证自然段与独立输入.json",ARCHIVE/"archive_admission.json",NEW/"triassic_archive_source_check/internal/evidence.json")
    train,admit,observed=map(legacy.load,paths)
    training=[assemble(s) for s in train if s["surface_top"]==T]
    lookup={s["interval"]:s for s in observed["intervals"]}
    cells=[]
    for s in admit["admitted_intervals"]:
        if s["interval_id"] in lookup:
            cells.append([assemble({**s,"initial_tangent":p["tangent"],"true_EN_m":p["actual"]})
                          for p in poses_and_labels(s,lookup[s["interval_id"]])])
    cases=[]
    for idx in product(*(range(len(v)) for v in cells)):
        targets=[v[i] for v,i in zip(cells,idx)]
        drop={w:permuted_alignment([[r for r in v if r["well"]!=w] for v in (training,targets)])
              for w in sorted({r["well"] for r in training+targets})}
        cases.append({"sources":idx,"archive":diagnostic(training,targets,False),"combined_blocked_permutation":permuted_alignment([training,targets]),
                      "same_statistic_removing_one_well":drop})
    write_new(OUT/"triassic_updip_vs_compass.json",{"scope":"Fixed up-dip sector +/-45 degrees. Held-well compass direction and bedding-frame offset use only training bearings. Exact permutation exchanges T up-dip directions among wells within development and archive groups. The archive is retrospective.",
            "development":diagnostic(training,training,True),"training_only_global_bearing_and_offset":train_reference(training),
            "survey_combinations":cases,"sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in paths}})


if __name__=="__main__":
    main()

