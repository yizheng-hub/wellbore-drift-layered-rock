"""Compare sparse and EqGPT-style historical wellbore residual proposals."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from paper2_exit_amplitude_replay_20261202 import BASE, LOGS, OUT, ROOT, by_interval, digest, feature_index, read, record, scores, vector
from paper2_blind_validation import write_new
from paper2_exit_baselines_20261202 import PATHS, design_values, fit_earlier
from paper2_exit_bearing_rotation_20261202 import LOCAL_API
from paper2_exit_rotation_nested_20261202 import SPUD_DAYS, sections_and_edges
from paper2_full_exit_linear_force_20261202 import HORIZONTAL_LIMIT, OUTPUT as PHYSICS
from paper2_offset_log_path_rate_20261203 import active_logs
from paper2_signed_bedding_residual_20261203 import local_frame

LOCK = ROOT / "tools/paper2_eqgpt_gao_residual_lock_20261203.json"
CHOICE = OUT / "eqgpt_gao_residual_choice_20261203.json"
OUTPUT = OUT / "eqgpt_gao_residual_20261203.json"
CONTROLS = ("gao_exact", "entry", "regional", "project_region_exact")


def propose(lock):
    keys = lock["feature_order"]
    schema = {"type":"object","properties":{"supports":{"type":"array","minItems":3,"maxItems":3,
              "items":{"type":"array","minItems":1,"maxItems":2,"items":{"type":"string","enum":keys}}}},
              "required":["supports"],"additionalProperties":False}
    prompt = ("Propose three distinct, small feature supports for an additive two-component residual to a "
              "physics ground model of near-vertical whole-layer wellbore drift. Both signed outputs use "
              "the same support, with independently fitted coefficients. The features are: constant offset; "
              "gao_rate = previously predicted drift magnitude per metre; planned_length = the prior predicted "
              "thickness in km; bedding_coherence = same-layer donor dip azimuth consistency; GR_contrast and "
              "DT_contrast = dimensionless local-versus-regional offsets of historical GR or sonic dispersion; "
              "K1KP_contrast = local-versus-regional relative lower-Cretaceous subunit footage. Return JSON only. "
              "Each support is an array of one or two distinct exact feature names; use realistic engineering "
              "judgment. There are no field observations, performance scores, coefficients, or target identities.")
    with urlopen(LOCAL_API + "/tags",timeout=10) as r:
        fingerprint = next(m["digest"] for m in json.load(r)["models"] if m["name"] == lock["model"])
    payload = dict(model=lock["model"], prompt=prompt, format=schema, think=False, stream=False,
                   options=dict(seed=lock["seed"],temperature=0.,num_predict=260))
    request = Request(LOCAL_API + "/generate",data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=120) as r:
        response = json.load(r)
    proposals = json.loads(response["response"])["supports"]
    menu = [tuple(sorted(keys.index(term) for term in pair)) for pair in proposals]
    assert len(set(menu)) == lock["proposal_budget"] and all(len(set(g)) == len(g) <= 2 for g in menu)
    write_new(CHOICE,dict(lock_sha256=digest(LOCK),model_digest=fingerprint,payload=payload,
                          response=response,menu=menu))
    print(menu)


def row_features(gao, length, coherence, log):
    names = ("gamma_contrast", "sonic_contrast", "cretaceous_structure")
    return np.array([1., np.linalg.norm(gao)*100./length, length/1000., coherence-0.5,
                     *(log[x]["z"] if log[x]["supported"] else 0. for x in names)])


def coefficients(rows, support, lock, sparse=False, minimum=None):
    groups = Counter(r["well"] for r in rows)
    minimum = lock["minimum_final_wells"] if minimum is None else minimum
    result = np.zeros((len(lock["feature_order"]),2))
    if len(groups) < minimum or not support:
        return result
    x = np.array([r["features"] for r in rows])
    y = np.array([r["residual"] for r in rows])
    w = np.sqrt(np.array([1./groups[r["well"]] for r in rows]))
    active = [j for j in support if len({r["well"] for r in rows if abs(r["features"][j])>1.e-10}) >= minimum]
    while active:
        a = x[:,active] * w[:,None]
        standard = np.sqrt(np.sum(a*a,axis=0) / np.sum(w*w))
        z = a / standard
        b = np.linalg.solve(z.T @ z + lock["ridge"]*np.eye(len(active)), z.T @ (w[:,None]*y))
        retained = [j for j,c in zip(active,b,strict=True) if np.linalg.norm(c)>=lock["stlsq_threshold_m_per_100m"]]
        if not sparse or retained == active:
            result[active] = b / standard[:,None]
            break
        active = retained
    return result


def select_structure(rows, menu, scores_by_support, lock):
    scored = [(scores_by_support[g],len(g),g) for g in menu if scores_by_support[g] is not None]
    if not scored:
        return (), coefficients(rows,(),lock)
    _, _, support = min(scored)
    return support, coefficients(rows,support,lock)


def rank_supports(rows, finished, dated, library, lock):
    result = {}
    for support in library:
        errors = []
        for well in sorted({r["well"] for r in rows}):
            train = [r for r in rows if r["well"] != well and
                     (not dated or finished[r["well"]] < SPUD_DAYS[well])]
            minimum = lock["minimum_validation_wells"]
            if len({r["well"] for r in train}) < minimum:
                continue
            model = coefficients(train,support,lock,minimum=minimum)
            validation = [r for r in rows if r["well"] == well]
            errors.append(np.mean([np.sum((r["features"] @ model - r["residual"])**2) for r in validation]))
        result[support] = float(np.mean(errors)) if errors else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propose",action="store_true")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args = parser.parse_args()
    lock = read(LOCK)
    if args.propose:
        propose(lock)
        return
    choice, physics, baseline, logs = map(read,(CHOICE,PHYSICS,BASE,LOGS))
    assert choice["lock_sha256"] == digest(LOCK)
    llm_menu = tuple(map(tuple,choice["menu"]))
    library = ((), *combinations(range(len(lock["feature_order"])),1),
               *combinations(range(len(lock["feature_order"])),2))
    rng = np.random.default_rng(lock["seed"])
    stratified = {k:[g for g in library if len(g)==k] for k in (1,2)}
    sizes = Counter(map(len,llm_menu))
    random_menus = [tuple(g for k,n in sorted(sizes.items()) for j in rng.choice(len(stratified[k]),n,replace=False)
                          for g in (stratified[k][j],)) for _ in range(lock["matched_random_menus"])]
    sections, edges, loads = sections_and_edges()
    record_logs = feature_index(logs["natural"],"whole_well")
    finished = {k:v["last_drilling_day"] for k,v in baseline["natural"]["drilling_report_spans"].items()}
    fits, fitted_samples, cases = {}, {}, {}
    cohorts = (("closed","closed","whole_well",physics["closed"]),
               ("closed_spatial","closed","spatial",physics["closed_spatial"]),
               *((f"natural_{mode}","natural",mode,values) for mode,values in physics["natural"].items()))
    for cohort, scope, mode, stages in cohorts:
        target_logs = feature_index(logs["closed_layer" if scope=="closed" else "natural"],"whole_well")
        natural = baseline["natural"][mode]
        for stage in lock["stage_policy"]:
            dated = stage=="design_earlier"
            source = stages[stage]
            grouped = by_interval(source["rows"])
            lengths = baseline[scope]["lengths_m"]
            points, audit = [], {}
            for uid, info in source["inputs"].items():
                group = info["fold"]
                fold = natural[stage]["folds"][group]
                key = (mode, stage, group)
                zone = group if mode=="spatial" else None
                cutoff = min(SPUD_DAYS[w] for w in fold["test"]) if dated else None
                train = set(fold["train"])
                assert train.isdisjoint(fold["test"])
                if dated:
                    assert all(finished[w] < cutoff for w in train)
                donors = [s for s in sections if s["well"] in train]
                if key not in fitted_samples:
                    sample = []
                    for s in donors:
                        well, layer = s["well"],s["surface_top"]
                        inner = train-{well}
                        if dated:
                            inner = {w for w in inner if finished[w] < SPUD_DAYS[well]}
                        earlier = [v for v in donors if v["well"] in inner]
                        frame, coherence, _ = local_frame(layer,earlier)
                        if frame is None:
                            continue
                        tau = fold["gao_fit"]["tau_m"]
                        cache = (tuple(sorted(inner)),tau)
                        if cache not in fits:
                            fits[cache] = fit_earlier(earlier,edges,tau)
                        baseline_g, trace = design_values(layer,earlier,loads,fits[cache])
                        length = trace["length_hat_m"]
                        off = active_logs(record_logs[s["interval_id"]],logs["donor_sources"],zone,
                                          SPUD_DAYS[well] if dated else None)
                        residual = frame.T @ (np.asarray(s["true_EN_m"])/s["length_m"]-baseline_g["gao"]/length)*100.
                        sample.append(dict(well=well,interval=s["interval_id"],other_wells=sorted(inner),
                                           features=row_features(baseline_g["gao"],length,coherence,off).tolist(),
                                           residual=residual.tolist(),offsets=off))
                    internal = rank_supports(sample,finished,dated,library,lock)
                    menus = {"eqgpt_style":llm_menu, "all_subsets":library,
                             **{f"random_{i:02d}":m for i,m in enumerate(random_menus)}}
                    models = {k:select_structure(sample,m,internal,lock) for k,m in menus.items()}
                    models["stlsq"] = ((),coefficients(sample,range(len(lock["feature_order"])),lock,sparse=True))
                    fitted_samples[key] = sample, models, internal
                sample, models, _ = fitted_samples[key]
                ref = grouped[uid]["gao_exact"]
                gao = vector(ref,"predicted")
                frame, coherence, frame_wells = local_frame(ref["layer"],donors)
                length = info["planned_length_m"]
                off = active_logs(target_logs[uid],logs["donor_sources"],zone,cutoff)
                x = row_features(gao,length,coherence,off) if length and frame is not None else None
                audit[uid] = dict(fold=group,cutoff=cutoff,planned_length_m=length,frame_wells=frame_wells,
                                  target_offsets=off,features=x.tolist() if x is not None else None,
                                  calibration_wells=sorted({r["well"] for r in sample}))
                for name, (_, model) in models.items():
                    predicted = gao
                    if x is not None:
                        move = length*frame@(x@model)/100.
                        if np.linalg.norm(move)>0.:
                            point = gao + move
                            size = np.linalg.norm(point)
                            predicted = point * min(1.,length*HORIZONTAL_LIMIT/size) if size else point
                    points.append(record(name,ref,predicted))
                points.extend(grouped[uid][model].copy() for model in CONTROLS)
            metrics = scores(points,lengths)
            random_names = [k for k in metrics if k.startswith("random_")]
            random_mean = {k:float(np.mean([metrics[m][k] for m in random_names])) for k in ("joint_count","vector_RMSE_m")}
            cases[cohort+"/"+stage] = dict(metrics=metrics,random_mean=random_mean,rows=points,inputs=audit)
            print(cohort,stage,{k:(metrics[k]["joint_count"],round(metrics[k]["vector_RMSE_m"],3))
                                for k in ("gao_exact","stlsq","all_subsets","eqgpt_style")},random_mean)
    sources = (LOCK,CHOICE,PHYSICS,BASE,LOGS,PATHS["natural"],PATHS["wob"],Path(__file__))
    detail = {"/".join(k):dict(rows=v[0],models={n:dict(support=g,coefficients=m.tolist())
              for n,(g,m) in v[1].items()},scores={str(g):s for g,s in v[2].items()}) for k,v in fitted_samples.items()}
    write_new(args.output,dict(sha256={p.name:digest(p) for p in sources},calibration=detail,cases=cases))


if __name__=="__main__":
    main()
