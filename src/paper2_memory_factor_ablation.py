"""Test whether a variable decay length needs WOB and dip on matched records."""

from collections import Counter
from itertools import product

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_development_rolling_holdout import preceding_wob
from paper2_diary_layer_support import FROZEN
from paper2_directional_memory import OUT, GAINS, KEYS, verify_pairs
from paper2_drift_graph import STRIKE_SCALE
from paper2_graph_field_validation import prediction_row
from paper2_relaxed_physics_law import region, with_wob
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics
from paper2_triassic_survey_attribution import poses_and_labels


MODS = ("constant", "wob", "dip", "wob_dip")


def estimates(s, bg, tau, gains):
    h = np.asarray(s["initial_tangent"][:2])
    wob = s["profiles"][0]["wob"]/100.
    dip2 = np.sin(np.deg2rad(s["dip_deg"]))**2
    fade = dip2/(dip2+STRIKE_SCALE)
    factors = np.array([1., wob, fade, wob*fade])
    rates = 1./tau+gains*factors
    projected = -np.expm1(-rates*s["length_m"])/rates
    return s["length_m"]*bg + projected[:,None]*(h-bg)


def calibrate(sections, pool, tau):
    counts = Counter(s["well"] for s in sections)
    bg = {w:region([s for s in pool if s["well"] != w]) for w in counts}
    def losses(g):
        return sum(np.sum((estimates(s,bg[s["well"]],tau,g)-s["true_EN_m"])**2, axis=1)/counts[s["well"]]
                   for s in sections)
    loss = np.array([losses(g) for g in GAINS])
    return np.array(GAINS)[loss.argmin(axis=0)]


def rows(s, bg, tau, gains):
    return [prediction_row(k,s,v) for k,v in zip(MODS,estimates(s,bg,tau,gains))]


def assess(points, controls):
    primary = [r for r in controls if r["model"] == "both_background"]
    base = {(r["well"],r["interval"]):r for r in primary}
    for r in points:
        if r["model"] == "wob_dip":
            other = base[r["well"],r["interval"]]
            assert max(abs(r[k]-other[k]) for k in ("predicted_E_m","predicted_N_m")) < 1e-9
    points = points+[r for r in controls if r["model"] in ("frozen_candidate","gao_eq12","entry_tangent","regional_mean")]
    verify_pairs(points)
    def values(sample):
        return {r["model"]:[r[k] for k in KEYS] for r in metrics(sample)}
    wells = sorted({r["well"] for r in points})
    by_well = {w:values([r for r in points if r["well"] == w]) for w in wells}
    layer = {l:values([r for r in points if r["layer"] == l]) for l in sorted({r["layer"] for r in points})}
    # All models are defined for all directions on these cohorts.
    assert all(r["direction_abs_error_deg"] is not None for r in points)
    indices = np.random.default_rng(20261201).integers(len(wells),size=(5000,len(wells)))
    intervals = {}
    for n in (m for m in by_well[wells[0]] if m != "wob_dip"):
        a = np.array([by_well[w]["wob_dip"] for w in wells])
        b = np.array([by_well[w][n] for w in wells])
        def aggregate(v):
            return np.stack([np.sqrt(np.mean(v[...,0]**2,axis=-1)),np.mean(v[...,1],axis=-1)],axis=-1)
        differences = aggregate(a[indices])-aggregate(b[indices])
        intervals[n] = {"both_win_wells":sum(bool(np.all(i<j)) for i,j in zip(a,b)), "well_count": len(wells),
                        "paired_well_bootstrap_descriptive_95":np.quantile(differences,[.025,.975],axis=0).tolist()}
    return {"scores":values(points),"by_well":by_well,"by_layer":layer,"paired":intervals,"predictions":points}


def main():
    paths = (OUT/"validation.json", INPUT/"验证自然段与独立输入.json", FROZEN/"primary_逐条日志账本.json",
             ARCHIVE/"archive_admission.json", NEW/"triassic_archive_source_check/internal/evidence.json")
    report, sections, logs, admission, evidence = map(legacy.load,paths)
    tau = report["tau_m"]
    history = preceding_wob(sections,logs)
    training = [with_wob(s,history[s["interval_id"]]["wob_kN"]) for s in sections]
    development = {}
    for mode, ref in report["development"].items():
        fold = {r["well"]:r["fold"] for r in ref["predictions"]}
        fitted, points = {}, []
        for group in sorted(set(fold.values())):
            train = [s for s in training if fold[s["well_code"]] != group]
            gains = calibrate(train,train,tau)
            fitted[group] = dict(zip(MODS,gains))
            for s in training:
                if fold[s["well_code"]] == group:
                    points.extend(rows(s,region(train),tau,gains))
        development[mode] = {"fit":fitted,**assess(points,ref["predictions"])}
    record = {r["interval"]:r for r in evidence["intervals"]}
    train = [s for s in training if s["surface_top"] == T]
    gains = calibrate(train,training,tau)
    choices = []
    for s in admission["admitted_intervals"]:
        if s["interval_id"] in record:
            r = record[s["interval_id"]]
            s = with_wob(s,r["prior_daily_wob"]["wob_kN"])
            choices.append([rows({**s,"initial_tangent":opt["tangent"],"true_EN_m":opt["actual"]},
                                 region(training),tau,gains) for opt in poses_and_labels(s,r)])
    cells = report["archive"]["cells"]
    cases = []
    for index in product(*(range(len(c)) for c in cells)):
        candidates = [r for i,c in zip(index,choices) for r in c[i]]
        controls = [r for i,c in zip(index,cells) for r in c[i]["rows"]]
        cases.append({"sources":index,**assess(candidates,controls)})
    write_new(OUT/"factor_ablation.json", {"tau_m":tau,"archive_gain_per_m":dict(zip(MODS,gains)),
              "development":development,"archive":cases,"sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in paths}})


if __name__ == "__main__":
    main()

