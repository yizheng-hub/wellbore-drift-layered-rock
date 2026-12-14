"""Fit a horizontal drift law with entrance-state decay and bedding forcing."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import lsq_linear

import paper2_classical_adaptation_20261023 as legacy
from paper2_attitude_transfer_replay import interval_labels, replay_inputs
from paper2_blind_validation import write_new
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_graph_field_validation import prediction_row, regional_rate
from paper2_natural_cohort_benchmarks import support
from paper2_natural_cohort_relaxation import choose, groups_to_splits, serial
from paper2_stratified_drift_discovery import INPUT, entry_basis, length_moments, tangent_disp
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics


GRAPHS = {"relaxed_strike": (1,), "relaxed_normal_strike": (0,1)}


def region(samples):
    return regional_rate(sorted({s["well"] for s in samples}), samples)


def damped_moment(section, tau):
    if tau == 0.:
        return 0.
    if np.isinf(tau):
        return length_moments(section)[1]
    end = section["end_MD_m"]
    return sum((p["wob"]/100.)*tau*((p["hi"]-p["lo"])-tau*np.exp(-(end-p["hi"])/tau)
               *(-np.expm1(-(p["hi"]-p["lo"])/tau))) for p in section["profiles"])


def exact_prediction(section, background, tau, force):
    velocity = np.asarray(section["initial_tangent"][:2])
    position = np.zeros(2)
    maximum = np.linalg.norm(velocity)
    for record in section["profiles"]:
        ds = record["hi"]-record["lo"]
        response = (record["wob"]/100.)*force
        if tau == 0.:
            velocity = background
            position += velocity*ds
        elif np.isinf(tau):
            position += velocity*ds+.5*response*ds**2
            velocity = velocity+response*ds
        else:
            target = background+tau*response
            prop = -np.expm1(-ds/tau)
            position += velocity*ds+(target-velocity)*(ds-tau*prop)
            velocity = velocity+(target-velocity)*prop
        maximum = max(maximum, np.linalg.norm(velocity))
    return position, maximum


def fit_model(train, terms, tau, pool):
    counts = Counter(s["well"] for s in train)
    matrix, rhs = [], []
    for s in train:
        other = [q for q in pool if q["well"] != s["well"]]
        b = region(other)
        weight = 1/np.sqrt(counts[s["well"]])
        zero = exact_prediction(s, b, tau, np.zeros(2))[0]
        matrix.append(weight*damped_moment(s, tau)*entry_basis(s)[list(terms), :2].T)
        rhs.append(weight*(np.asarray(s["true_EN_m"])-zero))
    x, y = np.vstack(matrix), np.concatenate(rhs)
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale < 1e-12):
        return np.zeros(len(terms))
    upper = [0. if j == 1 else np.inf for j in terms]
    result = lsq_linear(x/scale, y, bounds=([-np.inf]*len(terms), upper), method="bvls")
    if not result.success:
        raise ValueError("Physics calibration did not converge")
    return result.x/scale


def compare(train, targets, tau, pool=None):
    pool = train if pool is None else pool
    bg = region(pool)
    fitted = {name: fit_model(train, terms, tau, pool) for name, terms in GRAPHS.items()}
    rows = []
    for s in targets:
        base = exact_prediction(s, bg, tau, np.zeros(2))[0]
        values = {"relaxation": (base, False), "entry_tangent": (tangent_disp(s), False),
                  "regional_mean": (s["length_m"]*bg, False)}
        for name, terms in GRAPHS.items():
            direction = fitted[name]@entry_basis(s)[list(terms), :2]
            position, peak = exact_prediction(s, bg, tau, direction)
            if not np.allclose(position, base+damped_moment(s, tau)*direction, atol=1e-8, rtol=0.):
                raise ValueError("Exact recurrence disagrees with the force kernel integral")
            outside = bool(peak > np.sin(np.deg2rad(3.)))
            values[name] = (base if outside else position, outside)
        rows.extend({**prediction_row(name, s, v), "fallback": fallback} for name, (v,fallback) in values.items())
    return rows, {name: q.tolist() for name,q in fitted.items()}


def archive_sensitivity(target, train, pool, tau, evidence):
    by_id = {r["interval"]: r for r in evidence["intervals"]}
    choices, prior = [], []
    for section in target:
        row = by_id[section["interval_id"]]
        versions = [section]
        for alternate in row["alternate_sources"]:
            source, = [r for r in alternate["alternate_input_and_label"] if r["model"] == "entry_tangent"]
            h = np.asarray([source["predicted_E_m"], source["predicted_N_m"]])/section["length_m"]
            versions.append({**section, "initial_tangent": np.r_[h, np.sqrt(1.-h@h)], "true_EN_m": alternate["actual_EN_m"]})
        choices.append([compare(train, [s], tau, pool)[0] for s in versions])
        wob = row["prior_daily_wob"]["wob_kN"]
        prior.append({**section, "profiles": [{**x, "wob": wob} for x in section["profiles"]]})
    stats = []
    for q in product(*choices):
        a = {x["model"]: x for x in metrics([r for case in q for r in case])}
        stats.append([a["relaxed_strike"][k]-a["regional_mean"][k] for k in ("vector_RMSE_m", "matched_azimuth_MAE_deg")])
    values = np.array(stats)
    return {"survey_combinations": len(values), "both_better_than_regional": int(np.sum(np.all(values < 0, axis=1))),
            "delta_range_vs_regional": np.stack((values.min(axis=0), values.max(axis=0))).tolist(),
            "prior_daily_wob_metrics": metrics(compare(train, prior, tau, pool)[0])}


def with_wob(s, wob):
    return {**s, "profiles": [{**p, "wob": wob} for p in s["profiles"]]}


def preceding_wob_case(train, target, all_dev, tau, summary, evidence):
    previous = {r["well"]: r for r in summary["triassic_hypothesis"]["previous_daily_wob_sources"]}
    audit = {r["interval"]: r["prior_daily_wob"] for r in evidence["intervals"]}
    refit = [with_wob(s, previous[s["well_code"]]["wob_kN"]) for s in train]
    test = [with_wob(s, audit[s["interval_id"]]["wob_kN"]) for s in target]
    rows, fit = compare(refit, test, tau, all_dev)
    return {"development_drilling_records": list(previous.values()), "calibration_per_m": fit, "metrics": metrics(rows), "predictions": rows}


def boundary_case(train, all_dev, tau, layers, labels, log):
    labels, names, nodes = interval_labels(labels)
    by_id = {r["record_id"]: r for r in legacy.load(log)}
    atoms = defaultdict(list)
    for a in legacy.csv(FROZEN/"primary_工况区间.csv"):
        atoms[a["well"]].append(a)
    for values in atoms.values():
        values.sort(key=lambda a: a["start_MD_m"])
    geometry = {g["well_code"]: g["geometry_estimates"] for g in layers["target_geometry"] if g["layer"] == T}
    targets = defaultdict(list)
    for p in [s for s in labels if s["surface_top"] == T]:
        well = p["well_code"]
        for name, g in geometry[well].items():
            s = replay_inputs(p, nodes, atoms, by_id, names[well], g)
            targets[name].append({**s, **p, "dip_deg": g["dip_deg"], "down_dip_azimuth_deg": g["down_dip_deg"],
                                  "start_MD_m": p["MD_start_m"], "end_MD_m": p["MD_end_m"]})
    return {name: metrics(compare(train, sections, tau, all_dev)[0]) for name, sections in targets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = FROZEN/"primary_连续自然段.csv"
    src = INPUT/"验证自然段与独立输入.json"
    prior = RESEARCH/"stratified_knowledge_test/internal/summary.json"
    audit = NEW/"gao_full_benchmark/internal/comparison.json"
    admit = ARCHIVE/"archive_admission.json"
    observations = NEW/"triassic_archive_source_check/internal/evidence.json"
    geometry = RESEARCH/"attitude_transfer/internal/geometry_audit.json"
    boundary = RESEARCH/"field_operations/internal/diary_layer_check.json"
    log = FROZEN/"primary_逐条日志账本.json"
    development, geo, benchmarks, archive, labels = map(legacy.load, (src, prior, audit, admit, observations))
    runs = [r for r in legacy.csv(raw) if r["length_m"] >= 30-legacy.EPS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sources, _ = legacy.raw_nodes(runs)
    history = {h: support(runs, sources, size)[0] for h,size in (("full_run", None), ("100m", 100))}
    controls = {"whole_well": (benchmarks["field_all"]["predictions"], {"gao_eq12_any", "gao_eq12_any_guard", "current_formula"}),
                "spatial": (geo["protocols"]["structural_spatial_proxy"]["predictions"], {"gao_calibrated", "integrated_normal_strike"})}
    zones = {s["well"]: s["zone"] for s in geo["source_checks"]}
    result = {}
    for mode, code in (("whole_well", {s["well"]: s["well_code"] for s in development}),
                       ("spatial", {s["well"]: zones[s["well_code"]] for s in development})):
        rows, details = [], []
        for name, train_w, held_w in groups_to_splits(code):
            damping = choose({h: [s for s in p if s["well"] not in held_w] for h,p in history.items()})
            train = [s for s in development if s["well"] in train_w]
            target = [s for s in development if s["well"] in held_w]
            tests, fit = compare(train, target, damping[0])
            rows.extend(tests)
            details.append({"holdout": name, **serial(damping), "geological_coefficients_per_m": fit})
        raw_controls, names = controls[mode]
        ids = {(s["well_code"],s["interval_id"].split(":")[-1]):s["interval_id"] for s in development}
        rows.extend({**r, "interval": ids[r["well"],r["interval"].split(":")[-1]]} for r in raw_controls if r["model"] in names)
        result[mode] = {"metrics": metrics(rows), "fit": details, "predictions": rows}
    actual = {p["interval"]:p["actual_EN_m"] for p in labels["intervals"]}
    target = [{**s, "true_EN_m": actual[s["interval_id"]]} for s in archive["admitted_intervals"] if s["interval_id"] in actual]
    omit = {s["well"] for s in target}
    damping = choose({h: [s for s in p if s["well"] not in omit and s["well_code"] not in {"W22", "W40", "W46"}]
                      for h,p in history.items()})
    calibration = [s for s in development if s["surface_top"] == T]
    rows, fit = compare(calibration, target, damping[0], development)
    rows.extend(r for r in benchmarks["archive_configuration_unknown"]["predictions"]
                if r["model"] in {"gao_eq12_any", "frozen_strike"})
    result["archive"] = {"metrics": metrics(rows), "fit": serial(damping), "geological_coefficients_per_m": fit, "predictions": rows,
                         "sensitivity": archive_sensitivity(target, calibration, development, damping[0], labels)}
    result["preceding_wob_calibration"] = preceding_wob_case(calibration, target, development, damping[0], geo, labels)
    result["boundary_proxies"] = boundary_case(calibration, development, damping[0], legacy.load(geometry), legacy.load(boundary), log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Exploratory exact horizontal linear model, momentarily frozen entrance geometry and reported WOB. Physical wells are held out from damping and geology fits.",
                            "design": "d h/d MD = (regional_h - h)/tau + (WOB/100 kN)*(k_N*f_N(t0)+k_S*f_S(t0)); prediction is the integral of h.",
                            "fits": result, "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p)
                                  for p in (raw, src, prior, audit, admit, observations, geometry, boundary, log)}})


if __name__ == "__main__":
    main()
