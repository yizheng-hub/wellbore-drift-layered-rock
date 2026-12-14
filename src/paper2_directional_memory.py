"""Compare passive bedding-direction damping graphs using the same wells and surveys."""

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_development_rolling_holdout import preceding_wob
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_drift_graph import STRIKE_SCALE, strike
from paper2_gao_full_benchmark import integrate
from paper2_graph_field_validation import prediction_row
from paper2_relaxed_physics_law import region, with_wob
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, metrics
from paper2_triassic_survey_attribution import poses_and_labels, predict_frozen
from paper2_horizon_candidate_trial import PRIMARY


OUT = NEW/"directional_memory/internal"
GRAPHS = tuple(a+"_"+r for a in ("strike", "dip", "both") for r in ("zero", "background"))
GAINS = (0., *(1./x for x in (3200, 1600, 800, 400, 200, 100, 50, 25)))
KEYS = ("vector_RMSE_m", "matched_azimuth_MAE_deg")


def displacement(s, bg, graph, gain, tau):
    """Exact integral in an orthonormal bedding frame for a constant planned WOB."""
    axis, target = graph.split("_")
    u = strike(s["down_dip_azimuth_deg"])[:2]
    basis = np.array([u, [-u[1], u[0]]])
    horizontal = basis @ s["initial_tangent"][:2]
    base = basis @ bg
    dip2 = np.sin(np.deg2rad(s["dip_deg"]))**2
    added = gain * (s["profiles"][0]["wob"]/100.) * dip2/(dip2+STRIKE_SCALE)
    mask = np.array([axis != "dip", axis != "strike"])
    rate = 1./tau+mask*added
    equilibrium = base if target == "background" else base/(tau*rate)
    length = s["length_m"]
    return basis.T @ (equilibrium*length+(horizontal-equilibrium)*(-np.expm1(-rate*length))/rate)


def fit(sections, pool, tau):
    counts = Counter(s["well"] for s in sections)
    rates = {w: region([s for s in pool if s["well"] != w]) for w in counts}
    result = {}
    for graph in GRAPHS:
        def loss(gain):
            return sum(np.sum((displacement(s, rates[s["well"]], graph, gain, tau)-s["true_EN_m"])**2)
                       /counts[s["well"]] for s in sections)
        result[graph] = min(GAINS, key=loss)
    return result


def rows(s, bg, fitted, tau):
    return [prediction_row(g, s, displacement(s, bg, g, fitted[g], tau)) for g in GRAPHS]


def compare(points, refs):
    stats = {s["model"]: s for s in metrics(points)}
    return {g: {"delta_to_best_baseline_by_metric": [stats[g][k]-min(stats[n][k] for n in refs) for k in KEYS],
                "against": {n: [stats[g][k]-stats[n][k] for k in KEYS] for n in refs}}
            for g in GRAPHS}


def validate(training, controls, zones, tau):
    output = {}
    for mode, folds in controls["cases"].items():
        points = list(folds["by_fixed_endpoint"]["original"]["predictions"])
        fits = {}
        for fold in folds["fits"]:
            group = fold["held_group"]
            def label(s):
                return s["well_code"] if mode == "whole_well" else zones[s["well_code"]]
            train = [s for s in training if label(s) != group]
            held = [s for s in training if label(s) == group]
            params = fit(train, train, tau)
            fits[group] = params
            for s in held:
                points.extend({**r, "fold": group} for r in rows(s, region(train), params, tau))
        verify_pairs(points)
        output[mode] = {"fits": fits, "metrics": metrics(points), "predictions": points,
                        "contrasts": compare(points, ("frozen_candidate", "regional_mean", "entry_tangent",
                                                     "horizon_without_bedding", "gao_eq12", "gao_eq12_guard"))}
    return output


def verify_pairs(points):
    keys = {(r["well"], r["interval"]) for r in points}
    for name in {r["model"] for r in points}:
        items = [r for r in points if r["model"] == name]
        assert len(items) == len(keys) and {(r["well"],r["interval"]) for r in items} == keys
    for interval in keys:
        assert len({(r["actual_E_m"],r["actual_N_m"]) for r in points
                    if (r["well"],r["interval"]) == interval}) == 1


def archive(training, admission, evidence, lock, classical):
    index = {r["interval"]: r for r in evidence["intervals"]}
    train = [s for s in training if s["surface_top"] == T]
    fitted, bg = fit(train, training, lock["tau_m"]), region(training)
    assert np.allclose(bg, lock["base"]["base_lock"]["models"]["regional_mean_drift"]["rate_EN"])
    cells = []
    for s in admission["admitted_intervals"]:
        if s["interval_id"] not in index:
            continue
        record = index[s["interval_id"]]
        s = with_wob(s, record["prior_daily_wob"]["wob_kN"])
        versions = []
        for opt in poses_and_labels(s, record):
            q = {**s, "initial_tangent": opt["tangent"], "true_EN_m": opt["actual"]}
            beta, phi = np.deg2rad([s["dip_deg"], s["down_dip_azimuth_deg"]])
            q["normal"] = [-np.sin(beta)*np.sin(phi), -np.sin(beta)*np.cos(phi), np.cos(beta)]
            base = predict_frozen(q, opt["tangent"], bg, lock["tau_m"], lock["k_per_m"][PRIMARY])
            gao, peak = integrate(q, classical["gao_shape"], classical["gao_gain"])
            base.update(gao_eq12=gao, gao_eq12_guard=base["regional_mean"] if peak > 3. else gao,
                        layer_mean=q["length_m"]*np.asarray(lock["base"]["triassic_rate_EN"]))
            points = rows(q, bg, fitted, lock["tau_m"])+[prediction_row(k,q,v) for k,v in base.items()]
            versions.append({"source": [opt["file"],opt["sheet"]], "rows": points})
        cells.append(versions)
    refs = ("frozen_candidate","regional_mean","entry_tangent","horizon_without_bedding","gao_eq12","gao_eq12_guard","layer_mean")
    cases = []
    for combination in product(*(range(len(c)) for c in cells)):
        points = [r for cell, i in zip(cells, combination) for r in cell[i]["rows"]]
        verify_pairs(points)
        cases.append({"sources": combination,"metrics": metrics(points),"contrasts": compare(points,refs)})
    return {"fits": fitted,"cells": cells,"source_combinations": cases}


def main():
    paths = (INPUT/"验证自然段与独立输入.json",FROZEN/"primary_逐条日志账本.json",
             RESEARCH/"stratified_knowledge_test/internal/summary.json",
             NEW/"entry_and_survey/internal/rolling_development_holdout.json", ARCHIVE/"archive_admission.json",
             NEW/"triassic_archive_source_check/internal/evidence.json",NEW/"horizon_candidate_trial/internal/model_lock.json",
             NEW/"entry_and_survey/internal/entry_history.json")
    sections, logs, geo, controls, admission, evidence, lock, history = map(legacy.load, paths)
    prior = preceding_wob(sections, logs)
    training = [with_wob(s,prior[s["interval_id"]]["wob_kN"]) for s in sections]
    tau = lock["tau_m"]
    zones = {s["well"]: s["zone"] for s in geo["source_checks"]}
    hold = validate(training, controls, zones, tau)
    archived = archive(training, admission, evidence, lock, history["archive"]["fit"])
    proposals = [OUT/f"proposal_{seed}.json" for seed in (314,527,803)]
    choices = [legacy.load(p)["choice"]["graph"] for p in proposals]
    for test in [*hold.values(), *archived["source_combinations"]]:
        scores = {r["model"]: r for r in test["metrics"]}
        mean = np.mean([[scores[g][k] for k in KEYS] for g in GRAPHS], axis=0)
        test["LLM_minus_uniform_single_graph"] = [[scores[g][k]-m for k,m in zip(KEYS,mean)] for g in choices]
    write_new(OUT/"validation.json", {"scope": "Retrospective known wells. One nonnegative coefficient per graph, fitted on training wells. Primary archive uses index zero for every survey. Each LLM seed nominated one graph before evaluation, compared with the exact uniform single-graph expectation.",
              "tau_m":tau,"gain_grid_per_m":GAINS,"LLM_choices":choices,"development":hold,"archive":archived,
              "sha256":{legacy.strict.rel(p): legacy.strict.sha(p) for p in (*paths,*proposals,Path(__file__))}})


if __name__ == "__main__":
    main()

