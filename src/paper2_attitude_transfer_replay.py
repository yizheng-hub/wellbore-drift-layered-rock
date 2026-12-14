"""Compare frozen drift models using every audited geology proxy on identical sections."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import paper2_blind_validation as blind
import paper2_classical_adaptation_20261023 as classical
import paper2_natural_gao_comparison_20261101 as gao
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_graph_field_validation import prediction_row, regional_rate, summarize


def replay_inputs(sample, nodes, atoms, byid, well, estimate):
    start, end = sample["MD_start_m"], sample["MD_end_m"]
    seq = nodes[(sample["survey_source"], sample["survey_sheet"])]
    pos = bisect_right([p["MD"] for p in seq], start)-1
    entry = seq[pos]
    if not entry["valid"] or abs(entry["MD"]-sample["last_survey_available_MD_m"]) > 1e-6:
        raise ValueError("Changed entry survey in six-interval replay")
    left, right = (classical.interpolate_node(seq, md) for md in (start, end))
    actual = np.array([right["E"]-left["E"], right["N"]-left["N"]])
    if not np.allclose(actual, sample["true_EN_m"], atol=1e-8, rtol=0):
        raise ValueError("Changed trajectory outcome in six-interval replay")
    profiles = []
    for a in atoms[well]:
        lo, hi = max(start, a["start_MD_m"]), min(end, a["end_MD_m"])
        if hi-lo <= classical.EPS:
            continue
        if a["operation_class"] != "natural_inferred":
            raise ValueError("Replay would include an excluded operation span")
        (rid,) = json.loads(a["record_ids"])
        r = byid[rid]
        profiles.append({"lo": lo, "hi": hi, "wob": r["wob_mid_kN"], "rpm": r["rpm_mid"],
                         "available_md_m": r["end_MD_m"], "source_ref": r["source_file"]+"#"+str(r["row"])})
    profile = {"well_id": well, "physical_well_id": well, "section_id": sample["interval_id"], "branch": "surveyed",
               "start_md_m": start, "end_md_m": end, "survey_md_m": entry["MD"],
               "inclination_deg": entry["DEVI"], "azimuth_deg": entry["AZIM"] % 360.,
               "dip_deg": estimate["dip_deg"], "dip_azimuth_deg": estimate["down_dip_deg"] % 360.,
               "formation": sample["surface_top"], "profiles": profiles,
               "survey_ref": sample["survey_source"]+"#"+str(entry["row"]),
               "formation_ref": sample["top_evidence"]["source"]+"#"+sample["top_evidence"]["cell"],
               "formation_available_md_m": sample["bottom_evidence"]["MD_m"]}
    return blind.section_input(profile, "field_conditional")


def mean_curvature(training, layer=None):
    """Equal-well mean of per-well constant horizontal curvature fits."""
    by_well = defaultdict(list)
    for s in training:
        if layer is None or s["surface_top"] == layer:
            by_well[s["well"]].append(s)
    if not by_well:
        return np.zeros(2)
    rates = []
    for sections in by_well.values():
        length = np.asarray([s["length_m"] for s in sections])
        entry = np.asarray([s["initial_tangent"][:2] for s in sections])
        residual = np.array([s["true_EN_m"] for s in sections])-length[:, None]*entry
        scale = .5*length**2
        rates.append(scale @ residual / (scale @ scale))
    return np.mean(rates, axis=0)


def block_predictors(training, s, tangent):
    """Simple block hypotheses fixed without the two replay wells."""
    length = s["length_m"]
    return {
        "entry_tangent": tangent,
        "entry_plus_block_curvature": tangent+.5*length**2*mean_curvature(training),
        "entry_plus_layer_curvature": tangent+.5*length**2*mean_curvature(training, s["surface_top"]),
    }


def interval_labels(data):
    ids = classical.load(FROZEN/"井号脱敏映射.json")
    names = {k: w for w, k in ids.items()}
    samples = data["interval_evidence"]
    sections = [{"source_file": s["survey_source"], "sheet": s["survey_sheet"]} for s in samples]
    return samples, names, classical.raw_nodes(sections)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    geometry = classical.load(args.geometry)
    lock_path = RESEARCH/"blind_trial_v1/internal/model_lock.json"
    lock = classical.load(lock_path)
    blind.verify_lock(lock)
    dev_path = RESEARCH/"four_well_causal_pose/internal/验证自然段与独立输入.json"
    edge_path = dev_path.with_name("训练曲率观测.json")
    for path in (dev_path, edge_path):
        if lock["inputs_sha256"][path.name] != classical.strict.sha(path):
            raise ValueError(f"Frozen calibration input changed: {path.name}")
    development = classical.load(dev_path)
    training_wells = {s["well"] for s in development}
    edges = classical.load(edge_path)
    gao_grid = [gao.fit(edges, training_wells, p) for p in gao.candidates() if p["shape"] == "identity"]
    labels = RESEARCH/"field_operations/internal/diary_layer_check.json"
    samples, names, nodes = interval_labels(classical.load(labels))
    logs = classical.load(FROZEN/"primary_逐条日志账本.json")
    byid = {r["record_id"]: r for r in logs}
    atoms = defaultdict(list)
    for a in classical.csv(FROZEN/"primary_工况区间.csv"):
        atoms[a["well"]].append(a)
    for aa in atoms.values():
        aa.sort(key=lambda a: a["start_MD_m"])
    g = {(q["well_code"], q["layer"]): q["geometry_estimates"] for q in geometry["target_geometry"]}
    methods = sorted(next(iter(g.values())))
    models = ["normal_strike_guard", "normal_strike_direct", "polarity_guard", "gao_calibrated", "regional_mean_drift"]
    rows, gao_sensitivity, block, development_loo = [], [], [], []
    region = lock["models"]["regional_mean_drift"]["rate_EN"]
    for sample in samples:
        well, layer = names[sample["well_code"]], sample["surface_top"]
        if blind.key(well) in lock["development_wells"]:
            raise ValueError("Development overlap in target replay")
        estimates = g[sample["well_code"], layer]
        for method in methods:
            s = replay_inputs(sample, nodes, atoms, byid, well, estimates[method])
            tangent = s["length_m"]*np.array(s["initial_tangent"][:2])
            for name in models:
                estimate, fallback = blind.forecast_one(s, lock["models"][name], region, lock["threshold_deg"],
                                                         lock["max_grid_step_m"])
                rows.append({**prediction_row(name, sample, estimate), "attitude_proxy": method, "fallback": fallback})
            for model in gao_grid:
                estimate = gao.predict(s, model)
                gao_sensitivity.append({
                    **prediction_row(f"Gao_h_{model['h']:+.1f}", sample, estimate), "attitude_proxy": method,
                })
            rows.append({**prediction_row("entry_tangent", sample, tangent), "attitude_proxy": method, "fallback": False})
        layer_dev = [r for r in development if r["surface_top"] == layer]
        layer_mean = s["length_m"]*regional_rate(sorted({r["well"] for r in layer_dev}), layer_dev)
        for name, estimate in {**block_predictors(development, sample, tangent), "development_layer_mean": layer_mean,
                               "regional_mean_drift": s["length_m"]*np.asarray(region)}.items():
            block.append(prediction_row(name, sample, estimate))
    for s in development:
        train = [q for q in development if q["well"] != s["well"]]
        tangent = s["length_m"]*np.asarray(s["initial_tangent"][:2])
        for name, value in block_predictors(train, s, tangent).items():
            development_loo.append(prediction_row(name, s, value))
    scores = {method: summarize([r for r in rows if r["attitude_proxy"] == method]) for method in methods}
    rules = {}
    for method, group in scores.items():
        points = {r["model"]: r for r in group}
        contender = points["normal_strike_guard"]
        rules[method] = {base: {
            "vector_RMSE_change_m": contender["vector_RMSE_m"]-points[base]["vector_RMSE_m"],
            "direction_MAE_change_deg": contender["azimuth_MAE_deg"]-points[base]["azimuth_MAE_deg"],
        } for base in ("entry_tangent", "gao_calibrated")}
    classical.strict.dump(args.output, {
        "scope": "Retrospective sensitivity with previously screened wells, inferred off-support geology and reported operating history. No model is refitted on these wells.",
        "inputs": {p.name: classical.strict.sha(p) for p in (lock_path, args.geometry, dev_path, edge_path, labels)},
        "locked_gao_settings": lock["models"]["gao_calibrated"],
        "gao_h_grid_development_only": gao_grid,
        "gao_h_grid_scores": {
            method: summarize([r for r in gao_sensitivity if r["attitude_proxy"] == method]) for method in methods
        },
        "scores_by_attitude_proxy": scores, "paired_changes_vs_baselines": rules,
        "block_and_layer_alternatives_external": summarize(block),
        "block_and_layer_alternatives_dev_leave_well_out": summarize(development_loo),
        "fallback_counts": {method: {name: sum(r["fallback"] for r in rows
                            if r["attitude_proxy"] == method and r["model"] == name) for name in models}
                            for method in methods},
        "predictions": rows, "alternative_predictions": block,
    })


if __name__ == "__main__":
    main()
