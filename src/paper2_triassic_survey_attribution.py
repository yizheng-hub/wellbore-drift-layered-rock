"""Separate entrance and endpoint source sensitivity for the frozen Triassic candidate."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_gao_full_benchmark import integrate
from paper2_graph_field_validation import prediction_row
from paper2_horizon_candidate_trial import PRIMARY
from paper2_relaxed_physics_law import exact_prediction, with_wob
from paper2_stratified_drift_discovery import entry_basis
from paper2_triassic_cross_axis import ARCHIVE, NEW, metrics


def azimuth_gap(a, b):
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.rad2deg(np.arccos(np.clip(a@b/scale, -1., 1.)))) if scale > 1e-8 else None


def poses_and_labels(section, evidence):
    result = [{"file": section["source_file"], "sheet": section["sheet"], "tangent": section["initial_tangent"],
               "actual": evidence["actual_EN_m"]}]
    for alternate in evidence["alternate_sources"]:
        row, = [r for r in alternate["alternate_input_and_label"] if r["model"] == "entry_tangent"]
        h = np.array([row["predicted_E_m"], row["predicted_N_m"]])/section["length_m"]
        result.append({"file": alternate["source_file"], "sheet": alternate["sheet"], "tangent": np.r_[h, np.sqrt(1.-h@h)].tolist(),
                       "actual": alternate["actual_EN_m"]})
    return result


def predict_frozen(section, tangent, regional, tau, k):
    s = {**section, "initial_tangent": tangent}
    base, _ = exact_prediction(s, regional, tau, np.zeros(2))
    result, peak = exact_prediction(s, regional, tau, k*entry_basis(s)[1, :2])
    return {"frozen_candidate": base if peak > np.sin(np.deg2rad(3.)) else result,
            "regional_mean": section["length_m"]*regional, "entry_tangent": section["length_m"]*np.asarray(tangent[:2]),
            "horizon_without_bedding": base}


def score_cases(scores, variant):
    samples = [tuple(range(len(pts))) for pts in scores]
    roll = tuple(product(*samples))
    primary = tuple(0 for _ in samples)
    pairings = {"primary": ((primary, primary),), "input_only": ((t, primary) for t in roll),
                "label_only": ((primary, t) for t in roll), "same_source": ((t, t) for t in roll),
                "all_input_label_combinations": product(roll, repeat=2)}
    outcome = []
    for sources, labels in pairings[variant]:
        rows = [p for i, group in enumerate(scores) for p in group[sources[i]][labels[i]]]
        q = {r["model"]: r for r in metrics(rows)}
        d = [q["frozen_candidate"][k]-q["regional_mean"][k] for k in ("vector_RMSE_m", "matched_azimuth_MAE_deg")]
        outcome.append(d)
    a = np.array(outcome)
    return {"combinations": len(a), "both_improve_on_regional": int(np.sum(np.all(a < 0, axis=1))),
            "range_delta_vs_regional": np.stack((a.min(axis=0), a.max(axis=0))).tolist()}


def run(admit, evidence, lock):
    refs = {r["interval"]: r for r in evidence["intervals"]}
    tau, k = lock["tau_m"], lock["k_per_m"][PRIMARY]
    regional = np.array(lock["base"]["base_lock"]["models"]["regional_mean_drift"]["rate_EN"])
    cells, detail = [], []
    for section in admit["admitted_intervals"]:
        target = refs.get(section["interval_id"])
        if target is None:
            continue
        variants = poses_and_labels(section, target)
        section = with_wob(section, target["prior_daily_wob"]["wob_kN"])
        forecast = [predict_frozen(section, s["tangent"], regional, tau, k) for s in variants]
        rows = [[[prediction_row(n, {**section, "true_EN_m": s["actual"]}, v) for n, v in opts.items()]
                 for s in variants] for opts in forecast]
        cells.append(rows)
        vectors = [np.asarray(s["actual"]) for s in variants]
        comparisons = [{"sources": [i, j], "observed_vector_difference_m": float(np.linalg.norm(vectors[i]-vectors[j])),
                        "observed_azimuth_difference_deg": azimuth_gap(vectors[i], vectors[j]),
                        "model_forecast_azimuth_difference_deg": azimuth_gap(forecast[i]["frozen_candidate"], forecast[j]["frozen_candidate"])}
                       for i, j in combinations(range(len(variants)), 2)]
        detail.append({"interval": section["interval_id"], "observations": variants, "pairwise_source_variability": comparisons,
                       "prediction_rows_indexed_by_entry_then_label": rows})
    return {"measurement_sources": detail,
        "paired_sensitivity": {v: score_cases(cells, v) for v in ("primary", "input_only", "label_only", "same_source", "all_input_label_combinations")}}


def source_tie_replay(admit, evidence, lock, classical):
    by_id = {r["interval"]: r for r in evidence["intervals"]}
    regions = lock["base"]["base_lock"]["models"]["regional_mean_drift"]["rate_EN"]
    seasonal = lock["base"]["triassic_rate_EN"]
    k, tau = lock["k_per_m"][PRIMARY], lock["tau_m"]
    scope = {"retained_primary": set(), "w05_local_angle_log": {"W05"}, "w47_deeper_diary": {"W47"}, "both_ties": {"W05", "W47"}}
    result = {}
    for group, changed in scope.items():
        rows = []
        for s in admit["admitted_intervals"]:
            if s["interval_id"] not in by_id:
                continue
            target = by_id[s["interval_id"]]
            versions = poses_and_labels(s, target)
            if s["well_code"] in changed:
                source, = [r for r in versions if "多点" in r["file"]]
            else:
                source = versions[0]
            section = with_wob(s, target["prior_daily_wob"]["wob_kN"])
            candidates = predict_frozen(section, source["tangent"], np.asarray(regions), tau, k)
            b, p = np.deg2rad([section["dip_deg"], section["down_dip_azimuth_deg"]])
            normal = [-np.sin(b)*np.sin(p), -np.sin(b)*np.cos(p), np.cos(b)]
            gao, peak = integrate({**section, "initial_tangent": source["tangent"], "normal": normal},
                                  classical["gao_shape"], classical["gao_gain"])
            candidates.update(layer_mean=section["length_m"]*np.asarray(seasonal), gao_eq12=gao,
                              gao_eq12_guard=candidates["regional_mean"] if peak > 3. else gao)
            rows.extend({**prediction_row(n, {**section, "true_EN_m": source["actual"]}, v), "source": source["file"]}
                        for n, v in candidates.items())
        result[group] = {"changed_well_codes": sorted(changed), "metrics": metrics(rows), "predictions": rows}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = (ARCHIVE/"archive_admission.json", NEW/"triassic_archive_source_check/internal/evidence.json",
             NEW/"horizon_candidate_trial/internal/model_lock.json")
    ties = NEW/"entry_and_survey/internal/raw_source_ties.json"
    gao = NEW/"entry_and_survey/internal/entry_history.json"
    evidence = tuple(map(legacy.load, paths))
    detail = run(*evidence)
    if ties.is_file() and gao.is_file():
        detail["source_tie_replay"] = source_tie_replay(*evidence, legacy.load(gao)["archive"]["fit"])
        paths = (*paths, ties, gao)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Fixed tau and coefficients, preceding WOB. Combinations re-use the same five physical intervals.",
                            **detail, "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in paths}})
