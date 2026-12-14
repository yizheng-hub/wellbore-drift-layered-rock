"""Replay a fixed endpoint forecast after the next usable downhole observation."""

import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_gao_full_benchmark import integrate
from paper2_graph_field_validation import prediction_row
from paper2_horizon_candidate_trial import PRIMARY
from paper2_relaxed_physics_law import with_wob
from paper2_start_pose_audit import previous_station
from paper2_triassic_archive_source_check import load_alternatives
from paper2_triassic_cross_axis import ARCHIVE, NEW, metrics
from paper2_triassic_survey_attribution import azimuth_gap, poses_and_labels, predict_frozen


def coordinates(nodes, depth):
    p = legacy.interpolate_node(nodes, depth)
    return np.array([p["E"], p["N"]])


def fixed_forecasts(section, n, regional, tau, k, reference):
    v = predict_frozen(section, section["initial_tangent"], regional, tau, k)
    value, peak = integrate({**section, "normal": n}, reference["gao_shape"], reference["gao_gain"])
    return {**v, "gao_eq12": value, "gao_eq12_guard": v["regional_mean"] if peak > 3. else value}


def score(forecasts, section, actual, offset, path):
    return [{**prediction_row(n, {**section, "true_EN_m": actual}, v+offset), "source_file": path}
            for n, v in forecasts.items()]


def replay(sections, evidence, sources, lock, classical, selection):
    region = np.asarray(lock["base"]["base_lock"]["models"]["regional_mean_drift"]["rate_EN"])
    tau, k = lock["tau_m"], lock["k_per_m"][PRIMARY]
    stage = {"original": [], "30m_checkpoint": [], "15m_checkpoint": []}
    remaining = {n: [] for n in stage if n != "original"}
    audit = []
    for s in sections:
        v = selection[s["interval_id"]]
        src = sources[v["file"], v["sheet"]]
        start, end = s["start_MD_m"], s["end_MD_m"]
        beta, phi = np.deg2rad([s["dip_deg"], s["down_dip_azimuth_deg"]])
        normal = [-np.sin(beta)*np.sin(phi), -np.sin(beta)*np.cos(phi), np.cos(beta)]
        origin, finish = (coordinates(src, md) for md in (start, end))
        actual = finish-origin
        station = previous_station(src, start)
        initial = legacy.tangent(station["DEVI"], station["AZIM"])
        if not np.allclose(actual, v["actual"], atol=1e-8, rtol=0.) or not np.allclose(initial, v["tangent"], atol=1e-8, rtol=0.):
            raise ValueError("Archived measurement differs from the raw trajectory")
        wob = evidence[s["interval_id"]]["prior_daily_wob"]["wob_kN"]
        original = with_wob({**s, "initial_tangent": initial}, wob)
        stage["original"].extend(score(fixed_forecasts(original, normal, region, tau, k, classical), s, actual, np.zeros(2), v["file"]))
        for length in (30., 15.):
            key = f"{int(length)}m_checkpoint"
            before = previous_station(src, end-length)
            md = before["MD"]
            usable = bool(md >= start and before["DEVI"] <= 3.+legacy.EPS)
            audit.append({"interval": s["interval_id"], "source_file": v["file"], "checkpoint_before_end_m": length,
                          "prediction_origin_MD_m": md, "station_row": before["row"], "remaining_m": end-md,
                          "refresh_available": usable})
            if not usable:
                continue
            offset = np.array([before["XE"], before["YN"]])-origin
            h = legacy.tangent(before["DEVI"], before["AZIM"])
            q = {**original, "length_m": end-md, "start_MD_m": md, "initial_tangent": h,
                 "profiles": [{**r, "lo": max(md,r["lo"])} for r in original["profiles"] if r["hi"] > md]}
            values = fixed_forecasts(q, normal, region, tau, k, classical)
            stage[key].extend(score(values, s, actual, offset, v["file"]))
            remaining[key].extend(score(values, s, actual-offset, np.zeros(2), v["file"]))
    return {"by_fixed_endpoint": {name: {"metrics": metrics(rows), "predictions": rows} for name, rows in stage.items()},
            "by_remaining_footage": {name: {"metrics": metrics(rows), "predictions": rows} for name, rows in remaining.items()},
            "refresh_evidence": audit}


def uncertainty(scenarios):
    cases = defaultdict(list)
    directions = defaultdict(dict)
    for prepared in scenarios:
        for name, p in prepared["by_fixed_endpoint"].items():
            q = {r["model"]: r for r in p["metrics"]}
            base = q["frozen_candidate"]
            cases[name].append({"sections": base["sections"], "outperforms_both": {
                n: all(base[k] is not None and q[n][k] is not None and base[k] < q[n][k]
                       for k in ("vector_RMSE_m", "matched_azimuth_MAE_deg"))
                for n in ("entry_tangent", "regional_mean", "horizon_without_bedding", "gao_eq12")}})
            for r in p["predictions"]:
                if r["model"] == "frozen_candidate":
                    directions[name, r["interval"]][r["source_file"]] = np.array([r["predicted_E_m"], r["predicted_N_m"]])
    return {"all_source_combinations": {n: {"count": len(s), "min_sections": min(q["sections"] for q in s),
              "both_better_by_baseline": {b: sum(q["outperforms_both"][b] for q in s) for b in s[0]["outperforms_both"]},
              "both_better_on_every_baseline": sum(all(r["outperforms_both"].values()) for r in s)} for n,s in cases.items()},
            "input_only_direction_spread": [{"checkpoint": name, "interval": interval, "source_count": len(rows),
                  "max_azimuth_difference_deg": max(azimuth_gap(a,b) for a,b in combinations(rows.values(),2)) if len(rows) > 1 else None}
                  for (name,interval), rows in directions.items()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = (ARCHIVE/"archive_admission.json", NEW/"triassic_archive_source_check/internal/evidence.json",
             NEW/"horizon_candidate_trial/internal/model_lock.json", NEW/"entry_and_survey/internal/entry_history.json")
    admitted, observed, lock, fit = map(legacy.load, paths)
    evidence = {r["interval"]: r for r in observed["intervals"]}
    sections = [s for s in admitted["admitted_intervals"] if s["interval_id"] in evidence]
    _, sources = load_alternatives(sections)
    choices = {s["interval_id"]: poses_and_labels(s, evidence[s["interval_id"]]) for s in sections}

    def run(selected):
        return replay(sections, evidence, sources, lock, fit["archive"]["fit"], selected)

    results = {variant: run({i: next(x for x in opts if "多点" in x["file"]) if i.split(":")[0] in wells else opts[0]
                            for i,opts in choices.items()})
               for variant, wells in (("retained_primary", set()), ("w05_local_tie", {"W05"}), ("both_source_ties", {"W05", "W47"}))}
    sensitivity = uncertainty(run(dict(zip(choices, case))) for case in product(*choices.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Measured-depth replay on fixed endpoints with a revealed trajectory prefix. Planned cutoffs do not imply live survey availability. The 15 m cutoff probes shorter footage, including extensions below the previous 30 m minimum.",
                            "cases": results, "survey_sensitivity": sensitivity,
                            "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in paths}})
