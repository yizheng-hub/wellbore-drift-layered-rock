"""Replay a direction- and amplitude-changing historical two-axis residual rule."""

import argparse
from collections import defaultdict
from datetime import date
import json
from pathlib import Path

import numpy as np

from paper2_exit_amplitude_replay_20261202 import (BASE, LEGACY, LOGS, MODES, OUT, ROOT, by_interval,
    contrast, digest, feature_index, paired_comparisons, projection, read, record, scores, vector)
from paper2_exit_baselines_20261202 import PATHS, design_values, equal_wells, fit_earlier, project_to_district
from paper2_exit_direction_bounds_20261202 import best_possible, blend_intervals
from paper2_exit_rotation_nested_20261202 import SPUD_DAYS, SPUD_EVIDENCE, sections_and_edges
from paper2_full_exit_linear_force_20261202 import mapped_spatial_cases
from paper2_regional_axis_same_amplitude_attribution import axis


LOCK = ROOT / "tools/paper2_signed_bedding_residual_lock_20261203.json"
OUTPUT = OUT / "signed_bedding_residual_20261203.json"
SPATIAL = LEGACY / "closed_layer_gao_design_spatial.json"
STAGES = ("design", "design_earlier")
PRIMARY = "two_axis_shrunk"
MODELS = (PRIMARY, "geographic_shrunk", "two_axis_unshrunk", "updip_only", "strike_only", "k1kp_conditioned")
CONTROLS = ("gao", "entry", "regional", "district_gao")


def local_frame(formation, donors):
    same = [s for s in donors if s["surface_top"] == formation]
    pool = same or donors
    if not pool:
        return None, 0.0, []
    downdip = equal_wells(pool, axis)
    norm = float(np.linalg.norm(downdip))
    if norm <= 1e-12:
        return None, norm, sorted({s["well"] for s in pool})
    up = -downdip / norm
    return np.column_stack((up, [up[1], -up[0]])), norm, sorted({s["well"] for s in pool})


def component_moments(records, coordinate, factor):
    by_well = defaultdict(list)
    for row in records:
        by_well[row["well"]].append((row[coordinate], factor(row)))
    estimates, weights = [], []
    for well in sorted(by_well):
        residuals, row_weights = zip(*by_well[well], strict=True)
        estimates.append(np.average(residuals, axis=0, weights=row_weights))
        weights.append(np.mean(row_weights))
    mean = np.average(estimates, axis=0, weights=weights)
    mean_sq = np.average(np.square(estimates), axis=0, weights=weights)
    shrink = np.divide(np.square(mean), mean_sq, out=np.zeros(2), where=mean_sq != 0)
    return mean, np.clip(shrink, 0, 1)


def no_weight(_):
    return 1.0


def corrections(records, formation, frame, length, target_log):
    zero = {name: np.zeros(2) for name in MODELS}
    same = [r for r in records if r["formation"] == formation]
    pool = same if len({r["well"] for r in same}) >= 2 else records
    wells = sorted({r["well"] for r in pool})
    info = dict(calibration_pool="same_formation" if pool is same else "all_formations",
                calibration_wells=wells, row_ids=[r["interval"] for r in pool], weighted_log_rows=0)
    if len(wells) < 2 or frame is None or length is None:
        info["fallback"] = "fewer_than_two_calibration_wells" if len(wells) < 2 else "undefined_target_frame_or_length"
        return zero, info

    def k1kp_weight(row):
        hist = row["k1kp"]
        if formation == "Z (K)" and row["formation"] == formation and target_log["supported"] and hist["supported"]:
            return 1.0 / (1.0 + abs(target_log["z"] - hist["z"]))
        return 1.0

    mean, shrink = component_moments(pool, "bedding", no_weight)
    geo_mean, geo_shrink = component_moments(pool, "geographic", no_weight)
    log_mean, log_shrink = component_moments(pool, "bedding", k1kp_weight)
    signed = mean * shrink
    info.update(updip_strike_mean=mean.tolist(), updip_strike_shrink=shrink.tolist(),
                east_north_mean=geo_mean.tolist(), east_north_shrink=geo_shrink.tolist(),
                conditional_mean=log_mean.tolist(), conditional_shrink=log_shrink.tolist(),
                weighted_log_rows=sum(k1kp_weight(row) != 1.0 for row in pool), fallback=None)
    return {
        PRIMARY: length * (frame @ signed),
        "geographic_shrunk": length * geo_mean * geo_shrink,
        "two_axis_unshrunk": length * (frame @ mean),
        "updip_only": length * signed[0] * frame[:, 0],
        "strike_only": length * signed[1] * frame[:, 1],
        "k1kp_conditioned": length * (frame @ (log_mean * log_shrink)),
    }, info


def calibrate(sections, model_cache, fold, stage, edges, loads, finished, spud, logs, zone):
    train = set(fold["train"])
    assert not train & set(fold["test"])
    rows = []
    tau = fold["gao_fit"]["tau_m"] if train else None
    for s in sections:
        if s["well"] not in train:
            continue
        eligible = train - {s["well"]}
        if stage == "design_earlier":
            eligible = {v for v in eligible if finished[v] < spud[s["well"]]}
        inner = [d for d in sections if d["well"] in eligible]
        frame, coherence, frame_wells = local_frame(s["surface_top"], inner)
        if frame is None:
            continue
        key = tuple(sorted(eligible)), tau
        if key not in model_cache:
            model_cache[key] = fit_earlier(inner, edges, tau)
        baseline, audit = design_values(s["surface_top"], inner, loads, model_cache[key])
        length = audit["length_hat_m"]
        p = project_to_district(baseline["regional"], baseline["district_gao"])
        residual = np.asarray(s["true_EN_m"]) / s["length_m"] - p / length
        rows.append(dict(interval=s["interval_id"], well=s["well"], formation=s["surface_top"],
                         fitted_donor_wells=sorted(eligible), frame_donor_wells=frame_wells,
                         frame_coherence=coherence, planned_length_m=length,
                         bedding=(frame.T @ residual).tolist(), geographic=residual.tolist(),
                         k1kp=contrast(logs[s["interval_id"]], "cretaceous_structure", zone)))
    return rows


def evaluate(part, lengths, calibrators, sections, target_features, is_spatial):
    indexed = by_interval(part["rows"])
    rows = [r.copy() for r in part["rows"] if r["model"] in CONTROLS]
    audit, intervals = {}, {}
    for group, fold in part["folds"].items():
        history = [s for s in sections if s["well"] in fold["train"]]
        for uid, target in fold["targets"].items():
            models = indexed[uid]
            ref = models["district_gao"]
            anchor, heading = projection(models)
            baseline = anchor * heading
            length = target["length_hat_m"]
            if "project_region" in models:
                np.testing.assert_allclose(baseline, vector(models["project_region"], "predicted"), rtol=0, atol=1e-10)
            frame, coherence, frame_wells = local_frame(ref["layer"], history)
            target_log = contrast(target_features[uid], "cretaceous_structure", group if is_spatial else None)
            moves, detail = corrections(calibrators[group], ref["layer"], frame, length, target_log)
            rows.append(record("unmodulated_projection", ref, baseline))
            rows.extend(record(name, ref, baseline + move) for name, move in moves.items())
            is_outside = {name: bool(length and np.linalg.norm(baseline + move) > length * np.sin(np.deg2rad(3)))
                          for name, move in moves.items()}
            intervals[uid] = blend_intervals(baseline, baseline + moves[PRIMARY], vector(ref, "actual"),
                                            .005 * lengths[uid])
            audit[uid] = dict(**detail, frame_coherence=coherence, frame_donor_wells=frame_wells,
                              planned_length_m=length, target_k1kp=target_log, correction_EN_m={k: v.tolist() for k, v in moves.items()},
                              mean_apparent_inclination_above_3_deg=is_outside)
    stats = scores(rows, lengths)
    envelope = dict(by_interval=intervals, free_weight_hits=sum(bool(v) for v in intervals.values()),
                    shared_weight=best_possible(intervals))
    return dict(rows=rows, metrics=stats, target_audit=audit, paired=paired_comparisons(rows, PRIMARY),
                retrospective_attenuation_bound=envelope)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    base, logs, mapped = map(read, (BASE, LOGS, SPATIAL))
    assert read(SPUD_EVIDENCE)["actual_reported_spud"] == SPUD_DAYS
    sources = (BASE, LOGS, SPATIAL, LOCK, SPUD_EVIDENCE, PATHS["natural"], PATHS["wob"])
    nat, closed = base["natural"], base["closed"]
    assert len(nat["lengths_m"]) == 19 and len(closed["lengths_m"]) == 10
    spud = {w: date.fromisoformat(v) for w, v in SPUD_DAYS.items()}
    finished = {w: date.fromisoformat(s["last_drilling_day"]) for w, s in nat["drilling_report_spans"].items()}
    sections, edges, loads = sections_and_edges()
    natural_logs = feature_index(logs["natural"], "whole_well")
    model_cache, calibrated = {}, {}
    for mode in MODES:
        calibrated[mode] = {}
        for stage in STAGES:
            folds = nat[mode][stage]["folds"]
            if stage == "design_earlier":
                for group, fold in folds.items():
                    eligible = nat[mode]["design"]["folds"][group]["train"]
                    assert set(fold["train"]) == {w for w in eligible if finished[w] < min(spud[t] for t in fold["test"])}
            calibrated[mode][stage] = {
                group: calibrate(sections, model_cache, fold, stage, edges, loads, finished, spud, natural_logs,
                                 group if mode == "spatial" else None) for group, fold in folds.items()}
    cohorts = (("closed", closed, closed["lengths_m"], "whole_well", "closed_layer"),
               ("closed_spatial", mapped_spatial_cases(mapped, base), closed["lengths_m"], "spatial", "closed_layer"),
               *(('natural_' + mode, nat[mode], nat["lengths_m"], mode, "natural") for mode in MODES))
    result = dict(lock=read(LOCK), input_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
                  implementation_sha256=digest(Path(__file__).resolve()),
                  calibrations=calibrated, cohorts={})
    for name, cases, lengths, mode, feature_cohort in cohorts:
        features = feature_index(logs[feature_cohort], mode)
        result["cohorts"][name] = {}
        for stage in STAGES:
            check = evaluate(cases[stage], lengths, calibrated[mode][stage], sections, features, mode == "spatial")
            result["cohorts"][name][stage] = check
            print(name, stage, {k: (v["joint_count"], round(v["vector_RMSE_m"], 4), v["bearing_count"])
                                for k, v in check["metrics"].items()})
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
