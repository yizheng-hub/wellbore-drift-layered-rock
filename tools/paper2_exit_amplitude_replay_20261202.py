"""Score a frozen offset-log amplitude term at complete mapped and natural exits."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper2_graph_field_validation import prediction_row, summarize

LEGACY = ROOT / "output/knowledge_discovery/research_20261201/directional_memory/internal"
OUT = ROOT / "output/knowledge_discovery/research_20261202_pre_spud_exit/internal"
FEATURES = dict(gamma_contrast="gr_iqr", sonic_contrast="dt_relative_iqr",
                cretaceous_structure="k_kp_fraction")
MODES = ("whole_well", "spatial")
LOCK = ROOT / "tools/paper2_exit_amplitude_lock_20261202.json"
CHOICE = OUT / "blind_amplitude_choice.json"
BASE = LEGACY / "exit_baselines_20261202.json"
LOGS = LEGACY / "offset_log_features_20261202.json"
PREVIOUS = LEGACY / "design_amplitude_directional_fit.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(row, prefix):
    return np.array([row[f"{prefix}_E_m"], row[f"{prefix}_N_m"]])


def by_interval(rows):
    result = defaultdict(dict)
    for row in rows:
        result[row["interval"]][row["model"]] = row
    return result


def feature_index(records, mode):
    rows = records[mode]
    return rows if isinstance(rows, dict) else {row.get("uid", row.get("interval")): row for row in rows}


def contrast(row, graph, excluded_zone=None):
    name = FEATURES[graph]
    values = []
    for donor in row["donors"]:
        value = donor["features"].get(name)
        distance = donor["distance_m"]
        if value is not None and distance is not None and (excluded_zone is None or donor["zone"] != excluded_zone):
            assert np.isfinite(value) and value >= 0
            values.append((max(1.0, distance), donor["well"], value))
    if len(values) < 2:
        return dict(z=0.0, supported=False, donors=[item[1] for item in values])
    distances, local_wells, local_values = zip(*sorted(values)[:4], strict=True)
    local = float(np.average(local_values, weights=1 / np.square(distances)))
    regional = float(np.mean([item[2] for item in values]))
    z = (local - regional) / (local + regional) if local + regional else 0.0
    return dict(z=z, supported=True, local=local, regional=regional,
                donors=sorted(item[1] for item in values), local_donors=list(local_wells))


def projection(stack):
    district = vector(stack["district_gao"], "predicted")
    b = vector(stack["regional"], "predicted")
    norm = np.linalg.norm(district)
    u = district / norm if norm else np.zeros(2)
    return max(0.0, float(b @ u)), u


def fit(fold, features, graph, excluded_zone):
    stack = by_interval(fold["calibration_rows"])
    lengths = fold["train_length_hats_m"]
    counts = Counter(row["regional"]["well"] for uid, row in stack.items() if lengths.get(uid))
    numerator = denominator = 0.0
    supported_wells = set()
    for uid, row in stack.items():
        length = lengths.get(uid)
        if not length:
            continue
        anchor, u = projection(row)
        z = contrast(features[uid], graph, excluded_zone)["z"]
        reference = row["regional"]
        column = anchor * z / length
        residual = (float(vector(reference, "actual") @ u) - anchor) / length
        weight = 1 / counts[reference["well"]]
        numerator += weight * column * residual
        denominator += weight * column * column
        if column:
            supported_wells.add(reference["well"])
    beta = float(np.clip(numerator / denominator, -1, 1)) if denominator else 0.0
    return dict(beta=beta, denominator=denominator, informative_wells=sorted(supported_wells),
                calibration_sections=sum(counts.values()))


def record(model, reference, forecast):
    section = dict(interval_id=reference["interval"], surface_top=reference["layer"],
                   well_code=reference["well"], true_EN_m=vector(reference, "actual"))
    return prediction_row(model, section, forecast)


def attainable(reference, anchor, u, z, thickness):
    y = vector(reference, "actual")
    along = float(y @ u)
    cross_sq = max(0.0, float(y @ y) - along * along)
    remaining = (0.005 * thickness) ** 2 - cross_sq
    best_endpoint = max(0.0, along) * u
    oracle = record("direction_oracle", reference, best_endpoint)
    angle = oracle["direction_abs_error_deg"]
    allowed = None
    if angle is not None and angle <= 15 and remaining >= 0:
        radius = float(np.sqrt(remaining))
        lo = max(0.01, along - radius)
        hi = along + radius
        if lo <= hi:
            allowed = [lo, hi]
    feasible = [anchor * (1 - abs(z)), anchor * (1 + abs(z))]
    can_hit = bool(allowed and max(allowed[0], feasible[0]) <= min(allowed[1], feasible[1]))
    return dict(allowed_amplitudes_m=allowed, model_amplitudes_m=feasible, can_hit=can_hit), oracle


def scores(rows, lengths):
    by_model = defaultdict(list)
    for row in rows:
        for state in ("actual", "predicted"):
            easting, northing = vector(row, state)
            distance = float(np.hypot(easting, northing))
            row[f"{state}_distance_m"] = distance
            row[f"{state}_bearing_deg"] = float(np.rad2deg(np.arctan2(easting, northing)) % 360) if distance >= 0.01 else None
        row["position_error_m"] = float(np.sqrt(row["vector_squared_error_m2"]))
        angle = row["direction_abs_error_deg"]
        row["bearing_pass"] = angle is not None and angle <= 15.0
        row["position_pass"] = row["position_error_m"] <= 0.005 * lengths[row["interval"]]
        row["joint_pass"] = row["bearing_pass"] and row["position_pass"]
        by_model[row["model"]].append(row)
    result = {row.pop("model"): row for row in summarize(rows)}
    for name, model_rows in by_model.items():
        assert len(model_rows) == len(lengths) and set(lengths) == {row["interval"] for row in model_rows}, name
        by_well = defaultdict(list)
        for row in model_rows:
            by_well[row["well"]].append(row)
        result[name].update(
            joint_count=sum(r["joint_pass"] for r in model_rows),
            position_count=sum(r["position_pass"] for r in model_rows),
            bearing_count=sum(r["bearing_pass"] for r in model_rows),
            joint_well_mean=float(np.mean([np.mean([r["joint_pass"] for r in g]) for g in by_well.values()])),
        )
    return result


def same_budget(metrics, chosen, rule):
    names = tuple(FEATURES)
    keys = ("joint_count", "vector_RMSE_m", "azimuth_MAE_deg", "bearing_count", "angle_defined_sections")
    uniform = {}
    for key in keys:
        values = [metrics[name][key] for name in names]
        uniform[key] = float(np.mean(values)) if all(v is not None for v in values) else None
    rank = lambda name: (-metrics[name]["joint_count"], metrics[name]["vector_RMSE_m"])
    return dict(uniform_one=uniform, rule=rule, llm_choice=chosen,
                llm_rank_if_valid=1 + sum(rank(name) < rank(chosen) for name in names) if chosen else None,
                llm_tie_count_if_valid=sum(rank(name) == rank(chosen) for name in names) if chosen else None,
                distinct_choices_by_joint_and_rmse=len({rank(name) for name in names}))


def paired_comparisons(rows, chosen):
    if chosen is None:
        return None
    pairs = by_interval(rows)
    result = {}
    for reference in ("gao", "entry", "regional", "unmodulated_projection"):
        by_well = defaultdict(list)
        gain = loss = 0
        for models in pairs.values():
            guess, base = models[chosen], models[reference]
            gain += guess["joint_pass"] and not base["joint_pass"]
            loss += base["joint_pass"] and not guess["joint_pass"]
            angles = (guess["direction_abs_error_deg"], base["direction_abs_error_deg"])
            if None not in angles:
                by_well[base["well"]].append(angles)
        means = np.mean([np.mean(v, axis=0) for v in by_well.values()], axis=0).tolist() if by_well else [None, None]
        result[reference] = dict(joint_gain=gain, joint_loss=loss, paired_bearings=sum(map(len, by_well.values())),
                                 candidate_mae_deg=means[0], reference_mae_deg=means[1])
    return result


def evaluate(baseline, lengths, features, stage_folds, calibration_features, chosen, rule, spatial=False):
    forecast_rows = list(baseline["rows"])
    forecasts = by_interval(forecast_rows)
    assert set(forecasts) == set(features) == set(lengths)
    fits = {}
    audit = {}
    for fold_name, (fold, target_wells) in stage_folds.items():
        assert not set(fold["train"]) & set(target_wells)
        excluded_zone = fold_name if spatial else None
        fits[fold_name] = {name: fit(fold, calibration_features, name, excluded_zone) for name in FEATURES}
        for uid, stack in forecasts.items():
            if uid.split("/", 1)[0].split(":", 1)[0] not in target_wells:
                continue
            assert uid not in audit
            reference = stack["district_gao"]
            anchor, u = projection(stack)
            forecast_rows.append(record("unmodulated_projection", reference, anchor * u))
            audit[uid] = dict(fold=fold_name, u=u.tolist(), base_amplitude_m=anchor, features={})
            for name in FEATURES:
                evidence = contrast(features[uid], name)
                z = evidence["z"]
                beta = fits[fold_name][name]["beta"]
                bounds, oracle = attainable(reference, anchor, u, z, lengths[uid])
                amplitude = anchor * (1 + beta * z)
                audit[uid]["features"][name] = dict(**evidence, **bounds, amplitude_m=amplitude, beta=beta)
                forecast_rows.append(record(name, reference, amplitude * u))
            forecast_rows.append(oracle)
    assert set(audit) == set(lengths)
    metrics = scores(forecast_rows, lengths)
    return dict(rows=forecast_rows, metrics=metrics, fits=fits, feature_audit=audit,
                one_choice=same_budget(metrics, chosen, rule), paired_comparisons=paired_comparisons(forecast_rows, chosen))


def main():
    lock, choice, baselines, logs = map(read, (LOCK, CHOICE, BASE, LOGS))
    assert choice["lock_sha256"] == digest(LOCK) and lock["menus"].keys() == FEATURES.keys()
    selected = choice["selected"]
    rule = lock["audit"]["human_rule"]
    natural = baselines["natural"]
    closed = baselines["closed"]
    assert len(natural["lengths_m"]) == lock["target"]["natural_intervals"]
    assert len(closed["lengths_m"]) == lock["target"]["closed_intervals"]
    out = dict(input_sha256={str(path.relative_to(ROOT)): digest(path) for path in (LOCK, CHOICE, BASE, LOGS, PREVIOUS)},
               natural={}, closed={})
    calibration_features = feature_index(logs["natural"], "whole_well")
    for mode in MODES:
        features = feature_index(logs["natural"], mode)
        out["natural"][mode] = {}
        for stage in ("design", "design_earlier"):
            patch = natural[mode][stage]
            folds = {name: (fold, fold["test"]) for name, fold in patch["folds"].items()}
            out["natural"][mode][stage] = evaluate(patch, natural["lengths_m"], features, folds,
                                                   calibration_features, selected, rule, spatial=mode == "spatial")
    for stage in ("design", "design_earlier"):
        calibration = natural["whole_well"][stage]
        folds = {name: (fold, fold["test"]) for name, fold in calibration["folds"].items()
                 if set(fold["test"]) & {uid.split("/", 1)[0] for uid in closed["lengths_m"]}}
        out["closed"][stage] = evaluate(closed[stage], closed["lengths_m"],
                                        feature_index(logs["closed_layer"], "whole_well"), folds,
                                        calibration_features, selected, rule)
    prior = by_interval(read(PREVIOUS)["rows"])
    for row in out["closed"]["design"]["rows"]:
        if row["model"] == "unmodulated_projection":
            np.testing.assert_allclose(vector(row, "predicted"), vector(prior[row["interval"]]["project_region"], "predicted"), atol=1e-12)
    replay = out["closed"]["design"]["metrics"]["unmodulated_projection"]
    assert (replay["joint_count"], replay["bearing_count"]) == (5, 8)
    with (OUT / "offset_log_amplitude_replay.json").open("w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2, allow_nan=False)
    for group in (out["closed"], *(out["natural"][mode] for mode in MODES)):
        for stage, result in group.items():
            print(stage, {name: (m["joint_count"], round(m["vector_RMSE_m"], 4), m["bearing_count"])
                          for name, m in result["metrics"].items()})


if __name__ == "__main__":
    main()
