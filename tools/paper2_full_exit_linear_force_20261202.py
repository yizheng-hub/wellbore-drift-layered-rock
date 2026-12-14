"""Check analytic near-vertical Gao–Liu endpoints on the frozen exit cohorts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import warnings

import numpy as np

from paper2_exit_amplitude_replay_20261202 import BASE, LEGACY, MODES, OUT, by_interval, digest, read, record, scores, vector
from paper2_exit_baselines_20261202 import PATHS, STRIKE_SCALE, equal_wells, legacy, prepare, project_to_district
from paper2_drift_graph import strike
from paper2_gao_full_benchmark import integrate, tensor_inverse
from paper2_linear_force_amplitude import linearized, scalar_kernels
from paper2_regional_axis_same_amplitude_attribution import axis


OUTPUT = OUT / "full_exit_linear_force.json"
STAGES = ("design", "design_earlier")
INCLINATION_LIMIT_DEG = 3.0
HORIZONTAL_LIMIT = float(np.sin(np.deg2rad(INCLINATION_LIMIT_DEG)))
TENSOR_OVERFLOW_LIMIT = 600.0
FORCES = ("exact", "linear", "linear_limited", "nonamplifying_limited")


def vertical_force_parameters(section, shape, gain, load):
    """Return the constant forcing and symmetric linear operator in east/north."""
    inverse = tensor_inverse(section["normal"], strike(section["down_dip_azimuth_deg"]), shape)
    ratio = inverse[:2, 2] / inverse[2, 2]
    scale = gain * load / 100.0
    forcing = -scale * ratio
    operator = scale * (np.eye(2) - inverse[:2, :2] / inverse[2, 2] + 2.0 * np.outer(ratio, ratio))
    return forcing, operator


def kernels_result(eigenvalue, forcing, down_dip, length):
    tangent, distance = scalar_kernels(np.array([eigenvalue]), length)
    # Constant vertical-entry forcing has one active eigenvector, so the peak is its exit value.
    return distance[0] * forcing * down_dip, float(tangent[0] * abs(forcing))


def first_three_degree_length(tilt_rate, forcing):
    if not forcing:
        return None
    linear_limit = HORIZONTAL_LIMIT / abs(forcing)
    if tilt_rate == 0.0:
        return linear_limit
    height = tilt_rate * linear_limit
    return float(np.log1p(height) / tilt_rate) if height > -1.0 else None


def within_inclination(value, peak):
    multiplier = HORIZONTAL_LIMIT / peak if peak > HORIZONTAL_LIMIT else 1.0
    return multiplier * value, multiplier


def one_donor(section, model, length, load, background):
    design = dict(section, length_m=length, initial_tangent=np.array([0.0, 0.0, 1.0]),
                  profiles=[dict(lo=0.0, hi=length, wob=load)])
    shape, gain = model["shape"], model["gain"]
    exact, exact_peak = integrate(design, shape, gain)
    forcing, operator = vertical_force_parameters(section, shape, gain, load)
    down_dip = axis(section)
    bed_strike = strike(section["down_dip_azimuth_deg"])[:2]
    dip_rate, strike_rate = (float(v @ operator @ v) for v in (down_dip, bed_strike))
    np.testing.assert_allclose(bed_strike @ operator @ down_dip, 0.0, atol=1e-12)
    np.testing.assert_allclose(bed_strike @ forcing, 0.0, atol=1e-12)
    dip_forcing = float(down_dip @ forcing)
    finite_raw = dip_rate * length < TENSOR_OVERFLOW_LIMIT
    stable, stable_peak = kernels_result(min(dip_rate, 0.0), dip_forcing, down_dip, length)
    stable, stable_factor = within_inclination(stable, stable_peak)
    if finite_raw:
        linear, peak = kernels_result(dip_rate, dip_forcing, down_dip, length)
        ref, ref_peak = linearized(design, shape, gain, np.zeros(2), 0.0)
        np.testing.assert_allclose(linear, ref, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(peak, ref_peak, atol=1e-12, rtol=1e-12)
        limited, factor = within_inclination(linear, peak)
    else:
        # The finite explicit fallback is declared as part of the diagnostic policy.
        linear, limited, peak, factor = stable, stable, None, None
    dip = float(section["dip_deg"])
    dip_sq = np.sin(np.deg2rad(dip)) ** 2
    rate = 0.005 + model["gamma"] * load / 100.0 * dip_sq / (dip_sq + STRIKE_SCALE)
    reuse = float(-np.expm1(-rate * length) / (rate * length))
    forces = dict(exact=exact, linear=linear, linear_limited=limited, nonamplifying_limited=stable)
    districts = {k: reuse * value + (1 - reuse) * background for k, value in forces.items()}
    detail = dict(interval=section["interval_id"], well=section["well"], dip_deg=dip,
                  downdip_deg=float(section["down_dip_azimuth_deg"]), prior_WOB_kN=load,
                  exact_numeric_sampled_peak_deg=exact_peak, linear_peak_horizontal=peak,
                  linear_peak_deg=float(np.rad2deg(np.arcsin(peak))) if peak is not None and peak <= 1 else None,
                  operator_eigen_lengths=[dip_rate * length, strike_rate * length], overflow_fallback=not finite_raw,
                  predicted_first_3deg_length_m=first_three_degree_length(dip_rate, dip_forcing),
                  dip_force_per_m=dip_forcing,
                  linear_peak_above_3deg=peak is None or peak > HORIZONTAL_LIMIT,
                  exact_numeric_sampled_peak_above_3deg=exact_peak > INCLINATION_LIMIT_DEG,
                  forcing_limiting_fraction=factor, positive_modes_suppressed=max(dip_rate, strike_rate) > 0.0,
                  suppressed_then_limited_fraction=stable_factor, district_weight=reuse,
                  gao_EN_m={k: value.tolist() for k, value in forces.items()},
                  district_EN_m={k: value.tolist() for k, value in districts.items()})
    return forces, districts, detail


def compare(a, b):
    norms = np.linalg.norm(a), np.linalg.norm(b)
    angle = None
    if min(norms) >= 0.01:
        cross = a[0] * b[1] - a[1] * b[0]
        angle = float(np.rad2deg(np.arctan2(abs(cross), a @ b)))
    return dict(endpoint_difference_m=float(np.linalg.norm(a - b)), bearing_difference_deg=angle)


def run_case(case, lengths, sections, loads, legacy_closed_folds=None):
    original = by_interval(case["rows"])
    well_map = defaultdict(list)
    for section in sections.values():
        well_map[section["well"]].append(section)
    rows, inputs = [], {}
    for fold_id, fold in sorted(case["folds"].items()):
        train = [section for well in fold["train"] for section in well_map[well]]
        model = fold["gao_fit"]
        if legacy_closed_folds is not None:
            archive = legacy_closed_folds[fold_id]
            assert archive["train"] == fold["train"] and archive["test"] == fold["test"]
            model = dict(model, gamma=archive["gamma"], regional=archive["background"])
        for uid, target in fold["targets"].items():
            reference = original[uid]
            observed = reference["district_gao"]
            length = target["length_hat_m"]
            regional = vector(reference["regional"], "predicted")
            if "donors" in target:
                donors = [sections[k] for k in target["donors"]]
            else:
                donors = [s for s in train if s["surface_top"] == observed["layer"]]
            assert set(s["well"] for s in donors) <= set(fold["train"])
            calculated = {}
            detail = []
            if length is not None:
                assert model and donors
                weighted_updip = -equal_wells(train, axis)
                background = length * np.linalg.norm(model["regional"]) * weighted_updip / np.linalg.norm(weighted_updip)
                one = {}
                for donor in donors:
                    key = donor["interval_id"]
                    force, district, witness = one_donor(donor, model, length, loads[key], background)
                    one[key] = dict(gao=force, district_gao=district)
                    detail.append(witness)
                for prefix in ("gao", "district_gao"):
                    for suffix in FORCES:
                        calculated[f"{prefix}_{suffix}"] = equal_wells(donors, lambda donor: one[donor["interval_id"]][prefix][suffix])
            else:
                calculated = {f"{prefix}_{suffix}": np.zeros(2) for prefix in ("gao", "district_gao") for suffix in FORCES}
            for suffix in FORCES:
                calculated[f"project_region_{suffix}"] = project_to_district(regional, calculated[f"district_gao_{suffix}"])
            for prefix in ("gao", "district_gao", "project_region"):
                if prefix in reference:
                    np.testing.assert_allclose(calculated[f"{prefix}_exact"], vector(reference[prefix], "predicted"), atol=1e-8, rtol=0)
            comparisons = {prefix: {k: compare(calculated[f"{prefix}_{k}"], calculated[f"{prefix}_exact"])
                                    for k in FORCES if k != "exact"}
                           for prefix in ("gao", "district_gao", "project_region")}
            inputs[uid] = dict(fold=fold_id, planned_length_m=length, train=fold["train"],
                               model=model, individual_donors=detail, comparisons_to_numeric=comparisons)
            rows.extend(record(name, observed, value) for name, value in calculated.items())
            rows.extend(record(name, observed, vector(reference[name], "predicted")) for name in ("entry", "regional"))
    assert set(inputs) == set(lengths)
    validity = Counter()
    lengths_stressed = []
    for case_input in inputs.values():
        if case_input["individual_donors"]:
            validity["supported_targets"] += 1
        for donor in case_input["individual_donors"]:
            validity["donor_calls"] += 1
            for flag in ("linear_peak_above_3deg", "exact_numeric_sampled_peak_above_3deg", "overflow_fallback", "positive_modes_suppressed"):
                validity[flag] += donor[flag]
        if any(r["linear_peak_above_3deg"] for r in case_input["individual_donors"]):
            validity["targets_with_linear_out_of_domain_donor"] += 1
            lengths_stressed.append(case_input["planned_length_m"])
    metrics = scores(rows, lengths)
    rows_by_interval = by_interval(rows)
    changed = {prefix: [uid for uid, choices in rows_by_interval.items()
                        if choices[f"{prefix}_exact"]["joint_pass"] != choices[f"{prefix}_linear"]["joint_pass"]]
               for prefix in ("gao", "district_gao", "project_region")}
    return dict(rows=rows, metrics=metrics, inputs=inputs, validity=dict(validity),
                out_of_domain_lengths_m=lengths_stressed, changed_joint_decisions=changed)


def mapped_spatial_cases(mapped, reference):
    frozen_folds, earlier_folds = {}, {}
    earlier_by_interval = {uid: (fold, values) for fold in reference["closed"]["design_earlier"]["folds"].values()
                           for uid, values in fold["targets"].items()}
    lengths = reference["closed"]["lengths_m"]
    for row in mapped["audit"]:
        uid, zone = row["uid"], row["zone"]
        assert row["actual_L"] == lengths[uid]
        frozen = reference["natural"]["spatial"]["design"]["folds"][zone]
        earlier = reference["natural"]["spatial"]["design_earlier"]["folds"][zone]
        given_fold, given_earlier = earlier_by_interval[uid]
        assert row["drift_donors"] == frozen["train"]
        assert earlier["train"] == given_fold["train"] and earlier["gao_fit"] == given_fold["gao_fit"]
        assert set(given_earlier["mapped_thickness_by_well_m"]) <= set(row["thickness_donors"])
        frozen_folds.setdefault(zone, dict(frozen, targets={}))["targets"][uid] = dict(length_hat_m=row["Lhat"])
        earlier_folds.setdefault(zone, dict(earlier, targets={}))["targets"][uid] = given_earlier
    return dict(design=dict(rows=mapped["tests"]["donor_thickness_design"]["rows"], folds=frozen_folds),
                design_earlier=dict(rows=reference["closed"]["design_earlier"]["rows"], folds=earlier_folds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    mapped_spatial = LEGACY / "closed_layer_gao_design_spatial.json"
    sources = [BASE, PATHS["natural"], PATHS["wob"], PATHS["folds"], mapped_spatial]
    base, natural, load_archive, folds, mapped = map(read, sources)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes, _ = legacy.raw_nodes(natural)
    sections, _, _ = prepare(natural, nodes, set(), "entry")
    sections = {s["interval_id"]: s for s in sections}
    loads = {r["interval"]: r["prior_report"]["wob_kN"] for r in load_archive["audit"] if r["split"] == "development"}
    scope = dict(
        scope="Retrospective fixed exit cohorts, vertical design entry. All physical parameters, earlier-well assignments, loads, and predicted thickness match the frozen numerical branch.",
        formula="For h'=f+A h, h(0)=0, pure vertical entry in one donor's constant orthotropic bed excites only the dip eigenvector e. D=e (e dot f) L^2 phi2(lambda_dip L), where phi2(x)=(exp(x)-1-x)/x^2 and phi2(0)=1/2. The tangent is e (e dot f) L phi1(lambda_dip L). A donor-level exponential-weighted district blend is applied after the pure force calculation.",
        safeguard="Keep fitted shape and gain. Vertical-entry linear_limited attenuates the constant forcing if needed to bound the analytic peak at three degrees. nonamplifying_limited additionally replaces a positive active eigenvalue by zero, preserving entry forcing. Both are distinct diagnostic equations. If active lambda*L reaches 600 the two linear variants report the finite nonamplifying fallback and flag the donor. A null predicted first threshold length means no crossing under indefinite fixed inputs in this linear equation.",
        chronology="Earlier uses the frozen earlier-valid-report proxy and known map-version limitations. Primary actual thickness and endpoints appear only in evaluation.",
    )
    result = dict(protocol=scope, closed={}, closed_spatial={}, natural={}, input_sha256={p.name:digest(p) for p in sources})
    mapped_cases = mapped_spatial_cases(mapped, base)
    for stage in STAGES:
        part = base["closed"]
        frozen = folds["whole_well"]["fits"] if stage == "design" else None
        result["closed"][stage] = run_case(part[stage], part["lengths_m"], sections, loads, frozen)
        frozen_spatial = folds["spatial"]["fits"] if stage == "design" else None
        result["closed_spatial"][stage] = run_case(mapped_cases[stage], part["lengths_m"], sections, loads, frozen_spatial)
    lengths = base["natural"]["lengths_m"]
    for mode in MODES:
        result["natural"][mode] = {stage: run_case(base["natural"][mode][stage], lengths, sections, loads) for stage in STAGES}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    for mode, part in [("closed", result["closed"]), ("closed_spatial", result["closed_spatial"]), *result["natural"].items()]:
        for stage, check in part.items():
            print(mode, stage, check["validity"])
            for name in ("gao_exact", "gao_linear", "district_gao_exact", "district_gao_linear", "project_region_exact",
                         "project_region_linear", "project_region_nonamplifying_limited", "regional"):
                m = check["metrics"][name]
                print(f"  {name} {m['joint_count']}/{m['sections']} ({m['bearing_count']} bearing) {m['vector_RMSE_m']:.6f} m")


if __name__ == "__main__":
    main()
