"""Extend the independent-well protocol with the frozen Triassic comparisons."""

import argparse
from pathlib import Path

import numpy as np

import paper2_blind_validation as blind
from paper2_diary_layer_support import RESEARCH
from paper2_gao_full_benchmark import Benchmark, INPUT, T, integrate, verify_equivalence
from paper2_stratified_drift_discovery import forecast_formula, tangent_disp


BASE_LOCK = RESEARCH/"blind_trial_v1/internal/model_lock.json"
STRIKE_LOCK = RESEARCH/"triassic_archive_validation/internal/triassic_lock.json"
FILES = (Path(__file__), Path(__file__).with_name("paper2_gao_full_benchmark.py"),
         Path(__file__).with_name("paper2_gao_orthotropic_core.py"),
         Path(__file__).with_name("paper2_stratified_drift_discovery.py"))
REFERENCES = ("entry_tangent", "regional_mean_drift", "triassic_mean_drift", "gao_eq12_any", "gao_eq12_any_guard")


def digests():
    return {p.name: blind.sha(p) for p in FILES}


def freeze():
    f_sections, f_edges = (INPUT/n for n in ("验证自然段与独立输入.json", "训练曲率观测.json"))
    base, strike, sections, edges = map(blind.read_json, (BASE_LOCK, STRIKE_LOCK, f_sections, f_edges))
    blind.verify_lock(base)
    verify_equivalence()
    sections = [s for s in sections if s["surface_top"] == T]
    ids = {s["interval_id"] for s in sections}
    classical = Benchmark(sections, [e for e in edges if e["interval_id"] in ids])
    shapes = classical.select(classical.wells)
    if {s["well_code"] for s in sections} != set(strike["candidate"]["calibration_well_codes"]):
        raise ValueError("Calibration wells differ between the Triassic models")
    return {"version": 1, "base_lock": base, "implementation_sha256": digests(),
            "candidate": strike["candidate"], "triassic_rate_EN": strike["references"]["triassic_rate_EN"],
            "classical": {n: {"h": h, "gain_per_m": classical.gain(classical.wells, h)}
                          for n, h in shapes.items() if h is not None},
            "input_sha256": {p.name: blind.sha(p) for p in (BASE_LOCK, STRIKE_LOCK, f_sections, f_edges)},
            "eligibility": {"formation": T, "reference_models": REFERENCES,
                            "analysis_unit": "physical_well", "joint_improvement": "lower vector RMSE and common-sample azimuth MAE"}}


def predict(lock, bundle):
    if any(r["formation"] != T for r in bundle["sections"]):
        raise ValueError("The Triassic protocol requires the verified Z (T) interval")
    result = blind.predict(lock["base_lock"], bundle)
    region = np.asarray(lock["base_lock"]["models"]["regional_mean_drift"]["rate_EN"])
    k = np.array([lock["candidate"]["k_S_per_m"]])
    for r, p in zip(bundle["sections"], result["predictions"]):
        s = {**blind.section_input(r, bundle["scope"]), "dip_deg": r["dip_deg"], "end_MD_m": r["end_md_m"]}
        length = s["length_m"]
        v, outside = forecast_formula(s, (1,), k)
        extra = {"frozen_strike": (v, False), "entry_tangent": (tangent_disp(s), False),
                 "triassic_mean_drift": (np.asarray(lock["triassic_rate_EN"])*length, False)}
        for name, model in lock["classical"].items():
            v, peak = integrate(s, model["h"], model["gain_per_m"])
            extra[name] = (v, False)
            extra[name+"_guard"] = (length*region if peak > 3. else v, peak > 3.)
        p["models"].update({name: {"predicted_EN_m": v.tolist(), "used_regional_fallback": fallback}
                            for name, (v, fallback) in extra.items()})
        p["strike_used_tangent_fallback"] = outside
    return result


def score(lock, predictions, labels):
    result = blind.score(predictions, labels)
    # Restrict matched angles to the candidate plus the five named engineering comparisons.
    selected = {"frozen_strike", *REFERENCES}
    reduced = {**predictions, "predictions": [{**r, "models": {n: p for n, p in r["models"].items() if n in selected}}
                                              for r in predictions["predictions"]]}
    evidence = blind.score(reduced, labels)["metrics"]
    values = {m["model"]: m for m in evidence}
    a = values.get("frozen_strike")
    if a:
        names = ("vector_RMSE_m", "matched_azimuth_MAE_deg")
        gain = {n: {k: values[n][k]-a[k] if a[k] is not None and values[n][k] is not None else None for k in names}
                for n in REFERENCES}
        result["triassic_joint_comparison"] = {"metrics": evidence, "gains_vs_references": gain,
            "point_estimates_improve_both_on_all": all(v is not None and v > 0 for q in gain.values() for v in q.values())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, fields in (("freeze", ("output",)), ("predict", ("lock", "inputs", "output")),
                         ("score", ("lock", "forecast", "labels", "output"))):
        sub = commands.add_parser(mode)
        for field in fields:
            sub.add_argument(field, type=Path)
        if mode == "score":
            sub.add_argument("--forecast-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        result = freeze()
    else:
        lock = blind.read_json(args.lock)
        if lock["version"] != 1 or lock["implementation_sha256"] != digests():
            raise ValueError("Implementation differs from the Triassic lock")
        blind.verify_lock(lock["base_lock"])
        if args.mode == "predict":
            result = predict(lock, blind.read_json(args.inputs))
            result.update(model_lock_sha256=blind.sha(args.lock), input_sha256=blind.sha(args.inputs))
        else:
            if blind.sha(args.forecast) != args.forecast_sha256:
                raise ValueError("Forecast digest differs from the sealed copy")
            forecasts = blind.read_json(args.forecast)
            if forecasts["model_lock_sha256"] != blind.sha(args.lock):
                raise ValueError("Forecasts are for a different model lock")
            result = score(lock, forecasts, blind.read_json(args.labels))
            result.update(forecast_sha256=args.forecast_sha256, outcome_sha256=blind.sha(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    blind.write_new(args.output, result)
    print(blind.sha(args.output))


if __name__ == "__main__":
    main()
