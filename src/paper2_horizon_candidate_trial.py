"""Freeze the prospective Triassic horizon formula and score registered forecasts."""

import argparse
from pathlib import Path

import numpy as np

import paper2_blind_validation as blind
import paper2_triassic_blind as triassic
from paper2_relaxed_physics_law import exact_prediction
from paper2_stratified_drift_discovery import entry_basis
from paper2_triassic_cross_axis import NEW


EXPERIMENT = NEW/"cross_axis/internal/relaxed_physics_validation.json"
BASE = NEW/"triassic_blind/internal/model_lock.json"
CODE = (Path(__file__), Path(__file__).with_name("paper2_relaxed_physics_law.py"))
PRIMARY = "horizon_strike_prior_wob"
COMPARISONS = (*triassic.REFERENCES, "horizon_only")


def digests():
    return {p.name: blind.sha(p) for p in CODE}


def lock_model():
    design = blind.read_json(EXPERIMENT)
    base = blind.read_json(BASE)
    if base["version"] != 1 or base["implementation_sha256"] != triassic.digests():
        raise ValueError("The underlying Triassic lock does not match its code")
    return {"version": 1, "base": base, "primary": PRIMARY, "references": COMPARISONS,
            "tau_m": design["fits"]["archive"]["fit"]["global_m"],
            "k_per_m": {PRIMARY: design["fits"]["preceding_wob_calibration"]["calibration_per_m"]["relaxed_strike"][0],
                         "horizon_strike_realized_wob": design["fits"]["archive"]["geological_coefficients_per_m"]["relaxed_strike"][0]},
            "input_sha256": {p.name: blind.sha(p) for p in (BASE, EXPERIMENT)}, "implementation_sha256": digests()}


def predict(lock, bundle):
    result = triassic.predict(lock["base"], bundle)
    regional = np.asarray(lock["base"]["base_lock"]["models"]["regional_mean_drift"]["rate_EN"])
    for original, row in zip(bundle["sections"], result["predictions"]):
        s = {**blind.section_input(original, bundle["scope"]), "dip_deg": original["dip_deg"]}
        base, _ = exact_prediction(s, regional, lock["tau_m"], np.zeros(2))
        row["models"]["horizon_only"] = {"predicted_EN_m": base.tolist(), "used_regional_fallback": False}
        row["horizon_only_fallback_models"] = []
        for name, k in lock["k_per_m"].items():
            value, peak = exact_prediction(s, regional, lock["tau_m"], k*entry_basis(s)[1, :2])
            fallback = peak > np.sin(np.deg2rad(3.))
            row["models"][name] = {"predicted_EN_m": (base if fallback else value).tolist(), "used_regional_fallback": False}
            if fallback:
                row["horizon_only_fallback_models"].append(name)
    return result


def score(lock, forecasts, labels):
    result = triassic.score(lock["base"], forecasts, labels)
    group = {lock["primary"], *lock["references"]}
    restricted = {**forecasts, "predictions": [{**p, "models": {k:v for k,v in p["models"].items() if k in group}}
                                               for p in forecasts["predictions"]]}
    comparison = blind.score(restricted, labels)["metrics"]
    values = {v["model"]: v for v in comparison}
    primary = values.get(lock["primary"])
    if primary is not None:
        names = ("vector_RMSE_m", "matched_azimuth_MAE_deg")
        gain = {ref: {k: values[ref][k]-primary[k] if None not in (values[ref][k], primary[k]) else None for k in names}
                for ref in lock["references"]}
        result["horizon_joint_comparison"] = {"metrics": comparison, "gains_vs_references": gain,
            "point_estimates_improve_both_on_all": all(x is not None and x > 0 for g in gain.values() for x in g.values())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, arguments in (("freeze", ("output",)), ("predict", ("lock", "input", "output")),
                            ("score", ("lock", "forecast", "labels", "output"))):
        cmd = sub.add_parser(name)
        for arg in arguments:
            cmd.add_argument(arg, type=Path)
        if name == "score":
            cmd.add_argument("--forecast-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        result = lock_model()
    else:
        lock = blind.read_json(args.lock)
        if lock["version"] != 1 or lock["implementation_sha256"] != digests() or lock["base"]["implementation_sha256"] != triassic.digests():
            raise ValueError("The code does not match the frozen model")
        if args.mode == "predict":
            result = predict(lock, blind.read_json(args.input))
            result.update(model_lock_sha256=blind.sha(args.lock), input_sha256=blind.sha(args.input))
        else:
            if blind.sha(args.forecast) != args.forecast_sha256:
                raise ValueError("Forecast digest differs from the pre-release record")
            forecasts = blind.read_json(args.forecast)
            if forecasts["model_lock_sha256"] != blind.sha(args.lock):
                raise ValueError("The forecast belongs to a different lock")
            result = score(lock, forecasts, blind.read_json(args.labels))
            result.update(forecast_sha256=args.forecast_sha256, label_sha256=blind.sha(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    blind.write_new(args.output, result)
    print(blind.sha(args.output))


if __name__ == "__main__":
    main()
