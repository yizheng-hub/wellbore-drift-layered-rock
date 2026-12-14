"""Compare cross-strike hypotheses while retaining the same Triassic strike law."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_diary_layer_support import RESEARCH
from paper2_drift_graph import STRIKE_SCALE, strike
from paper2_graph_field_validation import prediction_row, regional_rate, summarize
from paper2_stratified_drift_discovery import INPUT, fit_formula, forecast_formula, length_moments, tangent_disp
from paper2_triassic_validation import T


NEW = RESEARCH.parent/"research_20261201"
ARCHIVE = RESEARCH/"triassic_archive_validation/internal"
REFERENCE = ("entry_tangent", "regional_mean", "triassic_mean", "gao_eq12_any")
HYPOTHESES = ("regional_cross", "layer_cross", "relax_cross", "updip_cross", "downdip_cross")


def local(section):
    east, north = strike(section["down_dip_azimuth_deg"])[:2]
    axes = np.array([[east, north], [-north, east]])
    entry = axes@tangent_disp(section)
    dip = np.sin(np.deg2rad(section["dip_deg"]))
    moment = length_moments(section)[1]
    fraction_per_curvature = moment/section["length_m"]*dip**2/(dip**2+STRIKE_SCALE)
    return axes, entry, fraction_per_curvature, moment*dip


def nonnegative_slope(x, y, weights):
    support = x@(weights*x)
    return max(0., float(x@(weights*y)/support)) if support > 1e-20 else 0.


def calibrate(train):
    target = [s for s in train if s["surface_top"] == T]
    counts = Counter(s["well"] for s in target)
    pred, reference, relax, force = [], [], [], []
    for s in target:
        axes, entry, scale, column = local(s)
        pred.append(entry[1])
        reference.append((axes@np.asarray(s["true_EN_m"]))[1])
        relax.append(scale)
        force.append(column)
    u, v, relax, force = map(np.asarray, (pred, reference, relax, force))
    w = np.array([1/counts[s["well"]] for s in target])
    gain = nonnegative_slope(-relax*u, v-u, w)
    coef = fit_formula(target, (1,))
    if coef is None:
        raise ValueError("Strike coefficient is unidentified in a training fold")
    return {"strike_per_m": float(coef[0]),
            "cross_relax_per_m": min(gain, 1/max(float(relax.max()), 1e-12)),
            "updip_per_m": nonnegative_slope(-force, v-u, w),
            "downdip_per_m": nonnegative_slope(force, v-u, w),
            "regional_rate": regional_rate(sorted({s["well"] for s in train}), train).tolist(),
            "triassic_rate": regional_rate(sorted(counts), target).tolist()}


def predict(s, fit):
    axes, entry, relax, force = local(s)
    strike_disp = forecast_formula(s, (1,), np.array([fit["strike_per_m"]]))[0]
    strike_value = (axes@strike_disp)[0]
    length = s["length_m"]
    regional = length*np.array(fit["regional_rate"])
    stratified = length*np.array(fit["triassic_rate"])
    along_region, cross_region = axes@regional
    cross_options = {"regional_cross": cross_region, "layer_cross": (axes@stratified)[1],
                     "relax_cross": entry[1]*(1-min(1., fit["cross_relax_per_m"]*relax)),
                     "updip_cross": entry[1]-fit["updip_per_m"]*force,
                     "downdip_cross": entry[1]+fit["downdip_per_m"]*force}
    result = {"entry_tangent": tangent_disp(s), "strike_only": strike_disp, "regional_mean": regional,
              "triassic_mean": stratified, "regional_strike_entry_cross": axes.T@[along_region, entry[1]]}
    for name, cross in cross_options.items():
        v = axes.T@[strike_value, cross]
        result[name] = v if np.linalg.norm(v) <= length*np.sin(np.deg2rad(3.)) else strike_disp
    return result


def metrics(rows):
    paired = Counter(r["interval"] for r in rows if r["direction_abs_error_deg"] is None)
    common = {s["model"]: s["azimuth_MAE_deg"] for s in summarize([r for r in rows if r["interval"] not in paired])}
    return [{**m, "matched_azimuth_MAE_deg": common.get(m["model"])} for m in summarize(rows)]


def leave_out_select(train):
    rows = []
    for test in [s for s in train if s["surface_top"] == T]:
        model = calibrate([s for s in train if s["well"] != test["well"]])
        rows.extend(prediction_row(name, test, v) for name, v in predict(test, model).items())
    scores = {s["model"]: s for s in metrics(rows)}
    v0 = max(min(scores[n]["vector_RMSE_m"] for n in REFERENCE if n in scores), 1e-12)
    a0 = max(min(scores[n]["matched_azimuth_MAE_deg"] for n in REFERENCE
                 if n in scores and scores[n]["matched_azimuth_MAE_deg"] is not None), 1e-12)
    ranks = {}
    for name in ("strike_only", *HYPOTHESES):
        point = scores[name]
        direction = point["matched_azimuth_MAE_deg"]
        ranks[name] = max(point["vector_RMSE_m"]/v0, direction/a0 if direction is not None else 180/a0)
    return min(ranks, key=ranks.get), ranks


def rows_for(s, fit, choice):
    vals = predict(s, fit)
    return [prediction_row(name, s, v) for name, v in {**vals, "development_selected": vals[choice]}.items()]


def extract(row, field):
    return np.array([row[f"{field}_{axis}_m"] for axis in ("E", "N")])


def archive_sensitivity(admission, observations, fit, choice, comparison):
    references = {r["interval"]: r for r in comparison if r["model"] == "gao_eq12_any"}
    sections = {s["interval_id"]: s for s in admission["admitted_intervals"] if not s["in_development"]}
    choices = []
    for record in observations["intervals"]:
        s = sections[record["interval"]]
        gao = references[s["interval_id"]]
        originals = {**s, "true_EN_m": record["actual_EN_m"]}
        options = [rows_for(originals, fit, choice)+[gao]]
        for alt in record["alternate_sources"]:
            t, = [r for r in alt["alternate_input_and_label"] if r["model"] == "entry_tangent"]
            h = extract(t, "predicted")/s["length_m"]
            variant = {**s, "true_EN_m": alt["actual_EN_m"],
                       "initial_tangent": np.r_[h, np.sqrt(max(0., 1.-h@h))]}
            options.append(rows_for(variant, fit, choice))
        choices.append(options)
    primary = [r for group in choices for r in group[0]]
    sensitivity = {}
    for name in ("development_selected", *HYPOTHESES):
        outcomes = []
        for pick in product(*choices):
            selected = {m["model"]: m for m in metrics([r for group in pick for r in group if r["model"] != "gao_eq12_any"])}
            outcomes.append([selected[name][key]-selected["regional_mean"][key]
                             for key in ("vector_RMSE_m", "matched_azimuth_MAE_deg")])
        ranges = np.array(outcomes)
        sensitivity[name] = {"both_improve": int(np.sum(np.all(ranges < 0., axis=1))), "total": len(outcomes),
                             "range_delta_vs_regional": np.stack((ranges.min(axis=0), ranges.max(axis=0))).tolist()}
    return {"metrics": metrics(primary), "predictions": primary, "alternate_sources": sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = INPUT/"验证自然段与独立输入.json"
    evidence = NEW/"triassic_archive_source_check/internal/evidence.json"
    baseline = NEW/"gao_full_benchmark/internal/comparison.json"
    admission = ARCHIVE/"archive_admission.json"
    data, controls, code, observed = map(legacy.load, (source, baseline, admission, evidence))
    analysis, fits = [], []
    for section in [s for s in data if s["surface_top"] == T]:
        train = [s for s in data if s["well"] != section["well"]]
        fitted = calibrate(train)
        model, scores = leave_out_select(train)
        fits.append({"held": section["well_code"], "selected": model, "training_scores": scores, "fit": fitted})
        analysis.extend(rows_for(section, fitted, model))
    analysis.extend(r for r in controls["field_triassic"]["predictions"] if r["model"] == "gao_eq12_any")
    fitted = calibrate(data)
    model, scores = leave_out_select(data)
    archive = archive_sensitivity(code, observed, fitted, model, controls["archive_configuration_unknown"]["predictions"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Training-only fits and nested selection. The already-inspected archive is a sensitivity set, with unconfirmed BHA.",
                           "development": {"metrics": metrics(analysis), "folds": fits, "predictions": analysis},
                           "full_development_fit": fitted, "selected": model, "selection_scores": scores, "archive": archive,
                           "sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in (source, evidence, baseline, admission)}})


if __name__ == "__main__":
    main()
