"""Replay the fixed exit baselines and match the natural-interval design information."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper2_dated_wob import FROZEN, INPUT, OUT, legacy, write_new
from paper2_district_two_axis_joint_target import assess
from paper2_gao_full_benchmark import Benchmark, integrate
from paper2_graph_field_validation import prediction_row, summarize
from paper2_linear_force_amplitude import STRIKE_SCALE, fit, prepare, region, with_wob
from paper2_regional_axis_same_amplitude_attribution import axis

MODES = ("whole_well", "spatial")
FIT_MODELS = ("regional", "district_gao")
AT_ENTRY_MODELS = ("gao_eq12", "entry_tangent", "regional_mean", "entry_plus_bias")
OUTPUT = OUT / "exit_baselines_20261202.json"
PATHS = {
    "natural": INPUT / "验证自然段与独立输入.json",
    "diary": FROZEN / "primary_逐条日志账本.json",
    "wob": OUT / "dated_triassic_graph_menu_replay.json",
    "folds": OUT / "all_layer_bedding_equilibrium_sensitivity.json",
    "fit": OUT / "linear_force_amplitude.json",
    "entry": OUT / "prior_text_gate_empirical_benchmark.json",
    "closed": OUT / "closed_layer_gao_design_ablation.json",
    "projected": OUT / "design_amplitude_directional_fit.json",
    "mapped_boundaries": OUT / "closed_layer_donor_exit_audit.json",
}


def model_metrics(rows, lengths):
    by_model = assess(rows, lengths)
    result = {}
    for summary in summarize(rows):
        name = summary["model"]
        records = [r for r in rows if r["model"] == name]
        assert len(records) == len(lengths) and {r["interval"] for r in records} == set(lengths)
        result[name] = dict(
            **summary,
            position_hits=sum(r["vector_squared_error_m2"] <= (.005 * lengths[r["interval"]]) ** 2 for r in records),
            direction_hits=sum(r["direction_abs_error_deg"] is not None and r["direction_abs_error_deg"] <= 15 for r in records),
            joint=by_model[name]["wins"]["0.5/15"],
        )
    return result


def vectors(row, stage):
    return np.array([row[f"{stage}_E_m"], row[f"{stage}_N_m"]])


def equal_wells(items, value):
    wells = sorted({s["well"] for s in items})
    return np.mean([np.mean([value(s) for s in items if s["well"] == w], axis=0) for w in wells], axis=0)


def span_by_well(logs, wells):
    by_well = {}
    for well in sorted(wells):
        eligible = [r for r in logs if r["well"] == well and r["identity_ok"] and r["date_ok"]
                    and r["span_valid"] and (r["footage_m"] or 0) > 0 and not r["duplicate_of"]]
        first = min(eligible, key=lambda r: r["date"])
        last = max(eligible, key=lambda r: r["date"])
        assert first["start_MD_m"] == 0
        by_well[well] = dict(first_drilling_day=first["date"][:10], last_drilling_day=last["date"][:10],
                             first_record=first["record_id"], last_record=last["record_id"])
    return by_well


def fit_earlier(train, edges, tau_m):
    if not train:
        return None
    wells = sorted({s["well"] for s in train})
    if len(wells) > 1:
        return fit(train, train, edges, tau_m)
    # With one well no inner well transfer is possible. Use the fixed reference shape
    # and estimate its effective gain from that donor's curvature only. Use the
    # fixed regional decay without the separately tuned variable contribution.
    shape = (.2, .4)
    ids = {s["interval_id"] for s in train}
    bench = Benchmark(train, [e for e in edges if e["interval_id"] in ids])
    return dict(shape=shape, gain=bench.gain(wells, shape), regional=region(train).tolist(),
                gamma=0., tau_m=tau_m, single_well_fixed_shape=True)


def design_values(target_layer, train, loads, model, length_override=None):
    """Design inputs are the layer label, vertical entry and historical donors."""
    peers = [s for s in train if s["surface_top"] == target_layer]
    geology = peers or train
    audit = dict(
        length_hat_m=None, same_layer_donors=[s["interval_id"] for s in peers],
        donors=[s["interval_id"] for s in geology],
        fallback=None if peers else ("all_training_layers" if train else "no_historical_donor"),
    )
    zero = np.zeros(2)
    if not geology:
        return {name: zero for name in ("gao", "entry", "regional", "district_gao", "same_layer")}, audit

    lengths = [np.median([s["length_m"] for s in geology if s["well"] == well])
               for well in sorted({s["well"] for s in geology})]
    length = audit["length_hat_m"] = float(np.median(lengths) if length_override is None else length_override)

    dip_axis = -equal_wells(train, axis)
    updip = dip_axis / np.linalg.norm(dip_axis)
    background = float(np.linalg.norm(model["regional"]))

    def gao_and_district(section):
        load = loads[section["interval_id"]]
        design = dict(section, length_m=length, initial_tangent=np.array([0., 0., 1.]),
                      profiles=[dict(lo=0., hi=length, wob=load)])
        gao = integrate(design, model["shape"], model["gain"])[0]
        dip2 = np.sin(np.deg2rad(section["dip_deg"])) ** 2
        rate = .005 + model["gamma"] * load / 100 * dip2 / (dip2 + STRIKE_SCALE)
        memory = -np.expm1(-rate * length) / (rate * length)
        return np.stack([gao, memory * gao + (1 - memory) * length * background * updip])

    gao, district = equal_wells(geology, gao_and_district)

    def unit_rate(section):
        return np.asarray(section["true_EN_m"]) / section["length_m"]

    return dict(gao=gao, entry=zero, regional=length * equal_wells(train, unit_rate),
                district_gao=district, same_layer=length * equal_wells(geology, unit_rate)), audit


def matching_entry_values(s, model, a, bias):
    gao = integrate(s, model["shape"], model["gain"])[0]
    length = s["length_m"]
    tangent = np.asarray(s["initial_tangent"][:2])
    return dict(gao_eq12=gao, entry_tangent=length * tangent,
                regional_mean=length * np.asarray(model["regional"]),
                entry_plus_bias=length * (a * tangent + bias))


def check_reproduction(new, old):
    np.testing.assert_allclose(vectors(new, "predicted"), vectors(old, "predicted"), atol=1e-8, rtol=0)
    np.testing.assert_allclose(vectors(new, "actual"), vectors(old, "actual"), atol=1e-8, rtol=0)
    assert new["interval"] == old["interval"] and new["well"] == old["well"] and new["layer"] == old["layer"]


def replay_natural(data, sections, edges, survey_hashes):
    loads = {r["interval"]: r["prior_report"]["wob_kN"] for r in data["wob"]["audit"] if r["split"] == "development"}
    sections = [with_wob(s, loads[s["interval_id"]]) for s in sections]
    edges = [dict(e, wob=loads[e["interval_id"]]) for e in edges]
    wells = {s["well"] for s in sections}
    lengths = {s["interval_id"]: s["length_m"] for s in sections}
    spans = span_by_well(data["diary"], wells)
    assert len(wells) == 4 and len(lengths) == len(sections) == 19
    out = dict(lengths_m=lengths, drilling_report_spans=spans, survey_sha256={r["path"]: r["sha256"] for r in survey_hashes},
               sections={s["interval_id"]: {k: s[k] for k in
                         ("well", "well_code", "surface_top", "start_MD_m", "end_MD_m")} for s in sections})
    for mode in MODES:
        archived = {(r["interval"], r["model"]): r for r in
                    data["folds"][mode]["predictions"] + data["entry"][mode]["rows"]}
        by_stage = {key: dict(rows=[], folds={}) for key in ("at_entry", "design", "design_earlier")}
        for group, allocation in data["folds"][mode]["fits"].items():
            train_wells, test_wells = allocation["train"], allocation["test"]
            assert set(train_wells).isdisjoint(test_wells) and set(train_wells + test_wells) == wells
            test = [s for s in sections if s["well"] in test_wells]
            train = [s for s in sections if s["well"] in train_wells]
            start = min(spans[w]["first_drilling_day"] for w in test_wells)
            earlier_wells = [w for w in train_wells if spans[w]["last_drilling_day"] < start]
            later_wells = sorted(set(train_wells) - set(earlier_wells))
            earlier = [s for s in train if s["well"] in earlier_wells]
            archived_fit = data["fit"]["development"][mode + "_all_layers"]["fits"][group]
            a, bias = data["entry"][mode]["params"][group]
            bias = np.asarray(bias)
            entry = by_stage["at_entry"]
            entry["folds"][group] = dict(train=train_wells, test=test_wells, gao_fit=archived_fit,
                                         entry_plus_bias_params=[a, bias.tolist()])
            for s in test:
                for name, value in matching_entry_values(s, archived_fit, a, bias).items():
                    row = prediction_row(name, s, value)
                    check_reproduction(row, archived[s["interval_id"], name])
                    entry["rows"].append(row)
            early_fit = fit_earlier(earlier, edges, archived_fit["tau_m"])
            for stage, pool, names, model in (
                ("design", train, train_wells, archived_fit),
                ("design_earlier", earlier, earlier_wells, early_fit),
            ):
                current = by_stage[stage]
                fold = current["folds"][group] = dict(
                    train=names, test=test_wells, first_target_drilling_day=start,
                    history_cutoff_exclusions=later_wells, gao_fit=model,
                    targets={}, train_length_hats_m={}, calibration_rows=[], calibration_audit={},
                )
                for s in test:
                    values, audit = design_values(s["surface_top"], pool, loads, model)
                    fold["targets"][s["interval_id"]] = audit
                    current["rows"].extend(prediction_row(name, s, value) for name, value in values.items())
                for s in pool:
                    # Donor geometry and rate for calibration rows omit the row's whole well.
                    # The mechanical parameters remain fitted using all outer-training wells.
                    internal = [d for d in pool if d["well"] != s["well"]]
                    values, audit = design_values(s["surface_top"], internal, loads, model)
                    uid = s["interval_id"]
                    fold["train_length_hats_m"][uid] = audit["length_hat_m"]
                    fold["calibration_audit"][uid] = audit
                    fold["calibration_rows"].extend(prediction_row(name, s, values[name]) for name in FIT_MODELS)

        for part in by_stage.values():
            part["metrics"] = model_metrics(part["rows"], lengths)
        out[mode] = by_stage
    return out


def project_to_district(regional, district):
    norm = np.linalg.norm(district)
    if norm == 0:
        return np.zeros(2)
    unit = district / norm
    return max(0., float(unit @ regional)) * unit


def replay_closed(data, natural, natural_sections):
    base = data["closed"]
    lengths = {r["uid"]: r["actual_L"] for r in base["audit"]}
    hats = {r["uid"]: r["Lhat"] for r in base["audit"]}
    assert len(lengths) == 10
    design_rows = list(base["tests"]["donor_thickness_design"]["rows"])
    entry_rows = list(base["tests"]["donor_thickness_at_top"]["rows"])
    archived = {r["interval"]: r for r in data["projected"]["rows"] if r["model"] == "project_region"}
    groups = {(r["interval"], r["model"]): r for r in design_rows}
    whole_well = natural["whole_well"]
    earlier_rows, earlier_folds, frozen_folds = [], {}, {}
    loads = {r["interval"]: r["prior_report"]["wob_kN"] for r in
             data["wob"]["audit"] if r["split"] == "development"}
    mapped = {(r["well"], r["layer"]): r["L"] for r in data["mapped_boundaries"]["boundaries"]
              if r["kind"] == "map"}
    for uid in lengths:
        reference = groups[uid, "regional"]
        section = dict(interval_id=uid, well_code=reference["well"], surface_top=reference["layer"],
                       true_EN_m=vectors(reference, "actual"))
        value = project_to_district(vectors(reference, "predicted"),
                                    vectors(groups[uid, "district_gao"], "predicted"))
        row = prediction_row("project_region", section, value)
        check_reproduction(row, archived[uid])
        design_rows.append(row)

        well, layer = uid.split("/")
        code = next(s["well_code"] for s in natural_sections if s["well"] == well)
        frozen = whole_well["design"]["folds"][code]
        frozen_folds.setdefault(code, dict(frozen, targets={}))["targets"][uid] = dict(length_hat_m=hats[uid])
        fold = whole_well["design_earlier"]["folds"][code]
        early = earlier_folds.setdefault(code, dict(fold, targets={}))
        thickness_sources = {w: mapped[w, layer] for w in early["train"] if (w, layer) in mapped}
        length = float(np.median(list(thickness_sources.values()))) if thickness_sources else None
        donors = [s for s in natural_sections if s["well"] in early["train"]] if length is not None else []
        values, audit = design_values(layer, donors, loads, early["gao_fit"], length)
        if length is None:
            audit["fallback"] = "no_date_eligible_mapped_thickness"
        early["targets"][uid] = dict(audit, mapped_thickness_by_well_m=thickness_sources)
        values["project_region"] = project_to_district(values["regional"], values["district_gao"])
        earlier_rows.extend(prediction_row(n, section, v) for n, v in values.items())
    return dict(lengths_m=lengths, length_hat_m=hats,
                design=dict(rows=design_rows, metrics=model_metrics(design_rows, lengths), folds=frozen_folds),
                design_earlier=dict(rows=earlier_rows, metrics=model_metrics(earlier_rows, lengths), folds=earlier_folds),
                at_entry=dict(rows=entry_rows, metrics=model_metrics(entry_rows, lengths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = {key: legacy.load(path) for key, path in PATHS.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes, survey_hashes = legacy.raw_nodes(data["natural"])
    sections, edges, _ = prepare(data["natural"], nodes, set(), "entry")
    natural = replay_natural(data, sections, edges, survey_hashes)
    closed = replay_closed(data, natural, sections)
    payload = dict(
        protocol=dict(
            position_tolerance_fraction=.005, bearing_tolerance_deg=15, bearing_min_horizontal_m=.01,
            target="Eight of ten mapped sections and sixteen of nineteen natural intervals.",
            at_entry="Existing same-input comparison uses confirmed target entrance, dated target preceding WOB and actual natural-interval length.",
            design="Target layer label and vertical design are supplied. All trajectory, operation, geological and interval-length information used to make the prediction comes from historical donors. Predicted natural-interval length is the median of donor-well medians in that layer, or the all-layer donor pool with no same-layer donor. Natural intervals are not prospectively located interfaces.",
            design_earlier="Only permitted fold donor wells with last valid nonduplicate footage report earlier than the earliest held well's zero-MD valid first footage report. Complete mapped intervals additionally require a thickness contributor from this date-eligible pool. This does not date the secondary map, electronic well logs or their acquisition by the analyst. Empty support produces zero departure and undefined bearing.",
            calibration="Source wells for each calibration row are other wells in the outer training partition. Mechanical fits may use that row's data within outer training. When there is only one earlier donor, calibration rows have zero predictors and no estimated length.",
            closed="Identical frozen 10 mapped exits and model outputs. The drill-time vintage of the archived attitude map, thickness and nonchronological folds is unverified.",
        ),
        source_sha256={legacy.strict.rel(path): legacy.strict.sha(path) for path in PATHS.values()},
        natural=natural, closed=closed,
    )
    write_new(args.output, payload)
    for mode in MODES:
        for stage, value in natural[mode].items():
            print(mode, stage, {n: (round(r["vector_RMSE_m"], 3), r["joint"]["hit"]) for n, r in value["metrics"].items()})
    for stage in ("design", "design_earlier"):
        print("closed", stage, {n: (round(r["vector_RMSE_m"], 3), r["joint"]["hit"]) for n, r in closed[stage]["metrics"].items()})


if __name__ == "__main__":
    main()

