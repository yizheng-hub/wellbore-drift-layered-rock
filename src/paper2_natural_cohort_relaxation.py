"""Test an interpretable transition from entrance tangent to background drift."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import warnings

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_diary_layer_support import FROZEN
from paper2_graph_field_validation import prediction_row, regional_rate
from paper2_layer_attitude_transfer import wellheads
from paper2_natural_cohort_benchmarks import support, zones_for
from paper2_stratified_drift_discovery import INPUT, tangent_disp
from paper2_triassic_cross_axis import ARCHIVE, NEW, T, calibrate, local, metrics, predict


TAU = (0., 25., 50., 100., 200., 400., 800., 1600., 3200., np.inf)


def memory(length, tau):
    if tau == 0.:
        return np.zeros_like(length)
    x = length/tau
    return -np.expm1(-x)/x if np.isfinite(tau) else np.ones_like(length)


def rates(training):
    found = {"pooled": regional_rate(sorted({s["well"] for s in training}), training)}
    for stage in {s["surface_top"] for s in training}:
        q = [s for s in training if s["surface_top"] == stage]
        wells = sorted({s["well"] for s in q})
        if len(wells) >= 2:
            found[stage] = regional_rate(wells, q)
    return found


def background(s, estimate):
    return s["length_m"]*estimate.get(s["surface_top"], estimate["pooled"])


def crossfit(plate):
    records = []
    for w in sorted({s["well"] for s in plate}):
        rate = rates([s for s in plate if s["well"] != w])
        records.extend((s, background(s, rate)) for s in plate if s["well"] == w)
    return records


def risk(records):
    if len({s["well"] for s, _ in records}) < 2:
        return None
    count = Counter(s["well"] for s, _ in records)
    mass = np.array([1./count[s["well"]] for s, _ in records])/len(count)
    length = np.array([s["length_m"] for s, _ in records])
    observed = np.array([s["true_EN_m"] for s, _ in records])
    entry = np.array([tangent_disp(s) for s, _ in records])
    region = np.array([bg for _, bg in records])
    losses = np.array([mass@np.sum((region+memory(length, tau)[:, None]*(entry-region)-observed)**2, axis=1) for tau in TAU])
    return losses/max(min(losses[0], losses[-1]), 1e-12)


def choose(training):
    matched = {name: crossfit(plate) for name, plate in training.items()}

    def select(parts):
        comparable = [r for r in map(risk, parts) if r is not None]
        if not comparable:
            return None
        return TAU[int(np.argmin(np.max(comparable, axis=0)))]

    global_tau = select(matched.values())
    stage_tau = {stage: select([[item for item in records if item[0]["surface_top"] == stage]
                                for records in matched.values()]) for stage in ("shallow", "deep", "transition")}
    return global_tau, {s: global_tau if v is None else v for s, v in stage_tau.items()}


def serial(fit):
    pool, stage = fit
    finite = lambda t: float(t) if np.isfinite(t) else "entry_limit"
    return {"global_m": finite(pool), "stages_m": {k: finite(v) for k, v in stage.items()}}


def candidate_rows(s, bg, global_tau, stage_tau):
    d, b = tangent_disp(s), bg
    l = s["length_m"]
    return [prediction_row(n, s, v) for n, v in {"entry_tangent": d, "regional_stage_mean": b,
                    "relax_global": b+memory(l, global_tau)*(d-b), "relax_stage": b+memory(l, stage_tau)*(d-b)}.items()]


def paired_evidence(rows):
    slots = defaultdict(dict)
    for r in rows:
        slots[r["well"], r["interval"]][r["model"]] = r
    evidence = {}
    for reference in ("entry_tangent", "regional_stage_mean"):
        wells = defaultdict(list)
        for (well, _), item in slots.items():
            a, b = (item[n] for n in ("relax_stage", reference))
            d = a["direction_abs_error_deg"], b["direction_abs_error_deg"]
            wells[well].append((a["vector_squared_error_m2"], b["vector_squared_error_m2"],
                *(d if None not in d else (np.nan, np.nan))))
        data = {w: [*np.mean(np.array(v)[:, :2], axis=0),
                    *np.mean([d[2:] for d in v if np.isfinite(d[2])], axis=0)]
                for w, v in sorted(wells.items()) if any(np.isfinite(d[2]) for d in v)}
        v = np.array(list(data.values()))

        def gains(matrix):
            m = matrix.mean(axis=-2)
            return np.stack((np.sqrt(m[..., 1])-np.sqrt(m[..., 0]), m[..., 3]-m[..., 2]), axis=-1)

        indices = np.random.default_rng(20261201).integers(len(v), size=(5000, len(v)))
        interval = np.quantile(gains(v[indices]), [.025, .975], axis=0)
        drops = {w: gains(np.delete(v, i, axis=0)).tolist() for i, w in enumerate(data)}
        evidence[reference] = {"wells_with_paired_angles": len(data), "gain_RMSE_m_then_MAE_deg": gains(v).tolist(),
                               "descriptive_95pct_paired_well_intervals": interval.tolist(),
                               "both_win_per_well_count": int(np.sum((v[:, 0] < v[:, 1]) & (v[:, 2] < v[:, 3]))),
                               "fixed_prediction_leave_one_well_gain": drops}
    return evidence


def assess(plates, splits):
    examples, details = {h: [] for h in plates}, []
    for fold, train_wells, test_wells in splits:
        train = {key: [s for s in plate if s["well"] in train_wells] for key, plate in plates.items()}
        fit = choose(train)
        details.append({"fold": fold, "training_wells": len(train_wells), "held_wells": len(test_wells), **serial(fit)})
        for h, plate in plates.items():
            held = [s for s in plate if s["well"] in test_wells]
            bg = rates(train[h])
            for s in held:
                examples[h].extend(candidate_rows(s, background(s, bg), fit[0], fit[1][s["surface_top"]]))
    return {"folds": details, "horizons": {h: {"overall": metrics(data), "paired_evidence": paired_evidence(data),
             "by_stage": {k: metrics([r for r in data if r["layer"] == k]) for k in sorted({r["layer"] for r in data})},
             "predictions": data} for h, data in examples.items()}}


def groups_to_splits(groups):
    for group in sorted(set(groups.values())):
        hold = {w for w, assigned in groups.items() if assigned == group}
        yield group, set(groups)-hold, hold


def chronological_splits(wells, source):
    dates = defaultdict(list)
    for r in legacy.load(source):
        if r["well"] in wells and r["identity_ok"] and r["date_ok"] and not r["duplicate_of"]:
            dates[r["well"]].append(r["date"])
    for cutoff, stop in (("2015-01-01", "2020-01-01"), ("2020-01-01", "2026-01-01")):
        train = {w for w in wells if max(dates[w]) < cutoff}
        held = {w for w in wells if cutoff <= min(dates[w]) < stop}
        yield cutoff, train, held


def compare_on_geology(plates, dev, baseline):
    data = legacy.load(dev)
    classical = legacy.load(baseline)["field_all"]["predictions"]
    rows, folds = [], []
    for w in sorted({s["well"] for s in data}):
        other_runs = {h: [p for p in plate if p["well"] != w] for h, plate in plates.items()}
        fit = choose(other_runs)
        other_dev = [s for s in data if s["well"] != w]
        rates_here = regional_rate(sorted({s["well"] for s in other_dev}), other_dev)
        broad = rates(other_runs["full_run"])
        label = next(s["well_code"] for s in data if s["well"] == w)
        folds.append({"well_code": label, **serial(fit)})
        for s in [q for q in data if q["well"] == w]:
            d = tangent_disp(s)
            l = s["length_m"]
            bg = l*rates_here
            b2 = l*broad["deep"]
            rows.extend(candidate_rows(s, bg, fit[0], fit[1]["deep"]))
            rows.append(prediction_row("relax_with_broader_deep_mean", s, b2+memory(l, fit[1]["deep"])*(d-b2)))
    rows.extend(r for r in classical if r["model"] in {"current_formula", "gao_eq12_any", "gao_eq12_any_guard"})
    return {"metrics": metrics(rows), "folds": folds, "predictions": rows}


def hybrid(s, strike_fit, tau):
    axes, entry, _, _ = local(s)
    d = predict(s, strike_fit)
    side = (axes@d["regional_mean"])[1]
    mixed = side+memory(s["length_m"], tau)*(entry[1]-side)
    d["regional_cross_with_memory"] = axes.T@[(axes@d["strike_only"])[0], mixed]
    return [prediction_row(n, s, v) for n,v in d.items()
            if n in ("entry_tangent", "regional_mean", "strike_only", "regional_cross", "regional_cross_with_memory")]


def triassic_check(plates, paths):
    dev, admission, evidence = map(legacy.load, paths)
    observed = {r["interval"]: r["actual_EN_m"] for r in evidence["intervals"]}
    archived = [{**s, "true_EN_m": observed[s["interval_id"]]} for s in admission["admitted_intervals"] if s["interval_id"] in observed]
    reserve = {s["well_code"] for s in archived}|{"W22", "W40", "W46"}
    trial = {h: [s for s in plate if s["well_code"] not in reserve] for h, plate in plates.items()}
    globally, locally = choose(trial)
    archive_rows = [r for s in archived for r in hybrid(s, calibrate(dev), locally["deep"])]
    dev_rows, tau_audit = [], []
    for s in [p for p in dev if p["surface_top"] == T]:
        locked = choose({h: [p for p in plate if p["well"] != s["well"]] for h, plate in trial.items()})
        tau_audit.append({"held_well": s["well_code"], **serial(locked)})
        dev_rows.extend(hybrid(s, calibrate([r for r in dev if r["well"] != s["well"]]), locked[1]["deep"]))
    return {"excluded_from_memory_fit": sorted(reserve), "fit": serial((globally, locally)), "development_folds": tau_audit,
            "development_loo": metrics(dev_rows), "archive": metrics(archive_rows), "predictions": archive_rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = FROZEN/"primary_连续自然段.csv"
    runs = [r for r in legacy.csv(source) if r["length_m"] >= 30.-legacy.EPS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        obs, _ = legacy.raw_nodes(runs)
        heads = wellheads()
    plates = {h: support(runs, obs, size)[0] for h,size in (("full_run", None), ("100m", 100))}
    wells = {s["well"] for rows in plates.values() for s in rows}
    cases = {"well": {w: w for w in wells}, "spatial": zones_for(wells, heads)}
    if set(cases["spatial"]) != set(cases["well"]):
        raise ValueError("Spatial check needs a wellhead for every evaluated physical well")
    paths = (INPUT/"验证自然段与独立输入.json", ARCHIVE/"archive_admission.json",
             NEW/"triassic_archive_source_check/internal/evidence.json")
    log = FROZEN/"primary_逐条日志账本.json"
    comparison = NEW/"gao_full_benchmark/internal/comparison.json"
    splits = {name: groups_to_splits(groups) for name, groups in cases.items()}
    splits["chronological"] = chronological_splits(wells, log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Two-scale empirical check before geology. Memory fit uses training wells only. The hybrid projection check is retrospective.",
                            "grid_m": ["entry_limit" if np.isinf(t) else t for t in TAU],
                            "protocols": {name: assess(plates, blocks) for name, blocks in splits.items()},
                            "same_geology_cohort": compare_on_geology(plates, paths[0], comparison),
                            "triassic_cross_axis": triassic_check(plates, paths),
                            "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in (source, *paths, log, comparison)}})
