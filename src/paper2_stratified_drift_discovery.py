"""Test compact bedding-relative drift laws on matched in-coverage natural sections."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

import paper2_classical_adaptation_20261023 as legacy
import paper2_natural_gao_comparison_20261101 as gao
from paper2_blind_validation import forecast_one
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_drift_graph import Discovery, fields, strike
from paper2_graph_field_validation import prediction_row, regional_rate, summarize
from paper2_integral_support_audit import minimum_curvature_delta
from paper2_layer_attitude_transfer import gradient, wellheads


INPUT = RESEARCH/"four_well_causal_pose/internal"
RAW_POSE = RESEARCH/"four_well_inputs/internal/验证自然段与独立输入.json"
TERMS = ("normal", "strike", "vertical")
GRAPHS = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
FIXED = (0, 1)
REFERENCES = ("entry_tangent", "block_rate", "layer_rate", "gao_calibrated")
OUTLIER_MAIN = ("entry_tangent", "block_rate", "gao_calibrated", "endpoint_normal_strike", "integrated_normal_strike")


def make_zones(surfaces, heads, with_gradient):
    """Spatial proxy based only on source geology and surveyed positions."""
    wells = sorted(surfaces)
    xy = np.array([heads[w]["xy"] for w in wells])
    fit = (xy-xy.mean(axis=0))/4000.
    if with_gradient:
        slopes = []
        for well in wells:
            slopes.append(np.concatenate([
                gradient(surfaces[well][layer]["dip"], surfaces[well][layer]["dip_azimuth"])
                for layer in ("Z (T)", "Z (P)")
            ]))
        fit = np.column_stack((fit, np.array(slopes)/.045))
    ids = cut_tree(linkage(fit, method="ward"), n_clusters=[3]).ravel()
    return {w: f"Z{int(zone)+1}" for w, zone in zip(wells, ids)}


def prepare_sections(sections, logs, zones):
    byid = {r["record_id"]: r for r in logs}
    result = []
    for s in sections:
        length = s["length_m"]
        change = []
        for p in s["profiles"]:
            log = byid[p["record_id"]]
            if not (log["identity_ok"] and log["operation_class"] == "natural_inferred"):
                raise ValueError("Operation no longer admissible in frozen sample")
            change.append(log["configuration_during"])
        if abs(sum(p["hi"]-p["lo"] for p in s["profiles"])-length) > legacy.EPS:
            raise ValueError("Daily profiles do not cover the evaluation interval")
        assert s["initial_tangent_available_MD_m"] <= s["start_MD_m"]
        result.append({
            **s, "zone": zones[s["well"]], "bha": change[0] if len(set(change)) == 1 else "mixed_config",
            "surface_wob_min": min(p["wob"] for p in s["profiles"]),
            "surface_wob_max": max(p["wob"] for p in s["profiles"]),
            "surface_rpm_min": min(p["rpm"] for p in s["profiles"]),
            "surface_rpm_max": max(p["rpm"] for p in s["profiles"]),
        })
    return result


def entry_basis(s, rotation=0):
    t = np.asarray(s["initial_tangent"])
    beta, phi = np.deg2rad([s["dip_deg"], s["down_dip_azimuth_deg"]+rotation])
    n = np.array([-np.sin(beta)*np.sin(phi), -np.sin(beta)*np.cos(phi), np.cos(beta)])
    return fields(t, n, strike(np.rad2deg(phi)), 100., 90.)[:3]


def length_moments(s):
    """Integrals of WOB/100 and of remaining length times WOB/100."""
    end = s["end_MD_m"]
    total, moment = 0., 0.
    for p in s["profiles"]:
        a, b = p["lo"], p["hi"]
        total += (p["wob"]/100.)*(b-a)
        moment += (p["wob"]/100.)*(b-a)*(end-(a+b)/2)
    return total, moment


def tangent_disp(s):
    return s["length_m"]*np.array(s["initial_tangent"][:2])


def design(s, terms, rotation=0):
    return length_moments(s)[1]*entry_basis(s, rotation)[list(terms), :2].T


def fit_formula(sections, terms, rotation=0):
    counts = Counter(s["well"] for s in sections)
    w = np.array([1/np.sqrt(counts[s["well"]]) for s in sections])
    x = np.concatenate([weight*design(s, terms, rotation) for weight, s in zip(w, sections)])
    y = np.concatenate([weight*(np.asarray(s["true_EN_m"])-tangent_disp(s)) for weight, s in zip(w, sections)])
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale < 1e-12) or np.linalg.matrix_rank(x/scale) != len(terms):
        return None
    return np.linalg.lstsq(x/scale, y, rcond=None)[0]/scale


def forecast_formula(s, terms, coefficients, rotation=0):
    t = np.asarray(s["initial_tangent"])
    baseline = tangent_disp(s)
    if coefficients is None:
        return baseline, True
    basis = entry_basis(s, rotation)[list(terms)]
    total, moment = length_moments(s)
    curvature_per_wob = coefficients@basis
    terminal = t+total*curvature_per_wob
    end_angles = [np.rad2deg(np.arctan2(np.linalg.norm(q[:2]), q[2])) for q in (t, terminal)]
    if max(end_angles) > 3.+1e-10:
        return baseline, True
    return baseline+moment*curvature_per_wob[:2], False


def direction_evidence(sections, original_pose):
    """Signed apparent drift relative to entrance, per physical well and stratum."""
    original = {s["interval_id"]: s for s in original_pose}
    grouped = defaultdict(list)
    for s in sections:
        phi = np.deg2rad(s["down_dip_azimuth_deg"])
        axes = np.array([[-np.sin(phi), -np.cos(phi)], [np.cos(phi), -np.sin(phi)]])
        actual = np.array(s["true_EN_m"])
        alternative = original[s["interval_id"]]
        if not np.allclose(actual, alternative["true_EN_m"], atol=1e-8, rtol=0):
            raise ValueError("Entry sensitivity would change trajectory outcomes")
        key = (s["surface_top"], s["bha"], s["zone"], s["well_code"])
        grouped[key].append((s, axes@(actual-tangent_disp(s)), axes@(actual-tangent_disp(alternative))))

    def direction(v):
        if abs(v[0]) >= abs(v[1]):
            return "updip" if v[0] > 0 else "downdip"
        return "along_strike"

    rows = []
    for (layer, bha, zone, well), data in sorted(grouped.items()):
        ss, main, check = zip(*data)
        length = sum(s["length_m"] for s in ss)
        a, b = np.sum(main, axis=0)*100./length, np.sum(check, axis=0)*100./length
        rows.append({
            "layer": layer, "bha": bha, "zone": zone, "well_code": well, "sections": len(ss), "length_m": length,
            "updip_m_per_100m": float(a[0]), "strike_m_per_100m": float(a[1]),
            "direction": direction(a), "direction_with_at_boundary_pose": direction(b),
            "signed_strike": int(np.sign(a[1])) if direction(a) == "along_strike" else None,
            "wob_midpoint_range_kN": [min(s["surface_wob_min"] for s in ss), max(s["surface_wob_max"] for s in ss)],
            "rpm_midpoint_range": [min(s["surface_rpm_min"] for s in ss), max(s["surface_rpm_max"] for s in ss)],
        })
    groups = defaultdict(list)
    for r in rows:
        groups[(r["layer"], r["bha"])].append(r)
    report = []
    for (layer, bha), rr in sorted(groups.items()):
        directions = Counter(r["direction"] for r in rr)
        stable = [r for r in rr if r["direction"] == r["direction_with_at_boundary_pose"]]
        counts = Counter(r["direction"] for r in stable)
        report.append({
            "layer": layer, "bha": bha, "wells": len(rr), "zones": len({r["zone"] for r in rr}),
            "observed_directions": dict(directions), "entry_robust_directions": dict(counts),
            "robust_zone_count_by_direction": {d: len({r["zone"] for r in stable if r["direction"] == d}) for d in counts},
            "robust_strike_sides": [r["signed_strike"] for r in stable if r["direction"] == "along_strike"],
        })
    return rows, report


def validate(sections, edges, assignments):
    codes = {s["well"]: s["well_code"] for s in sections}
    wells = tuple(sorted(codes))
    solver = Discovery(sections, edges)
    gao_grid = [x for x in gao.candidates() if x["shape"] == "identity"]
    by_well = {w: [s for s in sections if s["well"] == w] for w in wells}

    @lru_cache(maxsize=None)
    def linear(training, terms, rotation=0):
        return fit_formula([s for w in training for s in by_well[w]], terms, rotation)

    @lru_cache(maxsize=None)
    def empirical(training):
        def inner_loss(candidate):
            losses = []
            for w in training:
                p = gao.fit(edges, set(training)-{w}, candidate)
                losses.append(np.mean([np.sum((gao.predict(s, p)-s["true_EN_m"])**2) for s in by_well[w]]))
            return float(np.mean(losses)), abs(candidate["h"]), candidate["h"]
        choice = min(gao_grid, key=inner_loss)
        return gao.fit(edges, set(training), choice)

    def named(terms):
        return "endpoint_"+"_".join(TERMS[i] for i in terms)

    def nested(training):
        losses = []
        for terms in ((), *GRAPHS):
            test = []
            for w in training:
                fit_wells = tuple(u for u in training if u != w)
                for s in by_well[w]:
                    pred = forecast_formula(s, terms, linear(fit_wells, terms))[0] if terms else tangent_disp(s)
                    test.append(prediction_row(named(terms), s, pred))
            score = summarize(test)[0]
            losses.append((terms, score["vector_RMSE_m"], score["azimuth_MAE_deg"]))
        _, rmse, angle = losses[0]
        eligible = [row for row in losses[1:] if row[1] < rmse and row[2] < angle]
        return min(eligible, key=lambda z: (z[1], len(z[0]), z[2]))[0] if eligible else (), losses

    predictions, folds = [], []
    for group in sorted(set(assignments.values())):
        testing = tuple(w for w in wells if assignments[w] == group)
        training = tuple(w for w in wells if w not in testing)
        if len(training) < 2:
            raise ValueError("Need two wells to separate calibration and inner scoring")
        selected, scores = nested(training)
        region, old = regional_rate(training, sections), empirical(training)
        integrated = solver.fit(training, FIXED)
        if integrated is None:
            raise ValueError("Existing integrated model has deficient calibration rank")
        fixed = [(named(terms), terms, 0) for terms in GRAPHS]
        fixed += [(f"endpoint_normal_strike_rotate_{angle}", FIXED, angle) for angle in (90, 180)]
        fixed += [("selected_equation", selected, 0)]
        models = {label: (terms, angle, linear(training, terms, angle) if terms else None)
                  for label, terms, angle in fixed}
        fold = {
            "group": group, "training_wells": [codes[w] for w in training], "test_wells": [codes[w] for w in testing],
            "selected_formula": [TERMS[i] for i in selected], "gao_h": old["h"], "gao_gain": old["gain_per_m"],
            "integrated_coeff_per_m": integrated.tolist(),
            "coefficients_per_m": {name: co.tolist() if co is not None else None for name, (_, _, co) in models.items()},
            "inner_scores": [[list(terms), rmse, angle] for terms, rmse, angle in scores],
        }
        for w in testing:
            for s in by_well[w]:
                members = [q for q in sections if q["surface_top"] == s["surface_top"] and q["well"] in training]
                peers = sorted({q["well"] for q in members})
                layer = regional_rate(peers, members) if len(peers) >= 2 else region
                length = s["length_m"]
                actual_model = {"kind": "graph", "terms": ["N", "S"], "coefficients_per_m": integrated.tolist(),
                                "guard": True}
                integrated_pred, guard = forecast_one(s, actual_model, region, 3., 2.)
                values = {
                    "entry_tangent": (tangent_disp(s), False), "block_rate": (length*region, False),
                    "layer_rate": (length*layer, len(peers) < 2), "gao_calibrated": (gao.predict(s, old), False),
                    "integrated_normal_strike": (integrated_pred, guard),
                }
                for name, (terms, angle, co) in models.items():
                    values[name] = forecast_formula(s, terms, co, angle) if terms else (tangent_disp(s), False)
                anon = {**s, "interval_id": s["interval_id"].replace(w+":", codes[w]+":", 1)}
                for name, (pred, fallback) in values.items():
                    predictions.append({
                        **prediction_row(name, anon, pred), "fold": group, "zone": s["zone"], "bha": s["bha"],
                        "fallback": fallback, "training_layer_wells": len(peers),
                    })
        folds.append(fold)
    fitted_test = [r for r in predictions if r["model"] == "entry_tangent"]
    if len({r["interval"] for r in fitted_test}) != len(sections):
        raise ValueError("Missing or duplicate sections in held-out comparison")
    return folds, predictions


def influence(predictions):
    """Keep predictions fixed; omit one score contribution to inspect leverage."""
    fixed = [r for r in predictions if r["model"] in OUTLIER_MAIN]
    result = {}
    for well in sorted({r["well"] for r in fixed}):
        result[well] = {
            "omitted_from_sensitivity_score_only": summarize([r for r in fixed if r["well"] != well]),
            "that_well": summarize([r for r in fixed if r["well"] == well]),
        }
    return result


def audit_surveys(sections, edges):
    """Check recorded coordinate change without using any prediction errors."""
    strict = legacy.strict
    manifest = legacy.load(legacy.OLD/"internal/来源文件指纹.json")
    path_well = {r["path"]: strict.filewell(Path(r["path"])) for r in manifest if r["role"] == "raw_trajectory"
                 and not any(k in r["path"] for k in ("存在误差", "有误", "错误"))}
    wells = {s["well"] for s in sections}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes, _ = legacy.raw_nodes([{"source_file": p} for p, w in path_well.items() if w in wells])
    by_interval = defaultdict(list)
    for e in edges:
        by_interval[e["interval_id"]].append(e)
    checks = []
    for s in sections:
        left, right = s["start_MD_m"], s["end_MD_m"]
        actual = np.asarray(s["true_EN_m"])
        rebuilt = np.sum([minimum_curvature_delta(e) for e in by_interval[s["interval_id"]]], axis=0)
        comparisons = []
        for (path, sheet), stations in nodes.items():
            if path == s["source_file"] or path_well[path] != s["well"]:
                continue
            depth = [q["MD"] for q in stations]
            a, b = bisect_right(depth, left)-1, bisect_left(depth, right)
            if a < 0 or b >= len(depth) or not all(q["valid"] for q in stations[a:b+1]):
                continue
            if max(np.diff(depth[a:b+1]), default=0) > 30+strict.EPS:
                continue
            if any(np.hypot(q["XE"]-p["XE"], q["YN"]-p["YN"]) > q["MD"]-p["MD"]+.02
                   or max(p["DEVI"], q["DEVI"]) > 3+strict.EPS
                   for p, q in zip(stations[a:b], stations[a+1:b+1])):
                continue
            p, q = (legacy.interpolate_node(stations, md) for md in (left, right))
            en = np.array([q["E"]-p["E"], q["N"]-p["N"]])
            inside = [legacy.interpolate_node(stations, node["MD"]) for node in stations[a+1:b]
                      if left < node["MD"] < right]
            points = [p, *inside, q]
            recalc = np.sum([minimum_curvature_delta({"ds": y["MD"]-x["MD"], "t_start": x["t"], "t_end": y["t"]})
                             for x, y in zip(points, points[1:])], axis=0)
            entry = stations[a]
            entry_tangent = legacy.tangent(entry["DEVI"], entry["AZIM"]) if left-entry["MD"] <= 30+strict.EPS else None
            comparisons.append({"source": path, "sheet": sheet, "delta_EN_m": en.tolist(),
                                "gap_to_primary_m": float(np.linalg.norm(actual-en)),
                                "source_internal_closure_gap_m": float(np.linalg.norm(en-recalc)),
                                "entry_MD_m": entry["MD"], "entry_tangent": entry_tangent.tolist() if entry_tangent is not None else None,
                                "raw_endpoint_rows": [p["bracket_rows"], q["bracket_rows"]]})
        checks.append({
            "well": s["well_code"], "layer": s["surface_top"],
            "interval": s["interval_id"].replace(s["well"]+":", s["well_code"]+":", 1),
            "minimum_curvature_closure_gap_m": float(np.linalg.norm(actual-rebuilt)),
            "alternate_sources": comparisons,
        })
    return checks


def triassic_hypothesis(sections, edges, raw_pose, all_layer_predictions, survey_checks, logs):
    """Exploratory follow-up to the observed cross-well strike-axis signal."""
    target = [s for s in sections if s["surface_top"] == "Z (T)"]
    assignments = {s["well"]: s["zone"] for s in target}
    if len(set(assignments.values())) != len(target) or len(target) != len(assignments):
        raise ValueError("Layer-specific test needs one independent segment per zone in the present data")
    keys = {s["interval_id"] for s in target}
    t_edges = [e for e in edges if e["interval_id"] in keys]
    folds, rows = validate(target, t_edges, assignments)
    baseline = [r for r in rows if r["model"] in REFERENCES or r["model"] in
                {"integrated_normal_strike", "endpoint_strike"}]
    original = {s["interval_id"]: s for s in raw_pose}
    directional = []
    for s in target:
        axis = strike(s["down_dip_azimuth_deg"])[:2]
        incoming = tangent_disp(s)
        actual = np.asarray(s["true_EN_m"])
        original_incoming = tangent_disp(original[s["interval_id"]])
        signed = float(incoming@axis)
        partial = float((actual-incoming)@axis)
        sensitivity_signed = float(original_incoming@axis)
        sensitivity_partial = float((actual-original_incoming)@axis)
        directional.append({
            "well": s["well_code"], "zone": s["zone"], "entry_strike_displacement_m": signed,
            "observed_strike_displacement_m": float(actual@axis), "strike_residual_m": partial,
            "opposes_entry": signed*partial < 0,
            "opposes_entry_using_at_boundary_pose": sensitivity_signed*sensitivity_partial < 0,
        })
        anonymized = {**s, "interval_id": s["interval_id"].replace(s["well"]+":", s["well_code"]+":", 1)}
        baseline.append(prediction_row("zero_net_strike_limit", anonymized, incoming-signed*axis))
    external_references = [r for r in all_layer_predictions if r["layer"] == "Z (T)" and r["model"] in REFERENCES
                           and r["model"] != "entry_tangent"]
    for r in external_references:
        baseline.append({**r, "model": "pooled_training_"+r["model"]})
    sensitivity = {}
    cases = {"at_boundary_pose": {s["interval_id"]: {"initial_tangent": original[s["interval_id"]]["initial_tangent"]}
                                  for s in target}}
    prior_wob = {}
    for s in target:
        prior = [r for r in logs if r["well"] == s["well"] and r["identity_ok"] and r["date_ok"]
                 and not r["duplicate_of"] and r["end_MD_m"] is not None and r["end_MD_m"] < s["start_MD_m"]
                 and (r["footage_m"] or 0) > 0 and (r.get("wob_mid_kN") or 0) > 0]
        if prior:
            p = max(prior, key=lambda r: (r["end_MD_m"], r["date"]))
            prior_wob[s["well_code"]] = {"well": s["well_code"], "published_by_MD_proxy_m": p["end_MD_m"],
                                         "MD_lag_m": s["start_MD_m"]-p["end_MD_m"], "wob_kN": p["wob_mid_kN"],
                                         "source_file": p["source_file"], "row": p["row"],
                                         "operation_class": p["operation_class"]}
    if len(prior_wob) == len(target):
        cases["previous_daily_wob"] = {
            s["interval_id"]: {"profiles": [{**p, "wob": prior_wob[s["well_code"]]["wob_kN"]} for p in s["profiles"]]}
            for s in target
        }
    for name, reference in (("geographic_EW_axis", 0.), ("geographic_NS_axis", 90.)):
        cases[name] = {s["interval_id"]: {"down_dip_azimuth_deg": reference} for s in target}
    cases["bedding_axis_rotated_90"] = {
        s["interval_id"]: {"down_dip_azimuth_deg": (s["down_dip_azimuth_deg"]+90.) % 360.} for s in target
    }
    for s in target:
        named = s["interval_id"].replace(s["well"]+":", s["well_code"]+":", 1)
        audit = next(q for q in survey_checks if q["interval"] == named)
        for q in audit["alternate_sources"]:
            if q["entry_tangent"] is not None:
                cases[f"{s['well_code']} alternate survey {q['source'].split('/')[-1]}"] = {
                    s["interval_id"]: {"initial_tangent": q["entry_tangent"], "true_EN_m": q["delta_EN_m"]},
                }
    for name, changes in cases.items():
        alternative = [{**s, **changes.get(s["interval_id"], {})} for s in target]
        scores = []
        for s in alternative:
            train = [r for r in alternative if r["well"] != s["well"]]
            coeff = fit_formula(train, (1,))
            for label, pred in (("entry_tangent", tangent_disp(s)),
                                ("endpoint_strike", forecast_formula(s, (1,), coeff)[0]),
                                ("triassic_mean_rate", s["length_m"]*regional_rate([r["well"] for r in train], train))):
                anon = {**s, "interval_id": s["interval_id"].replace(s["well"]+":", s["well_code"]+":", 1)}
                scores.append(prediction_row(label, anon, pred))
        sensitivity[name] = {"metrics": summarize(scores), "predictions": scores}
    return {"scope": "Three separate geological-spatial groups. Chosen after the observed descriptive strike pattern. Retrospective internal leave-out.",
            "directional_signature": directional, "metrics": summarize(baseline), "predictions": baseline,
            "folds": folds, "sensitivity": sensitivity, "previous_daily_wob_sources": list(prior_wob.values()),
            "candidate_for_future_validation": {
                "calibration_well_codes": [s["well_code"] for s in target],
                "external_candidates_not_used": ["W22", "W46"],
                "printed_form": "d_EN = L*t0_EN + k_S*G*f_beta*(t0 dot strike)*(P_t0 strike)_EN",
                "k_S_per_m": float(fit_formula(target, (1,))[0]),
                "G": "integral((L-u)*WOB(u)/100 kN, u=0..L)",
                "f_beta": "sin(beta)^2 / (sin(beta)^2 + sin(1 degree)^2)",
                "guard": "return entrance tangent if predicted terminal or entrance tilt exceeds 3 degrees",
                "observed_length_m": [min(s["length_m"] for s in target), max(s["length_m"] for s in target)],
                "observed_dip_deg": [min(s["dip_deg"] for s in target), max(s["dip_deg"] for s in target)],
                "observed_WOB_kN": [min(s["surface_wob_min"] for s in target), max(s["surface_wob_max"] for s in target)],
                "observed_surface_RPM": [min(s["surface_rpm_min"] for s in target), max(s["surface_rpm_max"] for s in target)],
                "implementation_sha256": legacy.strict.sha(Path(__file__)),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    section_file, edge_file = (INPUT/name for name in ("验证自然段与独立输入.json", "训练曲率观测.json"))
    log_file = FROZEN/"primary_逐条日志账本.json"
    sections, edges, raw_pose, logs = [legacy.load(p) for p in (section_file, edge_file, RAW_POSE, log_file)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        attitude_file, surfaces = legacy.attitude()
        heads = wellheads()
    well_zones = make_zones(surfaces, heads, True)
    coordinate_only = make_zones(surfaces, heads, False)
    prepared = prepare_sections(sections, logs, well_zones)
    ids = {s["well"]: s["well_code"] for s in prepared}
    if {"W22", "W46"} & set(ids.values()):
        raise ValueError("An exploratory boundary well entered the diagnostic main cohort")
    spatial = {w: well_zones[w] for w in ids}
    spatial_xy = {w: coordinate_only[w] for w in ids}
    same_partition = all((spatial[a] == spatial[b]) == (spatial_xy[a] == spatial_xy[b]) for a in ids for b in ids)
    per_well_layer, repetitions = direction_evidence(prepared, raw_pose)
    raw_checks = []
    for w, code in ids.items():
        subset = [s for s in prepared if s["well"] == w]
        raw_checks.append({
            "well": code, "zone": spatial[w], "sections": len(subset), "metres": sum(s["length_m"] for s in subset),
            "source_count": len({(s["source_file"], s["sheet"]) for s in subset}),
            "max_entry_survey_lag_m": max(s["start_MD_m"]-s["initial_tangent_available_MD_m"] for s in subset),
            "largest_source_survey_gap_m": max(s["max_raw_gap_m"] for s in subset),
            "bha_classes": sorted({s["bha"] for s in subset}),
        })
    outputs = {}
    for protocol, groups in (("whole_well", ids), ("structural_spatial_proxy", spatial)):
        folds, scores = validate(prepared, edges, groups)
        metrics = summarize(scores)
        refs = [r for r in metrics if r["model"] in REFERENCES]
        passed = [r["model"] for r in metrics if r["model"] not in REFERENCES and all(
            r["vector_RMSE_m"] < base["vector_RMSE_m"] and r["azimuth_MAE_deg"] < base["azimuth_MAE_deg"]
            for base in refs)]
        outputs[protocol] = {"metrics": metrics, "both_better_than_all_references": passed, "folds": folds,
                             "predictions": scores, "fixed_prediction_influence": influence(scores),
                             "near_vertical_fallback_counts": dict(Counter(r["model"] for r in scores if r["fallback"]))}
    survey_checks = audit_surveys(prepared, edges)
    triassic = triassic_hypothesis(prepared, edges, raw_pose, outputs["whole_well"]["predictions"], survey_checks, logs)
    legacy.strict.dump(args.output, {
        "scope": "Exploratory retrospective analysis. Both protocols cover every admissible section. Outcome-based exclusion is not part of calibration or validation.",
        "spatial_scope": "Three Ward clusters from 18 source reference wells' E/N (per 4 km) and T/P gradients (per 0.045). Proxy for spatial transfer, not mapped fault blocks.",
        "spatial_assignments_unchanged_using_coordinates_only": same_partition,
        "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p)
                         for p in (section_file, edge_file, RAW_POSE, log_file, attitude_file)},
        "source_checks": raw_checks, "survey_checks": survey_checks, "direction_by_well_layer": per_well_layer,
        "direction_repetition": repetitions, "protocols": outputs, "triassic_hypothesis": triassic,
    })


if __name__ == "__main__":
    main()
