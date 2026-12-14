"""Freeze the Triassic strike law and challenge it on an outcome-free admission list."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import warnings

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
import paper2_natural_gao_comparison_20261101 as gao
from paper2_blind_validation import write_new
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_graph_field_validation import prediction_row, regional_rate, summarize
from paper2_start_pose_audit import previous_station
from paper2_stratified_drift_discovery import INPUT, forecast_formula, tangent_disp
from recheck_sources_and_screen import branch_limits, trim_and_check


ROOT = legacy.ROOT
T = "Z (T)"
BOTTOM = re.compile(r"(侏罗|三叠)(?:系)?底(?:界|深)(?:井深|深度)?\s*[:：=为]*\s*(\d{4}(?:\.\d+)?)\s*(?:m\b|米)",
                    re.I)
CODE_PATHS = (Path(__file__), ROOT/"src/paper2_stratified_drift_discovery.py", ROOT/"src/paper2_drift_graph.py",
              ROOT/"src/paper2_natural_gao_comparison_20261101.py", ROOT/"src/paper2_classical_adaptation_20261023.py")


def code_hashes():
    return {p.name: legacy.strict.sha(p) for p in CODE_PATHS}


def freeze(path):
    section_file, edge_file = (INPUT/name for name in ("验证自然段与独立输入.json", "训练曲率观测.json"))
    study_file = RESEARCH/"stratified_knowledge_test/internal/summary.json"
    all_sections, edges, study = [legacy.load(p) for p in (section_file, edge_file, study_file)]
    sections = [s for s in all_sections if s["surface_top"] == T]
    ids = sorted({s["well_code"] for s in sections})
    info = study["triassic_hypothesis"]["candidate_for_future_validation"]
    if sorted(info["calibration_well_codes"]) != ids or info["implementation_sha256"] != code_hashes()[CODE_PATHS[1].name]:
        raise ValueError("Candidate differs from the approved development replay")
    wells = {s["well"] for s in sections}
    interval_ids = {s["interval_id"] for s in sections}
    t_edges = [e for e in edges if e["interval_id"] in interval_ids]
    grid = [c for c in gao.candidates() if c["shape"] == "identity"]

    def loss(c):
        errors = []
        for w in sorted(wells):
            m = gao.fit(t_edges, wells-{w}, c)
            errors.append(np.mean([np.sum((gao.predict(s, m)-s["true_EN_m"])**2) for s in sections if s["well"] == w]))
        return float(np.mean(errors)), abs(c["h"]), c["h"]

    reference = gao.fit(t_edges, wells, min(grid, key=loss))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new(path, {
        "scope": "Triassic discovery model; additional archives are challenge data, not used for the calibration",
        "candidate": info, "all_development_codes": sorted({s["well_code"] for s in all_sections}),
        "references": {
            "triassic_rate_EN": regional_rate(sorted(wells), sections).tolist(),
            "pooled_rate_EN": regional_rate(sorted({s["well"] for s in all_sections}), all_sections).tolist(),
            "gao": reference,
        },
        "implementation_sha256": code_hashes(),
        "development_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in (study_file, section_file, edge_file)},
    })


def log_markers(logs, well):
    output = defaultdict(dict)
    for r in logs:
        if r["well"] != well or r["duplicate_of"] or not r["identity_ok"] or not r["date_ok"]:
            continue
        for clause in re.split(r"[。；;()（）\n]", legacy.strict.actual_text(r["engineering_summary"])):
            if re.search(r"设计|暂定|预|待定|对比", clause):
                continue
            for m in BOTTOM.finditer(clause):
                md = float(m[2])
                if r["end_MD_m"] is not None and md <= r["end_MD_m"]+1:
                    output[m[1]][md] = {"MD_m": md, "source": r["source_file"], "cell": f'J{r["row"]}'}
    return {k: list(m.values()) for k, m in output.items()}


def grade_atom(a, byid):
    ids = json.loads(a["record_ids"])
    if len(ids) != 1:
        return None
    if a["operation_class"] == "natural_inferred":
        return "strict"
    if json.loads(a["reason_codes"]) != ["unresolved_configuration"]:
        return None
    r = byid[ids[0]]
    f = r["flags"]
    if (r["identity_ok"] and r["date_ok"] and r["span_valid"] and f["drill"]
            and not any(f[k] for k in ("intervention", "composite", "redrill", "motor"))
            and r["surface_rpm"]["low"] >= 30 and r["parameters"]["wob"]["low"] > 1):
        return "configuration_unknown"
    return None


def admission(lock_path, output):
    lock = legacy.load(lock_path)
    if lock["implementation_sha256"] != code_hashes():
        raise ValueError("Implementation differs from the candidate lock")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        attitude_file, attitudes = legacy.attitude()
    strict = legacy.strict
    atoms_path = FROZEN/"primary_工况区间.csv"
    logs_path = FROZEN/"primary_逐条日志账本.json"
    traj_path = legacy.OLD/"internal/轨迹支持区间.csv"
    atoms, logs, traj = legacy.csv(atoms_path), legacy.load(logs_path), legacy.csv(traj_path)
    ids = legacy.load(FROZEN/"井号脱敏映射.json")
    byid = {r["record_id"]: r for r in logs}
    graded = defaultdict(list)
    diagnostics = []
    intersections = {}
    for w, layers in sorted(attitudes.items()):
        code = ids[w]
        top, bottom = (layers[h]["MD"] for h in (T, "Z (P)"))
        diary = log_markers(logs, w)
        row = {"well_code": code, "official_MD_m": [top, bottom], "diary_markers": diary,
               "in_development": code in lock["all_development_codes"]}
        if top is None or bottom is None or top >= bottom:
            diagnostics.append({**row, "reason": "no ordered official Triassic boundaries"})
            continue
        if any(len(v) > 1 for v in diary.values()):
            diagnostics.append({**row, "reason": "conflicting actual log markers"})
            continue
        lo = max(top, diary["侏罗"][0]["MD_m"]) if "侏罗" in diary else top
        hi = min(bottom, diary["三叠"][0]["MD_m"]) if "三叠" in diary else bottom
        intersections[w] = (lo, hi)
        reasons = Counter()
        for a in atoms:
            if a["well"] != w:
                continue
            left, right = max(lo, a["start_MD_m"]), min(hi, a["end_MD_m"])
            if right-left <= strict.EPS:
                continue
            group = grade_atom(a, byid)
            if group:
                graded[group].append({**a, "start_MD_m": left, "end_MD_m": right,
                                      "operation_class": "natural_inferred", "record_ids": json.loads(a["record_ids"])})
                reasons[group] += right-left
            else:
                for why in json.loads(a["reason_codes"]):
                    reasons[why] += right-left
        diagnostics.append({**row, "common_triassic_MD_m": [lo, hi], "operation_depth_by_flag_m": dict(reasons)})
    candidates = []
    for grade, allowed in sorted(graded.items()):
        runs = strict.build_natural_segments(allowed, traj)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            nodes, _ = legacy.raw_nodes(runs)
        ready, _ = trim_and_check(runs, nodes, branch_limits(logs))
        for r in ready:
            start, end = r["start_MD_m"], r["end_MD_m"]
            if end-start < 30-strict.EPS:
                continue
            w = r["well"]
            seq = nodes[(r["source_file"], r["sheet"])]
            try:
                pose = previous_station(seq, start)
            except ValueError:
                continue
            if pose["DEVI"] > 3+strict.EPS:
                continue
            profiles = []
            for a in allowed:
                lo, hi = max(a["start_MD_m"], start), min(a["end_MD_m"], end)
                if a["well"] == w and hi-lo > strict.EPS:
                    log = byid[a["record_ids"][0]]
                    profiles.append({"lo": lo, "hi": hi, "wob": log["wob_mid_kN"], "rpm": log["rpm_mid"],
                                     "log_id": log["record_id"], "source": log["source_file"], "row": log["row"]})
            if abs(sum(p["hi"]-p["lo"] for p in profiles)-(end-start)) > strict.EPS:
                raise ValueError("Admitted trajectory lacks a full operation profile")
            g = attitudes[w][T]
            candidates.append({
                "well_code": ids[w], "well": w, "interval_id": f"{ids[w]}:{grade}:{r['segment_id'].split(':')[-1]}",
                "grade": grade, "in_development": ids[w] in lock["all_development_codes"],
                "surface_top": T, "attitude_row": g["row"], "formation_MD_m": intersections[w],
                "start_MD_m": start, "end_MD_m": end, "length_m": end-start, "profiles": profiles,
                "dip_deg": g["dip"], "down_dip_azimuth_deg": g["dip_azimuth"],
                "initial_tangent": legacy.tangent(pose["DEVI"], pose["AZIM"]).tolist(),
                "initial_tangent_available_MD_m": pose["MD"], "entry_survey_row": pose["row"],
                "source_file": r["source_file"], "sheet": r["sheet"],
                "endpoints_rows": [r["start_bracket_rows"], r["end_bracket_rows"]],
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new(output, {
        "scope": "Eligibility from source, operations, horizon overlap and trajectory support. No EN outcome values or model errors were stored.",
        "masks": {"strict": "original natural-inferred operation",
                  "configuration_unknown": "only exclusion reason was inherited unresolved configuration; no current positive steering evidence"},
        "reserved_codes": lock["candidate"]["external_candidates_not_used"],
        "lock_sha256": strict.sha(lock_path),
        "source_sha256": {strict.rel(p): strict.sha(p) for p in (atoms_path, logs_path, traj_path, attitude_file)},
        "reference_well_checks": diagnostics, "admitted_intervals": candidates,
    })


def score(lock_path, admission_path, output):
    lock, bundle = (legacy.load(p) for p in (lock_path, admission_path))
    if lock["implementation_sha256"] != code_hashes() or bundle["lock_sha256"] != legacy.strict.sha(lock_path):
        raise ValueError("The model or its admission record changed")
    if any(legacy.strict.sha(ROOT/p) != h for p, h in bundle["source_sha256"].items()):
        raise ValueError("Source changed after admission")
    new = [s for s in bundle["admitted_intervals"] if not s["in_development"]]
    if any(s["well_code"] in bundle["reserved_codes"] for s in new):
        raise ValueError("Reserved extrapolation wells are excluded")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes, _ = legacy.raw_nodes(new)
    estimates = defaultdict(list)
    references = lock["references"]
    for s in new:
        seq = nodes[(s["source_file"], s["sheet"])]
        a, b = (legacy.interpolate_node(seq, md) for md in (s["start_MD_m"], s["end_MD_m"]))
        target = {**s, "true_EN_m": [b["E"]-a["E"], b["N"]-a["N"]]}
        length = s["length_m"]
        trial, fallback = forecast_formula(s, (1,), np.array([lock["candidate"]["k_S_per_m"]]))
        beta, phi = np.deg2rad([s["dip_deg"], s["down_dip_azimuth_deg"]])
        normal = [-np.sin(beta)*np.sin(phi), -np.sin(beta)*np.cos(phi), np.cos(beta)]
        options = {"frozen_strike": trial, "entry_tangent": tangent_disp(s),
                   "triassic_mean_drift": length*np.asarray(references["triassic_rate_EN"]),
                   "regional_mean": length*np.asarray(references["pooled_rate_EN"]),
                   "gao_calibrated": gao.predict({**s, "normal": normal}, references["gao"])}
        for name, forecast in options.items():
            estimates[s["grade"]].append({**prediction_row(name, target, forecast),
                                          "fallback": name == "frozen_strike" and fallback})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new(output, {
        "scope": "New to this calibration; previously screened archives. Configuration-unknown results are sensitivity evidence.",
        "admission_sha256": legacy.strict.sha(admission_path), "lock_sha256": legacy.strict.sha(lock_path),
        "strict_well_count": len({s["well_code"] for s in new if s["grade"] == "strict"}),
        "configuration_unknown_well_count": len({s["well_code"] for s in new if s["grade"] == "configuration_unknown"}),
        "groups": {grade: {"metrics": summarize(rows), "predictions": rows} for grade, rows in estimates.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "admit", "score"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    lock_file, admission_file, score_file = (args.directory/name for name in
                                              ("triassic_lock.json", "archive_admission.json", "archive_scores.json"))
    if args.stage == "freeze":
        freeze(lock_file)
    elif args.stage == "admit":
        admission(lock_file, admission_file)
    else:
        score(lock_file, admission_file, score_file)
