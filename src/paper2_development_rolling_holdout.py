"""Evaluate fixed-endpoint updates on held-out development wells and spatial groups."""

import argparse
from collections import defaultdict
from pathlib import Path
import warnings

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_diary_layer_support import FROZEN, RESEARCH
from paper2_gao_full_benchmark import Benchmark
from paper2_horizon_candidate_trial import PRIMARY
from paper2_relaxed_physics_law import fit_model, region, with_wob
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import NEW, metrics
from paper2_triassic_rolling_forecast import replay


def preceding_wob(sections, logs):
    source = defaultdict(list)
    for row in logs:
        if (row["identity_ok"] and row["date_ok"] and not row["duplicate_of"] and row["end_MD_m"] is not None
                and (row["footage_m"] or 0.) > 0. and (row["wob_mid_kN"] or 0.) > 0.):
            source[row["well"]].append(row)
    found = {}
    for s in sections:
        possible = [r for r in source[s["well"]] if r["end_MD_m"] < s["start_MD_m"]]
        if not possible:
            continue
        row = max(possible, key=lambda r:(r["end_MD_m"], r["date"]))
        found[s["interval_id"]] = {"wob_kN": row["wob_mid_kN"], "source": row["source_file"], "row": row["row"],
                                   "preceding_record_end_MD_m": row["end_MD_m"], "operation_class": row["operation_class"]}
    return found


def analyze(sections, edges, raw, groups, history, tau):
    tables = {n: defaultdict(list) for n in ("by_fixed_endpoint", "by_remaining_footage")}
    fits, refresh = [], []
    evidence = {s["interval_id"]: {"actual_EN_m": s["true_EN_m"], "prior_daily_wob": history[s["interval_id"]]} for s in sections}
    for label in sorted(set(groups.values())):
        train = [s for s in sections if groups[s["well_code"]] != label]
        test = [s for s in sections if groups[s["well_code"]] == label]
        ids = {s["interval_id"] for s in train}
        ref = Benchmark(train, [e for e in edges if e["interval_id"] in ids])
        shape = ref.select(ref.wells)["gao_eq12_any"]
        coeff = fit_model(train, (1,), tau, train)[0]
        control = {"gao_shape": shape, "gao_gain": ref.gain(ref.wells, shape)}
        model = {"tau_m": tau, "k_per_m": {PRIMARY: coeff},
                 "base": {"base_lock": {"models": {"regional_mean_drift": {"rate_EN": region(train)}}}}}
        selection = {s["interval_id"]: {"file": s["source_file"], "sheet": s["sheet"],
                     "tangent": s["initial_tangent"], "actual": s["true_EN_m"]} for s in test}
        cases = replay(test, evidence, raw, model, control, selection)
        for mode in tables:
            for key, result in cases[mode].items():
                tables[mode][key].extend({**r, "fold": label} for r in result["predictions"])
        fits.append({"held_group": label, "tau_m": tau, "strike_per_m": coeff, **control})
        refresh.extend(cases["refresh_evidence"])
    return {"fits": fits, "refresh_evidence": refresh, **{mode: {key: {"metrics": metrics(rows), "predictions": rows}
                      for key, rows in table.items()} for mode, table in tables.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = (INPUT/"验证自然段与独立输入.json", INPUT/"训练曲率观测.json", FROZEN/"primary_逐条日志账本.json",
             RESEARCH/"stratified_knowledge_test/internal/summary.json", NEW/"horizon_candidate_trial/internal/model_lock.json")
    sections, edges, logs, reference, lock = map(legacy.load, paths)
    history = preceding_wob(sections, logs)
    admitted = [with_wob(s, history[s["interval_id"]]["wob_kN"]) for s in sections if s["interval_id"] in history]
    edges = [{**e, "wob": history[e["interval_id"]]["wob_kN"]} for e in edges if e["interval_id"] in history]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw, _ = legacy.raw_nodes(admitted)
    zones = {s["well"]: s["zone"] for s in reference["source_checks"]}
    folds = {n: {s["well_code"]: f(s["well_code"]) for s in admitted}
             for n,f in (("whole_well",lambda x:x), ("spatial",zones.__getitem__))}
    cases = {n: analyze(admitted, edges, raw, groups, history, lock["tau_m"]) for n, groups in folds.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {"scope": "Development wells, historical measured-depth replay and preceding-day WOB. The background and formation parameters in each fold are calibrated outside the held group.",
                            "original_sections": len(sections), "admitted_sections": len(admitted), "prior_WOB": history,
                            "cases": cases, "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in paths}})
