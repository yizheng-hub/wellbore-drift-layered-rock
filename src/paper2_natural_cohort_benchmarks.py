"""Use the pre-geology natural runs to test operating-stage empirical references."""

import argparse
from collections import defaultdict
from pathlib import Path
import warnings

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_diary_layer_support import FROZEN
from paper2_graph_field_validation import prediction_row, regional_rate
from paper2_layer_attitude_transfer import wellheads
from paper2_start_pose_audit import previous_station
from paper2_triassic_cross_axis import metrics


def support(runs, raw, size=None):
    rows, unavailable = [], []
    for s in runs:
        start, end = s["start_MD_m"], s["end_MD_m"]
        plate = [(start, end)] if size is None else [(start+i*size, start+(i+1)*size) for i in range(int((end-start+1e-8)//size))]
        seq = raw[s["source_file"], s["sheet"]]
        for j, (lo, hi) in enumerate(plate):
            uid = s["segment_id"] if size is None else f'{s["segment_id"]}:{size}:{j+1}'
            try:
                entry = previous_station(seq, lo)
                if entry["DEVI"] > 3.+legacy.EPS:
                    raise ValueError("Last available station inclination exceeds 3 degrees")
                a, b = [legacy.interpolate_node(seq, md) for md in (lo, hi)]
            except (ValueError, AssertionError) as e:
                unavailable.append({"interval": uid, "well_code": s["well_code"], "reason": str(e)})
                continue
            stage = "shallow" if hi <= 1600. else "deep" if lo >= 3800. else "transition"
            rows.append({**s, "interval_id": uid, "surface_top": stage, "length_m": hi-lo,
                         "start_MD_m": lo, "end_MD_m": hi, "entry_source_row": entry["row"],
                         "initial_tangent": legacy.tangent(entry["DEVI"], entry["AZIM"]),
                         "true_EN_m": [b["E"]-a["E"], b["N"]-a["N"]]})
    return rows, unavailable


def grouped_fit(rows, groups):
    result = []
    for group in sorted(set(groups.values())):
        train = [s for s in rows if groups[s["well"]] != group]
        test = [s for s in rows if groups[s["well"]] == group]
        rates = {}
        for stage in (*sorted({s["surface_top"] for s in train}), "pooled"):
            selected = [s for s in train if stage == "pooled" or stage == s["surface_top"]]
            wells = sorted({s["well"] for s in selected})
            if len(wells) >= 2:
                rates[stage] = regional_rate(wells, selected)
        for s in test:
            stage = s["surface_top"]
            candidates = {"entry_tangent": s["initial_tangent"][:2], "pooled_mean": rates["pooled"],
                          "operating_stage_mean": rates.get(stage, rates["pooled"])}
            result.extend({**prediction_row(name, s, value*s["length_m"]), "fold": group,
                           "operating_stage_fallback": name == "operating_stage_mean" and stage not in rates}
                          for name, value in candidates.items())
    return {"metrics": metrics(result), "metrics_by_operating_stage": {stage: metrics([r for r in result if r["layer"] == stage])
             for stage in sorted({s["surface_top"] for s in rows})}, "predictions": result}


def zones_for(wells, heads):
    available = sorted(w for w in wells if w in heads)
    xy = np.array([heads[w]["xy"] for w in available])
    labels = cut_tree(linkage(xy, method="ward"), n_clusters=[3]).ravel()
    return {w: f"area_{k+1}" for w, k in zip(available, labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    source = FROZEN/"primary_连续自然段.csv"
    natural = [r for r in legacy.csv(source) if r["length_m"] >= 30.-legacy.EPS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw, files = legacy.raw_nodes(natural)
        heads = wellheads()
    area = zones_for({r["well"] for r in natural}, heads)
    outputs = {}
    for size in (None, 100):
        rows, unavailable = support(natural, raw, size)
        wells = {s["well"] for s in rows}
        supported_area = [s for s in rows if s["well"] in area]
        outputs["whole_run" if size is None else "100m"] = {"excluded": unavailable,
            "whole_well_out": grouped_fit(rows, {w: w for w in wells}),
            "coordinate_group_out": grouped_fit(supported_area, {w: area[w] for w in wells if w in area}),
            "wells_without_coordinates": sorted(wells-set(area))}
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(opts.output, {"scope": "Same natural-operation and survey masks before geology. MD bands are operating stages, not stratigraphic labels. Repeated sections share a physical-well group.",
                            "input_runs": len(natural), "input_wells": len({s["well"] for s in natural}),
                            "raw_trajectory_hashes": files, "input_sha256": legacy.strict.sha(source), "fits": outputs})
