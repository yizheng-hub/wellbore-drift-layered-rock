"""Paired all-layer replay of an equilibrium bedding slope and regional relaxation."""
from collections import Counter
import warnings

import numpy as np

from paper2_linear_force_amplitude import (
    INPUT, OUT, KEYS, STRIKE_SCALE, calibrate, legacy, metrics, prediction_row,
    prepare, region, with_wob, write_new,
)
from paper2_directional_memory import GAINS


def geometry(section):
    length = section["length_m"]
    dip, az = np.deg2rad([section["dip_deg"], section["down_dip_azimuth_deg"]])
    bed = np.sin(2 * dip) * np.array([np.sin(az), np.cos(az)])
    return length, np.array(section["initial_tangent"][:2]), bed


def bed_terms(section, gain):
    length, tangent, bed = geometry(section)
    rate = gain * section["profiles"][0]["wob"] / 100
    memory = -np.expm1(-length * rate) / rate if rate else length
    return memory * tangent, (length - memory) * bed


def fit_bed(train, slope_limit_deg=3):
    counts = Counter(s["well"] for s in train)
    weights = np.array([1 / counts[s["well"]] for s in train])[:, None]
    actual = np.array([s["true_EN_m"] for s in train])
    trials = []
    for gain in GAINS:
        anchor, column = map(np.array, zip(*(bed_terms(s, gain) for s in train)))
        residual = actual - anchor
        denom = (weights * column ** 2).sum()
        bound = np.sin(np.deg2rad(slope_limit_deg))
        slope = np.clip((weights * column * residual).sum() / denom, -bound, bound) if denom else 0.
        trials.append(((weights * (residual - slope * column) ** 2).sum(), gain, slope))
    _, gain, slope = min(trials)
    return gain, slope


def score(rows):
    return {r["model"]: [r[k] for k in KEYS] for r in metrics(rows)}


def main():
    raw = legacy.load(INPUT/"验证自然段与独立输入.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes, _ = legacy.raw_nodes(raw)
    sections, _, _ = prepare(raw, nodes, set(), "entry")
    audit = legacy.load(OUT/"dated_triassic_graph_menu_replay.json")["audit"]
    prior = {r["interval"]: r["prior_report"] for r in audit if r["split"] == "development"}
    assert all(r["prior_drilling_date"] < r["origin_drilling_date"] for r in prior.values())
    sections = [with_wob(s, prior[s["interval_id"]]["wob_kN"]) for s in sections]
    zones = legacy.load(OUT/"triassic_blend_time_zone_transfer.json")["zones"]
    ref = legacy.load(OUT/"linear_force_amplitude.json")["development"]
    result = {}
    for mode in ("whole_well", "spatial"):
        def group(s):
            return s["well_code"] if mode == "whole_well" else zones[s["well"]]
        base = ref[mode + "_all_layers"]
        rows = [r for r in base["predictions"] if r["model"] in ("gao_eq12","entry_tangent","regional_mean")]
        fits, grouped = {}, {}
        for held in sorted({group(s) for s in sections}):
            train = [s for s in sections if group(s) != held]
            test = [s for s in sections if group(s) == held]
            limits = {str(limit): fit_bed(train, limit) for limit in (0, 1.5, 3, 6)}
            gain, slope = limits["3"]
            bg = region(train)
            gamma = calibrate(train, train, 200.)[-1]
            assert np.allclose(bg, base["fits"][held]["regional"]) and gamma == base["fits"][held]["gamma"]
            fits[held] = dict(train=sorted({s["well"] for s in train}), test=sorted({s["well"] for s in test}),
                              sensitivity=limits, sections=len(test), gain=gain, slope=slope, background=bg.tolist(), gamma=gamma)
            for s in test:
                length, tangent, _ = geometry(s)
                a, c = bed_terms(s, gain)
                rows.append(prediction_row("bedding_equilibrium", s, a + slope * c))
                for limit in ("0", "1.5", "6"):
                    alt_gain, alt_slope = limits[limit]
                    anchor, column = bed_terms(s, alt_gain)
                    rows.append(prediction_row("slope_limit_" + limit, s, anchor + alt_slope * column))
                dip2 = np.sin(np.deg2rad(s["dip_deg"])) ** 2
                for name, rate in (("regional_constant", 1/200), ("regional_dip_load", 1/200 + gamma *
                                   s["profiles"][0]["wob"]/100 * dip2/(dip2 + STRIKE_SCALE))):
                    pred = length * bg - np.expm1(-rate * length) / rate * (tangent - bg)
                    rows.append(prediction_row(name, s, pred))
                    if name == "regional_dip_load":
                        target, = [r for r in base["predictions"] if r["interval"] == s["interval_id"] and r["model"] == "passive"]
                        np.testing.assert_allclose(pred, [target["predicted_E_m"], target["predicted_N_m"]])
            ids = {s["interval_id"] for s in test}
            grouped[held] = score([r for r in rows if r["interval"] in ids])
        assert all(n == len(sections) for n in Counter(r["model"] for r in rows).values())
        for s in sections:
            same = [r for r in rows if r["interval"] == s["interval_id"]]
            assert len(same) == len({r["model"] for r in rows})
            assert all(np.allclose(s["true_EN_m"], [r["actual_E_m"], r["actual_N_m"]]) for r in same)
        result[mode] = dict(scores=score(rows), folds=grouped, fits=fits, predictions=rows,
                            common_angles=len(sections)-len({r["interval"] for r in rows if r["direction_abs_error_deg"] is None}))
    result["full_regional_fit"] = dict(background=region(sections).tolist(), gamma=calibrate(sections, sections, 200.)[-1])
    result["full_bedding_fit"] = dict(zip(("gain", "slope"), fit_bed(sections)))
    result["metric_order"] = KEYS
    print({m: result[m]["scores"] for m in ("whole_well","spatial")})
    write_new(OUT/"all_layer_bedding_equilibrium_sensitivity.json", result)


if __name__ == "__main__":
    main()

