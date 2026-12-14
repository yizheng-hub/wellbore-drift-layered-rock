"""Equal one-proposal budgets for the all-layer bedding law, with exact factorial controls."""
import argparse
from collections import Counter
from pathlib import Path
from itertools import product
import warnings

import numpy as np
from paper2_all_layer_bedding_equilibrium import GAINS, INPUT, OUT, legacy, prediction_row, prepare, score, with_wob, write_new

PROPOSAL = "exponential/double_angle/dip"
GRAMMAR = ["/".join(x) for x in product(("exponential", "reciprocal"), ("double_angle", "sine"), ("dip", "strike"))]


def columns(s, graph, gain):
    memory, response, axis = graph.split("/")
    length = s["length_m"]
    rate = gain * s["profiles"][0]["wob"] / 100
    x = length * rate
    # Integrate either exp(-rate*s) or 1/(1+rate*s) along the segment.
    a = length if rate == 0 else (-np.expm1(-x) if memory == "exponential" else np.log1p(x)) / rate
    dip = np.deg2rad(s["dip_deg"])
    theta = np.deg2rad(s["down_dip_azimuth_deg"] + (90 if axis == "strike" else 0))
    scale = np.sin(2*dip) if response == "double_angle" else 2*np.sin(dip)
    return a*np.array(s["initial_tangent"][:2]), (length-a)*scale*np.array([np.sin(theta), np.cos(theta)])


def fit(train, graph):
    counts = Counter(s["well"] for s in train)
    weights = np.array([1/counts[s["well"]] for s in train])[:,None]
    actual = np.array([s["true_EN_m"] for s in train])
    trials = []
    bound = np.sin(np.deg2rad(3))
    for gain in GAINS:
        a,c = map(np.array, zip(*(columns(s,graph,gain) for s in train)))
        denom = np.sum(weights*c*c)
        b = np.clip(np.sum(weights*c*(actual-a))/denom,-bound,bound) if denom else 0.
        trials.append((np.sum(weights*(actual-a-b*c)**2),gain,b))
    return min(trials)[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"all_layer_one_proposal_exact_controls.json")
    output = parser.parse_args().output
    ref = legacy.load(OUT/"all_layer_bedding_equilibrium_sensitivity.json")
    raw = legacy.load(INPUT/"验证自然段与独立输入.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes,_ = legacy.raw_nodes(raw)
    ss,_,_ = prepare(raw,nodes,set(),"entry")
    prior = {r["interval"]:r["prior_report"] for r in legacy.load(OUT/"dated_triassic_graph_menu_replay.json")["audit"] if r["split"]=="development"}
    assert all(p["prior_drilling_date"] < p["origin_drilling_date"] for p in prior.values())
    ss = [with_wob(s,prior[s["interval_id"]]["wob_kN"]) for s in ss]
    result = dict(proposal=PROPOSAL, grammar=GRAMMAR, gain_grid=GAINS, slope_bound_deg=3,
                  protocol="One structure per submission, no outer selection. Report all controls including the dip-axis subset.")
    for mode in ("whole_well","spatial"):
        rows, params = [], {}
        for held,f in ref[mode]["fits"].items():
            assert not set(f["train"]).intersection(f["test"])
            train = [s for s in ss if s["well"] in f["train"]]
            test = [s for s in ss if s["well"] in f["test"]]
            params[held] = {}
            for graph in GRAMMAR:
                gain,b = fit(train,graph)
                params[held][graph] = [gain,b]
                for s in test:
                    a,c = columns(s,graph,gain)
                    rows.append(prediction_row(graph,s,a+b*c))
        assert len({(r["model"],r["interval"]) for r in rows}) == len(rows) == 19*len(GRAMMAR)
        assert all(r["direction_abs_error_deg"] is not None for r in rows)
        base = {r["interval"]:r for r in ref[mode]["predictions"] if r["model"]=="bedding_equilibrium"}
        for r in rows:
            if r["model"] == PROPOSAL:
                for k in ("predicted_E_m","predicted_N_m"):
                    np.testing.assert_allclose(r[k],base[r["interval"]][k],atol=1e-10)
        scores = score(rows)
        result[mode] = dict(scores=scores, params=params, predictions=rows)
        print(mode)
        for graph in GRAMMAR:
            print(graph, np.round(scores[graph],5))
    write_new(output,result)


if __name__=="__main__":
    main()
