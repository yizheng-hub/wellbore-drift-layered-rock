"""Benchmark the full Gao–Liu Eq. 12 with training-only field calibration."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import forecast_one, write_new
from paper2_diary_layer_support import RESEARCH
from paper2_drift_graph import Discovery, strike
from paper2_gao_orthotropic_core import formation_parameters
from paper2_graph_field_validation import prediction_row, regional_rate, summarize
from paper2_stratified_drift_discovery import INPUT, fit_formula, forecast_formula, tangent_disp


T = "Z (T)"
H = (-.5, -.2, .2, .4, .6)
ALL_SHAPES = tuple(product(H, repeat=2))+((0., 0.),)


def tensor_inverse(normal, bed_strike, h):
    a, b = (1/(1-v) for v in h)
    return a*np.eye(3) + (1-a)*np.outer(normal, normal) + (b-a)*np.outer(bed_strike, bed_strike)


def response(t, inverse):
    """World-vector Eq. 12, equivalent to solving the original local 2×2 system."""
    value = inverse@t
    return t-value/(t@value)


def verify_equivalence():
    rng = np.random.default_rng(20261201)
    differences = []
    for _ in range(150):
        inc, axis, dip, direction = rng.uniform(0, [35., 360., 30., 360.])
        h = rng.uniform(-1., .8, size=2)
        original = formation_parameters(inc, axis, dip, direction, *h)
        t = original["bit_basis"][:, 2]
        n = legacy.tangent(dip, (direction+180.) % 360.)
        fast = response(t, tensor_inverse(n, strike(direction), h))
        differences.append(float(np.linalg.norm(fast-original["force_parameter_world_vector"])))
    error = max(differences)
    if error > 1e-12:
        raise ValueError("Gao–Liu tensor projection does not match the reference")
    return error


def integrate(s, h, gain):
    start = np.asarray(s["initial_tangent"])
    if gain == 0.:
        i = float(np.rad2deg(np.arctan2(np.linalg.norm(start[:2]), start[2])))
        return tangent_disp(s), i
    inverse = tensor_inverse(s["normal"], strike(s["down_dip_azimuth_deg"]), h)
    state = np.r_[start, np.zeros(3)]
    peak = 0.
    for p in s["profiles"]:
        a, b = p["lo"], p["hi"]
        scale = (p["wob"]/100.)*gain

        def rhs(_, y):
            t = y[:3]/np.linalg.norm(y[:3])
            return np.r_[scale*response(t, inverse), t]

        sample_depths = np.linspace(a, b, int(np.ceil((b-a)/2))+1)
        solved = solve_ivp(rhs, (a, b), state, t_eval=sample_depths, method="DOP853", max_step=25.,
                           rtol=1e-8, atol=1e-10)
        if not solved.success:
            raise ValueError("Gao–Liu trajectory integration failed")
        surface = np.hypot(solved.y[0], solved.y[1])
        peak = max(peak, float(np.rad2deg(np.arctan2(surface, solved.y[2])).max()))
        state = solved.y[:, -1]
        state[:3] /= np.linalg.norm(state[:3])
    return state[3:5], peak


class Benchmark:
    def __init__(self, sections, edges):
        self.sections = {s["interval_id"]: s for s in sections}
        self.wells = tuple(sorted({s["well"] for s in sections}))
        self.by_well = {w: [s for s in sections if s["well"] == w] for w in self.wells}
        totals = Counter()
        for e in edges:
            totals[e["well"]] += e["ds"]
        self.products = {}
        for h in ALL_SHAPES:
            pairs = {w: np.zeros(2) for w in self.wells}
            for e in edges:
                s = self.sections[e["interval_id"]]
                inverse = tensor_inverse(e["normal"], strike(s["down_dip_azimuth_deg"]), h)
                x = (e["wob"]/100.)*response(np.asarray(e["t"]), inverse)
                y = e["ki"]*np.asarray(e["ei"])+e["ka"]*np.asarray(e["ea"])
                pairs[e["well"]] += (e["ds"]/totals[e["well"]])*np.array([x@y, x@x])
            self.products[h] = pairs

    def gain(self, train, h):
        a, b = np.sum([self.products[h][w] for w in train], axis=0)
        return max(0., float(a/b)) if b > 1e-20 else 0.

    @lru_cache(maxsize=None)
    def value(self, section_id, train, h):
        return integrate(self.sections[section_id], h, self.gain(train, h))

    @lru_cache(maxsize=None)
    def loss(self, train, h):
        losses = []
        for held in train:
            inner = tuple(w for w in train if w != held)
            losses.append(np.mean([np.sum((self.value(s["interval_id"], inner, h)[0]-s["true_EN_m"])**2)
                                   for s in self.by_well[held]]))
        return float(np.mean(losses))

    def select(self, train):
        def key(h):
            return self.loss(train, h), sum(abs(v) for v in h), h

        active = [h for h in ALL_SHAPES if self.gain(train, h) > 1e-12]
        return {
            "gao_eq12_any": min(ALL_SHAPES, key=key),
            "gao_eq12_active": min(active, key=key) if active else None,
            "gao_transverse": min((h for h in ALL_SHAPES if h[0] == h[1]), key=key),
        }


def reference_rows(s, train, bench, selected, background):
    rows = []
    for name, h in selected.items():
        if h is None:
            continue
        value, peak = bench.value(s["interval_id"], train, h)
        rows.append(prediction_row(name, s, value))
        rows.append({**prediction_row(name+"_guard", s, background if peak > 3. else value),
                     "regional_fallback": peak > 3.})
    return rows


def leave_one(sections, edges, triassic_only, all_layers):
    bench = Benchmark(sections, edges)
    discovered = Discovery(sections, edges) if not triassic_only else None
    rows, folds = [], []
    for held in bench.wells:
        train = tuple(w for w in bench.wells if w != held)
        choice = bench.select(train)
        regional = regional_rate(train, sections)
        training = [s for s in sections if s["well"] in train]
        k = fit_formula(training, (1,)) if triassic_only else discovered.fit(train, (0, 1))
        pooled = regional_rate(sorted({s["well"] for s in all_layers}-{held}), all_layers)
        folds.append({"held_well_code": bench.by_well[held][0]["well_code"],
                      "gao": {n: None if h is None else {"h": h, "gain_per_m": bench.gain(train, h),
                                                         "inner_MSE_m2": bench.loss(train, h)}
                              for n,h in choice.items()}})
        for s in bench.by_well[held]:
            background = s["length_m"]*pooled
            if triassic_only:
                candidate = forecast_formula(s, (1,), k)[0]
                rows.append(prediction_row("triassic_mean", s, s["length_m"]*regional))
            else:
                pars = {"kind": "graph", "terms": ["N", "S"], "coefficients_per_m": k.tolist(), "guard": True}
                candidate, _ = forecast_one(s, pars, regional, 3., 2.)
            rows.extend(reference_rows(s, train, bench, choice, background))
            rows.extend(prediction_row(n, s, v) for n,v in
                        (("current_formula", candidate), ("regional_mean", background), ("entry_tangent", tangent_disp(s))))
    count = len(sections)
    return {"metrics_same_validation_rows": [q for q in summarize(rows) if q["sections"] == count],
            "folds": folds, "predictions": rows}


def archive_challenge(bench, admission, results, lock):
    selection = bench.select(bench.wells)
    calibrated = {n: {"h": h, "gain_per_m": bench.gain(bench.wells, h), "inner_MSE_m2": bench.loss(bench.wells, h)}
                  for n,h in selection.items() if h is not None}
    inputs = {s["interval_id"]: s for s in admission["admitted_intervals"] if not s["in_development"]}
    current = results["groups"]["configuration_unknown"]["predictions"]
    rows = [r for r in current if r["model"] in ("regional_mean", "entry_tangent", "frozen_strike")]
    for target in (r for r in current if r["model"] == "frozen_strike"):
        s = inputs[target["interval"]]
        phi,beta = np.deg2rad([s["down_dip_azimuth_deg"],s["dip_deg"]])
        s = {**s, "normal": [-np.sin(beta)*np.sin(phi), -np.sin(beta)*np.cos(phi), np.cos(beta)],
             "true_EN_m": [target["actual_E_m"], target["actual_N_m"]]}
        regional = s["length_m"]*np.asarray(lock["references"]["pooled_rate_EN"])
        for name, model in calibrated.items():
            v, peak = integrate(s, model["h"], model["gain_per_m"])
            rows.append(prediction_row(name, s, v))
            rows.append({**prediction_row(name+"_guard", s, regional if peak > 3. else v), "regional_fallback": peak > 3.})
    return {"metrics": summarize(rows), "fit": calibrated, "predictions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    error = verify_equivalence()
    src = INPUT/"验证自然段与独立输入.json"
    edge = INPUT/"训练曲率观测.json"
    sections, edges = legacy.load(src), legacy.load(edge)
    t = [s for s in sections if s["surface_top"] == T]
    ids = {s["interval_id"] for s in t}
    t_edges = [e for e in edges if e["interval_id"] in ids]
    archive = RESEARCH/"triassic_archive_validation/internal"
    files = [archive/n for n in ("archive_admission.json","archive_scores.json","triassic_lock.json")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, {
        "equivalence_max_vector_error": error,
        "reference": "Gao & Liu (1990) Eq.12 orthotropic formation with isotropic bit; one effective force-to-curvature gain. h1/h2 are grid assumptions, not measured rock properties.",
        "grid": ALL_SHAPES, "field_all": leave_one(sections, edges, False, sections),
        "field_triassic": leave_one(t, t_edges, True, sections),
        "archive_configuration_unknown": archive_challenge(Benchmark(t,t_edges), *[legacy.load(p) for p in files]),
        "input_sha256": {legacy.strict.rel(p): legacy.strict.sha(p) for p in (src, edge, *files)},
    })


if __name__ == "__main__":
    main()
