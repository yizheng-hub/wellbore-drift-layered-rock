import math
from collections import Counter
import numpy as np
from . import eta

FAMILIES = {"length_ls": ("length", "ls"), "length_huber": ("length", "huber")}


def strike(phi):
    p = math.radians(float(phi))
    return np.array([math.cos(p), -math.sin(p), 0.0])


def fields(t, n, s, wob):
    cn = float(t @ n)
    cs = float(t @ s)
    w = wob / 100.0
    return np.column_stack([w * cn * (n - cn * t), w * cs * (s - cs * t)])


def weighted_median(values, weights):
    order = np.argsort(values)
    v = np.asarray(values)[order]
    w = np.asarray(weights)[order]
    return float(v[np.searchsorted(np.cumsum(w), 0.5 * np.sum(w))])


def design(edges, segments, wells, weighting):
    ss = {s["interval_id"]: s for s in segments if s["well"] in wells}
    rr = [e for e in edges if e["well"] in wells]
    lengths = Counter()
    counts = Counter()
    for e in rr:
        lengths[e["well"]] += e["ds"]
    for s in ss.values():
        counts[s["well"]] += 1
    x = []
    y = []
    weights = []
    for e in rr:
        section = ss[e["interval_id"]]
        t = np.asarray(e["t"])
        n = np.asarray(e["normal"])
        s = strike(section["down_dip_azimuth_deg"])
        assert abs(n @ s) < 1e-12
        x.append(fields(t, n, s, e["wob"]))
        y.append(e["ki"] * np.asarray(e["ei"]) + e["ka"] * np.asarray(e["ea"]))
        denominator = (
            lengths[e["well"]]
            if weighting == "length"
            else counts[e["well"]] * section["length_m"]
        )
        weights.append(e["ds"] / denominator / len(wells))
    weights = np.array(weights)
    assert abs(weights.sum() - 1) < 1e-9
    for w in wells:
        assert (
            abs(sum(q for q, e in zip(weights, rr) if e["well"] == w) - 1 / len(wells))
            < 1e-9
        )
    return np.array(x), np.array(y), weights


def fit(edges, segments, wells, family, ridge):
    weighting, loss = FAMILIES[family]
    X, y, w = design(edges, segments, wells, weighting)
    scale = np.sqrt(np.einsum("i,ijk,ijk->k", w, X, X))
    assert np.all(scale > 1e-12)
    Z = X / scale
    columns = 1 if ridge is None else 2
    Z = Z[:, :, :columns]
    penalty = np.zeros((columns, columns))
    if columns == 2:
        penalty[1, 1] = ridge

    def solve(weights):
        gram = np.einsum("i,ijk,ijl->kl", weights, Z, Z) + penalty
        rhs = np.einsum("i,ijk,ij->k", weights, Z, y)
        return np.linalg.solve(gram, rhs)

    coefficient = solve(w)
    iterations = 0
    delta = None
    converged = True
    if loss == "huber":
        # Scale from a single-normal LS residual on this training set only.
        f = X[:, :, 0]
        single = float(np.einsum("i,ij,ij", w, f, y) / np.einsum("i,ij,ij", w, f, f))
        residual = np.linalg.norm(y - single * f, axis=1)
        sigma = weighted_median(residual, w)
        delta = 1.345 * max(sigma, 1e-12)
        converged = False
        for iterations in range(1, 301):
            r = np.linalg.norm(y - np.einsum("ijk,k->ij", Z, coefficient), axis=1)
            huber = np.minimum(1.0, delta / np.maximum(r, 1e-30))
            nxt = solve(w * huber)
            if np.linalg.norm(nxt - coefficient) <= 1e-12 + 1e-8 * np.linalg.norm(
                coefficient
            ):
                coefficient = nxt
                converged = True
                break
            coefficient = nxt
        assert (
            converged
        ), "Huber IRLS failed to converge; do not silently use last iterate."
    physical = np.zeros(2)
    physical[:columns] = coefficient / scale[:columns]
    gram = np.einsum("i,ijk,ijl->kl", w, X / scale, X / scale)
    return {
        "eta_n_per_m": float(physical[0]),
        "eta_s_per_m": float(physical[1]),
        "family": family,
        "ridge": ridge,
        "training_wells": sorted(wells),
        "training_edges": len(w),
        "feature_RMS": scale.tolist(),
        "normalized_design_Gram_condition": float(np.linalg.cond(gram)),
        "huber_delta_per_m": delta,
        "huber_iterations": iterations,
        "converged": converged,
    }


def integrate(
    initial_tangent, profiles, normal, axis, eta_n, eta_s, step=1.25, diagnostics=False
):
    if eta_s == 0.0:
        return eta.integrate(
            initial_tangent, profiles, normal, eta_n, step, diagnostics
        )
    tx, ty, tz = map(float, initial_tangent)
    nx, ny, nz = map(float, normal)
    sx, sy, sz = map(float, axis)
    ex = ey = 0.0
    max_i = math.degrees(math.acos(np.clip(tz, -1, 1)))

    def unit(x, y, z):
        length = math.sqrt(x * x + y * y + z * z)
        return x / length, y / length, z / length

    def rhs(x, y, z, ratio):
        cn = nx * x + ny * y + nz * z
        cs = sx * x + sy * y + sz * z
        gn = ratio * eta_n * cn
        gs = ratio * eta_s * cs
        return (
            gn * (nx - cn * x) + gs * (sx - cs * x),
            gn * (ny - cn * y) + gs * (sy - cs * y),
            gn * (nz - cn * z) + gs * (sz - cs * z),
        )

    for p in profiles:
        length = p["hi"] - p["lo"]
        count = max(1, math.ceil(length / step))
        ds = length / count
        ratio = p["wob"] / 100.0
        for _ in range(count):
            a = rhs(tx, ty, tz, ratio)
            v2 = unit(tx + 0.5 * ds * a[0], ty + 0.5 * ds * a[1], tz + 0.5 * ds * a[2])
            b = rhs(*v2, ratio)
            v3 = unit(tx + 0.5 * ds * b[0], ty + 0.5 * ds * b[1], tz + 0.5 * ds * b[2])
            c = rhs(*v3, ratio)
            v4 = unit(tx + ds * c[0], ty + ds * c[1], tz + ds * c[2])
            d = rhs(*v4, ratio)
            ex += ds * (tx + 2 * v2[0] + 2 * v3[0] + v4[0]) / 6
            ey += ds * (ty + 2 * v2[1] + 2 * v3[1] + v4[1]) / 6
            tx, ty, tz = unit(
                tx + ds * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6,
                ty + ds * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6,
                tz + ds * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6,
            )
            if diagnostics:
                max_i = max(max_i, math.degrees(math.acos(np.clip(tz, -1, 1))))
    pred = np.array([ex, ey])
    if diagnostics:
        return pred, {
            "predicted_max_inclination_deg": max_i,
            "final_tangent": [tx, ty, tz],
        }
    return pred


def predict(s, model, step=1.25, diagnostics=False):
    return integrate(
        s["initial_tangent"],
        s["profiles"],
        s["normal"],
        strike(s["down_dip_azimuth_deg"]),
        model["eta_n_per_m"],
        model["eta_s_per_m"],
        step,
        diagnostics,
    )
