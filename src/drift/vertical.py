import math
import numpy as np
from . import two


def fit(edges, segments, wells, dual, ridge):
    oldX, y, w = two.design(edges, segments, wells, "length")
    rr = [e for e in edges if e["well"] in wells]
    vertical = []
    for e in rr:
        t = np.array(e["t"])
        d = np.array([0.0, 0.0, 1.0])
        c = t[2]
        vertical.append(c * (d - c * t))
    pieces = [oldX[:, :, 0]]
    if dual:
        pieces.append(oldX[:, :, 1])
    pieces.append(np.array(vertical))
    X = np.stack(pieces, axis=2)
    scale = np.sqrt(np.einsum("i,ijk,ijk->k", w, X, X))
    Z = X / scale
    if ridge is None:
        Z = Z[:, :, :1]
    G = np.einsum("i,ijk,ijl->kl", w, Z, Z)
    penalty = np.zeros_like(G)
    if ridge is not None:
        for j in range(1, Z.shape[2]):
            penalty[j, j] = ridge
    rhs = np.einsum("i,ijk,ij->k", w, Z, y)
    alpha = np.linalg.solve(G + penalty, rhs)
    active = False
    if ridge is not None and alpha[-1] < 0.0:
        # Exact active-set solution for the one nonnegative vertical coefficient.
        alpha[:-1] = np.linalg.solve((G + penalty)[:-1, :-1], rhs[:-1])
        alpha[-1] = 0.0
        active = True
    coef = np.zeros(X.shape[2])
    coef[: len(alpha)] = alpha / scale[: len(alpha)]
    if ridge is None:
        coef = np.r_[float(alpha[0] / scale[0]), np.zeros(X.shape[2] - 1)]
    return {
        "eta_n_per_m": float(coef[0]),
        "eta_s_per_m": float(coef[1]) if dual else 0.0,
        "eta_v_per_m": float(coef[-1]),
        "vertical_nonnegative_bound_active": active,
        "dual_geology": dual,
        "ridge": ridge,
        "training_wells": sorted(wells),
        "training_edges": len(w),
        "design_RMS": scale.tolist(),
        "normalized_Gram_condition": float(np.linalg.cond(G)),
        "vertical_WOB_normalization": "none; independent effective reference term",
    }


def integrate(t0, profiles, n, axis, model, step=1.25, diagnostics=False):
    en, es, ev = (model[k] for k in ["eta_n_per_m", "eta_s_per_m", "eta_v_per_m"])
    if ev == 0.0:
        return two.integrate(t0, profiles, n, axis, en, es, step, diagnostics)
    tx, ty, tz = map(float, t0)
    nx, ny, nz = map(float, n)
    sx, sy, sz = map(float, axis)
    E = N = 0.0
    max_i = math.degrees(math.acos(np.clip(tz, -1, 1)))

    def unit(x, y, z):
        q = math.sqrt(x * x + y * y + z * z)
        return x / q, y / q, z / q

    def rhs(x, y, z, w):
        cn = nx * x + ny * y + nz * z
        cs = sx * x + sy * y + sz * z
        gn = en * w * cn
        gs = es * w * cs
        gv = ev * z
        return (
            gn * (nx - cn * x) + gs * (sx - cs * x) - gv * z * x,
            gn * (ny - cn * y) + gs * (sy - cs * y) - gv * z * y,
            gn * (nz - cn * z) + gs * (sz - cs * z) + gv * (1 - z * z),
        )

    for p in profiles:
        L = p["hi"] - p["lo"]
        count = max(1, math.ceil(L / step))
        ds = L / count
        w = p["wob"] / 100.0
        for _ in range(count):
            a = rhs(tx, ty, tz, w)
            v2 = unit(tx + 0.5 * ds * a[0], ty + 0.5 * ds * a[1], tz + 0.5 * ds * a[2])
            b = rhs(*v2, w)
            v3 = unit(tx + 0.5 * ds * b[0], ty + 0.5 * ds * b[1], tz + 0.5 * ds * b[2])
            c = rhs(*v3, w)
            v4 = unit(tx + ds * c[0], ty + ds * c[1], tz + ds * c[2])
            d = rhs(*v4, w)
            E += ds * (tx + 2 * v2[0] + 2 * v3[0] + v4[0]) / 6
            N += ds * (ty + 2 * v2[1] + 2 * v3[1] + v4[1]) / 6
            tx, ty, tz = unit(
                tx + ds * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6,
                ty + ds * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6,
                tz + ds * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6,
            )
            if diagnostics:
                max_i = max(max_i, math.degrees(math.acos(np.clip(tz, -1, 1))))
    p = np.array([E, N])
    if diagnostics:
        return p, {
            "predicted_max_inclination_deg": max_i,
            "final_tangent": [tx, ty, tz],
        }
    return p


def predict(s, m, step=1.25, diagnostics=False):
    return integrate(
        s["initial_tangent"],
        s["profiles"],
        s["normal"],
        two.strike(s["down_dip_azimuth_deg"]),
        m,
        step,
        diagnostics,
    )
