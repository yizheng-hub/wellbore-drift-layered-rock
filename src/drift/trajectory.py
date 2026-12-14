import math
import numpy as np
from scipy.integrate import solve_ivp
from . import two

VERTICAL = np.array([0.0, 0.0, 1.0])


def path_predict(profiles, targets, model, step=1.25):
    """From vertical wellhead once. T/S poses and coordinates are not inputs."""
    tx = ty = 0.0
    tz = 1.0
    E = N = 0.0
    max_i = 0.0
    snapshots = {}
    if model["kind"] == "regional_natural":
        return {
            name: {
                "EN_m": (np.array(model["velocity_EN"]) * md).tolist(),
                "max_inclination_deg": None,
            }
            for name, md in targets.items()
        }
    en = model.get("eta_n_per_m", 0.0)
    es = model.get("eta_s_per_m", 0.0)
    ev = model.get("eta_v_per_m", 0.0)

    def unit(x, y, z):
        q = math.sqrt(x * x + y * y + z * z)
        return x / q, y / q, z / q

    for p in profiles:
        L = p["hi"] - p["lo"]
        w = p["wob"] / 100.0
        n = p["normal"]
        known = n is not None
        if known:
            nx, ny, nz = n
            sx, sy, sz = two.strike(p["phi"])
        else:
            nx = ny = 0.0
            nz = 1.0
            sx = sy = sz = 0.0
        no_geology = not known or (
            (model["kind"] == "gao_natural" and model["gain_per_m"] == 0.0)
            or (model["kind"] != "gao_natural" and en == 0.0 and es == 0.0)
        )
        if no_geology and (ev == 0.0 or abs(tx) + abs(ty) < 1e-15):
            E += tx * L
            N += ty * L
        else:

            def rhs(x, y, z):
                cn = nx * x + ny * y + nz * z
                cs = sx * x + sy * y + sz * z
                if not known:
                    gn = gs = 0.0
                elif model["kind"] == "gao_natural":
                    h = model["h"]
                    gn = model["gain_per_m"] * w * h * cn / (1 - h * cn * cn)
                    gs = 0.0
                else:
                    gn = en * w * cn
                    gs = es * w * cs
                gv = ev * z
                return (
                    gn * (nx - cn * x) + gs * (sx - cs * x) - gv * z * x,
                    gn * (ny - cn * y) + gs * (sy - cs * y) - gv * z * y,
                    gn * (nz - cn * z) + gs * (sz - cs * z) + gv * (1 - z * z),
                )

            count = max(1, math.ceil(L / step))
            ds = L / count
            for _ in range(count):
                a = rhs(tx, ty, tz)
                v2 = unit(
                    tx + 0.5 * ds * a[0], ty + 0.5 * ds * a[1], tz + 0.5 * ds * a[2]
                )
                b = rhs(*v2)
                v3 = unit(
                    tx + 0.5 * ds * b[0], ty + 0.5 * ds * b[1], tz + 0.5 * ds * b[2]
                )
                c = rhs(*v3)
                v4 = unit(tx + ds * c[0], ty + ds * c[1], tz + ds * c[2])
                d = rhs(*v4)
                E += ds * (tx + 2 * v2[0] + 2 * v3[0] + v4[0]) / 6
                N += ds * (ty + 2 * v2[1] + 2 * v3[1] + v4[1]) / 6
                tx, ty, tz = unit(
                    tx + ds * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6,
                    ty + ds * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6,
                    tz + ds * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6,
                )
                max_i = max(max_i, math.degrees(math.acos(np.clip(tz, -1, 1))))
        for name, md in targets.items():
            if abs(p["hi"] - md) < 1e-7:
                snapshots[name] = {
                    "EN_m": [E, N],
                    "tangent": [tx, ty, tz],
                    "max_inclination_deg": max_i,
                }
    assert set(snapshots) == set(targets)
    return snapshots


def unit(values):
    return values / np.linalg.norm(values)


def integrate(profiles, tangent, model):
    """Integrate east/north increment and tangent over the supplied MD profiles."""
    state = np.r_[0.0, 0.0, tangent]
    for p in profiles:
        length = p["hi"] - p["lo"]
        assert length > 0
        normal = p["normal"]
        strike = None if normal is None else np.asarray(two.strike(p["phi"]))
        wob_ratio = p["wob"] / 100.0

        def rhs(_, y):
            t = unit(y[2:])
            if normal is None:
                dt = np.zeros(3)
            else:
                cn, cs = normal @ t, strike @ t
                if model["kind"] == "gao_natural":
                    h = model["h"]
                    gn = model["gain_per_m"] * wob_ratio * h * cn / (1 - h * cn**2)
                    gs = 0.0
                else:
                    gn = model.get("eta_n_per_m", 0.0) * wob_ratio * cn
                    gs = model.get("eta_s_per_m", 0.0) * wob_ratio * cs
                dt = gn * (normal - cn * t) + gs * (strike - cs * t)
            cz = t[2]
            dt += model.get("eta_v_per_m", 0.0) * cz * (VERTICAL - cz * t)
            return np.r_[t[:2], dt]

        solution = solve_ivp(
            rhs, (0.0, length), state, method="DOP853", rtol=1e-11, atol=1e-12
        )
        assert solution.success
        state = solution.y[:, -1]
        state[2:] = unit(state[2:])
    return state[:2], state[2:]


def scores(observed, predicted):
    radius, pred_radius = np.linalg.norm(observed), np.linalg.norm(predicted)
    angle = None
    if min(radius, pred_radius) >= 0.01:
        obs_theta = np.degrees(np.arctan2(*observed))
        pred_theta = np.degrees(np.arctan2(*predicted))
        angle = abs(float((pred_theta - obs_theta + 180) % 360 - 180))
    return {
        "vector_error_m": float(np.linalg.norm(predicted - observed)),
        "distance_abs_error_m": float(abs(pred_radius - radius)),
        "azimuth_error_deg": angle,
    }
