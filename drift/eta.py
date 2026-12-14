import math
from collections import Counter
import numpy as np


def integrate(initial_tangent, profiles, normal, eta, step=1.25, diagnostics=False):
    """Initial pose and independent profiles only; no observed endpoints."""
    tx, ty, tz = map(float, initial_tangent)
    nx, ny, nz = normal
    ex = ey = 0.0
    c2 = (nx * tx + ny * ty + nz * tz) ** 2
    c2min = c2max = c2
    incl_max = math.degrees(math.acos(max(-1.0, min(1.0, tz))))

    def norm(x, y, z):
        q = math.sqrt(x * x + y * y + z * z)
        return x / q, y / q, z / q

    def rhs(x, y, z, gain):
        c = nx * x + ny * y + nz * z
        f = gain * c
        return f * (nx - c * x), f * (ny - c * y), f * (nz - c * z)

    if eta == 0.0:
        length = sum(p["hi"] - p["lo"] for p in profiles)
        ex, ey = tx * length, ty * length
    else:
        for p in profiles:
            length = p["hi"] - p["lo"]
            count = max(1, math.ceil(length / step))
            ds = length / count
            gain = eta * p["wob"] / 100.0
            for _ in range(count):
                a = rhs(tx, ty, tz, gain)
                v2 = norm(
                    tx + 0.5 * ds * a[0], ty + 0.5 * ds * a[1], tz + 0.5 * ds * a[2]
                )
                b = rhs(*v2, gain)
                v3 = norm(
                    tx + 0.5 * ds * b[0], ty + 0.5 * ds * b[1], tz + 0.5 * ds * b[2]
                )
                c = rhs(*v3, gain)
                v4 = norm(tx + ds * c[0], ty + ds * c[1], tz + ds * c[2])
                d = rhs(*v4, gain)
                ex += ds * (tx + 2 * v2[0] + 2 * v3[0] + v4[0]) / 6
                ey += ds * (ty + 2 * v2[1] + 2 * v3[1] + v4[1]) / 6
                tx, ty, tz = norm(
                    tx + ds * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6,
                    ty + ds * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6,
                    tz + ds * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6,
                )
                if diagnostics:
                    z2 = (nx * tx + ny * ty + nz * tz) ** 2
                    c2min = min(c2min, z2)
                    c2max = max(c2max, z2)
                    incl_max = max(
                        incl_max, math.degrees(math.acos(max(-1.0, min(1.0, tz))))
                    )
    pred = np.array([ex, ey])
    if diagnostics:
        return pred, {
            "predicted_c_squared_min": c2min,
            "predicted_c_squared_max": c2max,
            "predicted_max_inclination_deg": incl_max,
            "final_tangent": [tx, ty, tz],
        }
    return pred


def predict(s, eta, step=1.25, diagnostics=False):
    return integrate(
        s["initial_tangent"], s["profiles"], s["normal"], eta, step, diagnostics
    )


def curvature_fit(edges, wells):
    rr = [e for e in edges if e["well"] in wells]
    lengths = Counter()
    for e in rr:
        lengths[e["well"]] += e["ds"]
    numerator = denominator = 0.0
    for e in rr:
        weight = e["ds"] / lengths[e["well"]] / len(wells)
        t = np.asarray(e["t"])
        n = np.asarray(e["normal"])
        c = float(t @ n)
        x = (e["wob"] / 100.0) * c * (n - c * t)
        observed = e["ki"] * np.asarray(e["ei"]) + e["ka"] * np.asarray(e["ea"])
        numerator += weight * float(x @ observed)
        denominator += weight * float(x @ x)
    eta = numerator / denominator if denominator > 1e-24 else 0.0
    return {
        "eta_per_m": eta,
        "training_wells": sorted(wells),
        "training_edges": len(rr),
        "fit_target": "equal-well length-weighted tangent-plane curvature squared error",
    }
