import math
from collections import Counter
import numpy as np

H_GRID = (-0.5, -0.2, 0.2, 0.4, 0.6)


def force_vector(t, n, h):
    """Exact transverse-isotropic special case of Gao's Eq. 12 in 3D."""
    nt = float(np.dot(n, t))
    return h * nt / (1 - h * nt * nt) * (n - nt * t)


def modulation(shape, beta, z):
    if shape == "identity":
        return 1.0
    if shape == "exp_z":
        return math.exp(beta * z)
    if shape == "exp_tanh_z":
        return math.exp(beta * math.tanh(z))
    if shape == "one_plus_tanh_z":
        return 1.0 + beta * math.tanh(z)
    raise ValueError(shape)


def fit(edges, wells, candidate):
    rr = [r for r in edges if r["well"] in wells]
    totals = Counter()
    for r in rr:
        totals[r["well"]] += r["ds"]
    weights = [r["ds"] / totals[r["well"]] / len(wells) for r in rr]
    mu = sum(w * r["rpm"] for w, r in zip(weights, rr))
    sigma = max(
        1.0, math.sqrt(sum(w * (r["rpm"] - mu) ** 2 for w, r in zip(weights, rr)))
    )
    numerator = denominator = 0.0
    for w, r in zip(weights, rr):
        t = np.asarray(r["t"])
        n = np.asarray(r["normal"])
        g = force_vector(t, n, candidate["h"])
        z = max(-2.0, min(2.0, (r["rpm"] - mu) / sigma))
        f = r["wob"] / 100 * modulation(candidate["shape"], candidate["beta"], z)
        xi = f * float(g @ np.asarray(r["ei"]))
        xa = f * float(g @ np.asarray(r["ea"]))
        numerator += w * (xi * r["ki"] + xa * r["ka"])
        denominator += w * (xi * xi + xa * xa)
    gain = max(0.0, numerator / denominator) if denominator > 1e-24 else 0.0
    return {
        **candidate,
        "gain_per_m": gain,
        "rpm_train_mean": mu,
        "rpm_train_scale": sigma,
        "training_wells": sorted(wells),
        "training_edges": len(rr),
    }


def integrate(initial_tangent, profiles, normal, model, step=1.25):
    """No endpoint or internal measured tangent is accepted by this function."""
    tx, ty, tz = map(float, initial_tangent)
    if model["shape"] == "geometry" or model.get("gain_per_m", 0.0) == 0:
        length = sum(p["hi"] - p["lo"] for p in profiles)
        return np.array([tx * length, ty * length])
    nx, ny, nz = normal
    h = model["h"]
    ex = ey = 0.0

    def normalize(x, y, z):
        norm = math.sqrt(x * x + y * y + z * z)
        return x / norm, y / norm, z / norm

    def rhs(x, y, z, gain):
        c = nx * x + ny * y + nz * z
        factor = gain * h * c / (1.0 - h * c * c)
        return factor * (nx - c * x), factor * (ny - c * y), factor * (nz - c * z)

    for p in profiles:
        length = p["hi"] - p["lo"]
        count = max(1, math.ceil(length / step))
        ds = length / count
        z = max(
            -2.0,
            min(2.0, (p["rpm"] - model["rpm_train_mean"]) / model["rpm_train_scale"]),
        )
        gain = (
            model["gain_per_m"]
            * (p["wob"] / 100)
            * modulation(model["shape"], model["beta"], z)
        )
        for _ in range(count):
            a = rhs(tx, ty, tz, gain)
            v2 = normalize(
                tx + 0.5 * ds * a[0], ty + 0.5 * ds * a[1], tz + 0.5 * ds * a[2]
            )
            b = rhs(*v2, gain)
            v3 = normalize(
                tx + 0.5 * ds * b[0], ty + 0.5 * ds * b[1], tz + 0.5 * ds * b[2]
            )
            c = rhs(*v3, gain)
            v4 = normalize(tx + ds * c[0], ty + ds * c[1], tz + ds * c[2])
            d = rhs(*v4, gain)
            ex += ds * (tx + 2 * v2[0] + 2 * v3[0] + v4[0]) / 6
            ey += ds * (ty + 2 * v2[1] + 2 * v3[1] + v4[1]) / 6
            tx, ty, tz = normalize(
                tx + ds * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6,
                ty + ds * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6,
                tz + ds * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6,
            )
    return np.array([ex, ey])


def predict(s, model, step=1.25):
    return integrate(s["initial_tangent"], s["profiles"], s["normal"], model, step)
