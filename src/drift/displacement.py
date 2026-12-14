from collections import Counter
from itertools import product
import numpy as np

GAINS = (0.0, *(1.0 / x for x in (3200, 1600, 800, 400, 200, 100, 50, 25)))
GRAMMAR = [
    "/".join(x)
    for x in product(
        ("exponential", "reciprocal"), ("double_angle", "sine"), ("dip", "strike")
    )
]


def columns(s, graph, gain):
    memory, response, axis = graph.split("/")
    length = s["length_m"]
    rate = gain * s["profiles"][0]["wob"] / 100
    x = length * rate
    # Integrate either exp(-rate*s) or 1/(1+rate*s) along the segment.
    a = (
        length
        if rate == 0
        else (-np.expm1(-x) if memory == "exponential" else np.log1p(x)) / rate
    )
    dip = np.deg2rad(s["dip_deg"])
    theta = np.deg2rad(s["down_dip_azimuth_deg"] + (90 if axis == "strike" else 0))
    scale = np.sin(2 * dip) if response == "double_angle" else 2 * np.sin(dip)
    return a * np.array(s["initial_tangent"][:2]), (length - a) * scale * np.array(
        [np.sin(theta), np.cos(theta)]
    )


def fit(train, graph):
    counts = Counter(s["well"] for s in train)
    weights = np.array([1 / counts[s["well"]] for s in train])[:, None]
    actual = np.array([s["true_EN_m"] for s in train])
    trials = []
    bound = np.sin(np.deg2rad(3))
    for gain in GAINS:
        a, c = map(np.array, zip(*(columns(s, graph, gain) for s in train)))
        denom = np.sum(weights * c * c)
        b = (
            np.clip(np.sum(weights * c * (actual - a)) / denom, -bound, bound)
            if denom
            else 0.0
        )
        trials.append((np.sum(weights * (actual - a - b * c) ** 2), gain, b))
    return min(trials)[1:]


def evaluate(sections, groups=None):
    """Fixed-formula whole-well or grouped validation with one entry load per section."""
    folds = {s["well"]: (groups[s["well"]] if groups else s["well"]) for s in sections}
    if len(set(folds.values())) < 2:
        raise ValueError("Need two or more groups")
    result = {}
    for graph in GRAMMAR:
        wells = {}
        for held in sorted(set(folds.values())):
            train = [s for s in sections if folds[s["well"]] != held]
            gain, b = fit(train, graph)
            for s in sections:
                if folds[s["well"]] != held:
                    continue
                a, c = columns(s, graph, gain)
                y = a + b * c
                obs = np.array(s["true_EN_m"])
                angle = None
                if min(np.linalg.norm(obs), np.linalg.norm(y)) >= 0.01:
                    angle = abs(
                        (np.degrees(np.arctan2(*obs) - np.arctan2(*y)) + 180) % 360
                        - 180
                    )
                wells.setdefault(s["well"], []).append(
                    (float(np.sum((y - obs) ** 2)), angle)
                )
        mse = [np.mean([z[0] for z in rows]) for rows in wells.values()]
        valid = [[z[1] for z in rows if z[1] is not None] for rows in wells.values()]
        angles = [np.mean(row) for row in valid if row]
        result[graph] = dict(
            rmse_m=float(np.sqrt(np.mean(mse))),
            mae_deg=float(np.mean(angles)) if angles else None,
        )
    return result
