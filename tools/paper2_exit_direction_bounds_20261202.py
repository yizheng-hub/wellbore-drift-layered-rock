"""Bound what amplitude-only or regional bearing blending can fix on the fixed cohorts."""

import json

import numpy as np

from paper2_exit_amplitude_replay_20261202 import BASE, FEATURES, MODES, OUT, by_interval, digest, read, vector


REPLAY = OUT / "offset_log_amplitude_replay.json"


def intersect(a, b):
    if a is None or b is None:
        return None
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo <= hi else None


def inside_ball(x, d, radius):
    step = float(d @ d)
    if not step:
        return (-np.inf, np.inf) if np.linalg.norm(x) <= radius else None
    center = -float(x @ d) / step
    slack = radius**2 - np.linalg.norm(x + center * d)**2
    if slack < 0:
        return None
    width = np.sqrt(slack / step)
    return (center - width, center + width)


def nonnegative(constant, slope):
    if not slope:
        return (-np.inf, np.inf) if constant >= 0 else None
    zero = -constant / slope
    return (zero, np.inf) if slope > 0 else (-np.inf, zero)


def blend_intervals(anchor, regional, actual, tolerance):
    """Return weights for which the mixed vector lies in the error disk and bearing cone."""
    if np.linalg.norm(actual) < 0.01:
        return []
    step = regional - anchor
    allowed = intersect((0.0, 1.0), inside_ball(anchor - actual, step, tolerance))
    tangent = float(np.tan(np.deg2rad(15)))
    cross_axis = np.array([-actual[1], actual[0]])
    for boundary in (tangent * actual + cross_axis, tangent * actual - cross_axis):
        allowed = intersect(allowed, nonnegative(float(anchor @ boundary), float(step @ boundary)))
    if allowed is None:
        return []
    invisible = inside_ball(anchor, step, 0.01)
    if invisible is None:
        return [allowed]
    if not np.linalg.norm(step) and np.linalg.norm(anchor) >= 0.01:
        return [allowed]
    sides = [intersect(allowed, part) for part in ((-np.inf, invisible[0]), (invisible[1], np.inf))]
    return [part for part in sides if part is not None and np.isfinite(part).all()]


def best_possible(by_row):
    endpoints = sorted({float(x) for intervals in by_row.values() for pair in intervals for x in pair})
    if not endpoints:
        return dict(count=0, weight=None, intervals=[])
    probes = endpoints + [(lo + hi) / 2 for lo, hi in zip(endpoints[:-1], endpoints[1:])]
    count, weight, passing = max(
        (len(passing), -weight, passing)
        for weight in probes
        for passing in [[uid for uid, intervals in by_row.items() if any(lo <= weight <= hi for lo, hi in intervals)]]
    )
    return dict(count=count, weight=-weight, intervals=passing)


def free_bearing_rescue(direction, actual, tolerance):
    magnitude = float(np.linalg.norm(actual))
    if not np.linalg.norm(direction) or magnitude < 0.01:
        return None
    relative = float(np.rad2deg(np.arccos(np.clip(direction @ actual / magnitude, -1, 1))))
    # For each candidate angle, the closest allowed endpoint lies at max(1 cm, projection).
    lo, hi = 0.0, 15.0
    for _ in range(42):
        angle = (lo + hi) / 2
        projection = magnitude * np.cos(np.deg2rad(angle))
        cross = magnitude * np.sin(np.deg2rad(angle))
        if np.hypot(max(0.0, 0.01 - projection), cross) <= tolerance:
            lo = angle
        else:
            hi = angle
    return dict(error_deg=relative, admissible_error_deg=lo,
                minimum_correction_deg=max(0.0, relative - lo))


def beta_interval(allowed, anchor, z):
    if allowed is None:
        return None
    step = anchor * z
    if step == 0:
        return (-1.0, 1.0) if allowed[0] <= anchor <= allowed[1] else None
    return intersect((-1.0, 1.0), sorted((bound - anchor) / step for bound in allowed))


def audit(stage, lengths):
    references = by_interval(stage["rows"])
    blend, corrections, terms = {}, {}, {g: {} for g in FEATURES}
    for uid, row in stage["feature_audit"].items():
        models = references[uid]
        anchor = vector(models["unmodulated_projection"], "predicted")
        regional = vector(models["regional"], "predicted")
        actual = vector(models["regional"], "actual")
        tolerance = 0.005 * lengths[uid]
        blend[uid] = blend_intervals(anchor, regional, actual, tolerance)
        corrections[uid] = free_bearing_rescue(np.asarray(row["u"]), actual, tolerance)
        for graph, item in row["features"].items():
            beta = beta_interval(item["allowed_amplitudes_m"], row["base_amplitude_m"], item["z"])
            terms[graph][uid] = dict(fold=row["fold"], allowed_beta=beta)
            assert bool(beta) == item["can_hit"]
    per_graph = {}
    for graph, rows in terms.items():
        by_fold = {}
        for name in stage["fits"]:
            by_fold[name] = best_possible({uid: [row["allowed_beta"]] if row["allowed_beta"] else []
                                           for uid, row in rows.items() if row["fold"] == name})
        per_graph[graph] = dict(maximum=sum(row["count"] for row in by_fold.values()), by_fold=by_fold, rows=rows)
    return dict(fixed_bearing_free_amplitudes=stage["metrics"]["direction_oracle"]["joint_count"],
                shared_geographic_weight=best_possible(blend), individually_blended=sum(bool(v) for v in blend.values()),
                allowed_weight_by_interval=blend, minimum_free_bearing_correction=corrections, amplitude_options=per_graph)


def main():
    replay = read(REPLAY)
    baseline = read(BASE)
    out = dict(input_sha256={p.name: digest(p) for p in (REPLAY, BASE)},
               scope="Retrospective geometric limits; no test outcomes fit a deployable estimate.")
    out["closed"] = {stage: audit(group, baseline["closed"]["lengths_m"])
                     for stage, group in replay["closed"].items()}
    out["natural"] = {mode: {stage: audit(group, baseline["natural"]["lengths_m"])
                             for stage, group in replay["natural"][mode].items()} for mode in MODES}
    with (OUT / "exit_direction_recoverability.json").open("w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2, allow_nan=False)
    for groups in (out["closed"], *(out["natural"][mode] for mode in MODES)):
        for stage, group in groups.items():
            print(stage, group["fixed_bearing_free_amplitudes"], group["shared_geographic_weight"]["count"],
                  group["individually_blended"], {g: v["maximum"] for g, v in group["amplitude_options"].items()})


if __name__ == "__main__":
    main()
