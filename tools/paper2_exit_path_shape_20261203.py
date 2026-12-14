"""Compare history-only horizontal path and turning formulas on the fixed exit cohorts."""

import argparse
import json
from urllib.request import Request, urlopen

import numpy as np

from paper2_exit_amplitude_replay_20261202 import BASE, OUT, ROOT, attainable, by_interval, digest, read, record, scores, vector
from paper2_exit_baselines_20261202 import equal_wells
from paper2_exit_bearing_rotation_20261202 import LOCAL_API, audit_choices, clockwise
from paper2_full_exit_linear_force_20261202 import OUTPUT as PHYSICS
from paper2_blind_validation import write_new


LOCK = ROOT / "tools/paper2_exit_path_shape_lock_20261203.json"
CHOICE = OUT / "blind_path_shape_choice_20261203.json"
LABELS = OUT / "full_exit_path_labels_20261203.json"
NESTED = OUT / "exit_rotation_nested.json"
OUTPUT = OUT / "exit_path_shape_20261203.json"
CONTROLS = ("gao_exact", "entry", "regional", "project_region_exact")


def select(lock):
    settings = lock["audit"]
    prompt = (
        "Select exactly one candidate for estimating the horizontal exit vector of a near-vertical well before drilling. "
        "All options first scale the planned length using the same historical horizontal path per metre. Historical wells "
        "have same-source station sequences. The other predictions estimate how much of the path is retained in the chord, "
        "or estimate the first and second half chords separately. Each option uses only previously drilled offset wells, "
        "and there are few such wells per formation. No outcomes or rankings are available. Reply with JSON keys graph "
        "(one exact identifier) and reason (one sentence). Options: " + json.dumps(lock["menus"])
    )
    model = settings["model"]
    with urlopen(LOCAL_API + "/tags", timeout=10) as reply:
        fingerprint = next(e["digest"] for e in json.load(reply)["models"] if e["name"] == model)
    body = dict(model=model, prompt=prompt, format="json", stream=False, think=False,
                options=dict(seed=settings["seed"], temperature=0, num_predict=280))
    req = Request(LOCAL_API + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as reply:
        answer = json.load(reply)
    try:
        proposed = json.loads(answer["response"])["graph"]
    except (ValueError, KeyError, TypeError):
        proposed = None
    selected = proposed if isinstance(proposed, str) and proposed in lock["menus"] else None
    write_new(CHOICE, dict(lock_sha256=digest(LOCK), model_digest=fingerprint, request=body, answer=answer, selected=selected))
    print(selected)


def unit(v):
    size = np.linalg.norm(v)
    return np.asarray(v) / size if size > 1e-12 else None


def transform(v, phasor):
    return phasor[0] * v + phasor[1] * clockwise(v)


def relative(a, b):
    return np.array([a @ b, clockwise(a) @ b])


def training_geometry(natural, allowed, nested):
    residuals = {r["uid"]: r for r in nested["calibration"]}
    history = []
    for uid, row in natural.items():
        if row["well"] not in allowed:
            continue
        label = row["primary"]
        path, length = label["path_m"], row["length_m"]
        r = label["retained_fraction"]
        if not (path > 0 and length > 0 and r is not None):
            continue
        phase = None
        if uid in residuals and min(h["net_m"] for h in label["halves"]) >= 0.01:
            residual = np.asarray(residuals[uid]["phasor"])
            anchor = transform(unit(label["net_EN_m"]), residual * [1., -1.])
            first, second = [unit(h["net_EN_m"]) for h in label["halves"]]
            phase = dict(early=relative(anchor, first), turn=relative(first, second),
                         first_share=label["halves"][0]["path_m"] / path,
                         retained=[h["retained_fraction"] for h in label["halves"]])
        history.append(dict(uid=uid, well=row["well"], layer=row["layer"], p=path / length, r=min(1., r),
                            k=-np.log(min(1., r)) / length if label["net_m"] >= 0.01 else None, phase=phase))
    return history


def path_models(length, layer, heading, original, history):
    graphs = ("empirical_retention", "footage_retention", "two_half_geometry")
    if not length or heading is None or not history:
        return {name: original for name in (*graphs, "uncancelled_path")}, dict(fallback="original_projection")
    same = [row for row in history if row["layer"] == layer]
    use_layer = len({row["well"] for row in same}) >= 2
    pool = same if use_layer else history
    path = float(length * equal_wells(pool, lambda h: h["p"]))
    ratio = float(equal_wells(pool, lambda h: h["r"]))
    recognized = [row for row in pool if row["k"] is not None]
    k = float(equal_wells(recognized, lambda h: h["k"])) if recognized else None
    empirical = path * ratio * heading
    footage = path * np.exp(-k * length) * heading if k is not None else empirical
    phases = [row for row in pool if row["phase"] is not None]
    early, twist = (unit(equal_wells(phases, lambda h: h["phase"][field])) if phases else None for field in ("early", "turn"))
    two_halves = empirical
    phase_fit = None
    if len({h["well"] for h in phases}) >= 2 and early is not None and twist is not None:
        share = float(equal_wells(phases, lambda h: h["phase"]["first_share"]))
        r1, r2 = equal_wells(phases, lambda h: h["phase"]["retained"])
        h1 = transform(heading, early)
        h2 = transform(h1, twist)
        two_halves = path * (share * r1 * h1 + (1 - share) * r2 * h2)
        phase_fit = dict(first_path_share=share, half_retained=[float(r1), float(r2)],
                         early_offset_deg=float(np.rad2deg(np.arctan2(early[1], early[0]))),
                         bend_deg=float(np.rad2deg(np.arctan2(twist[1], twist[0]))))
    return dict(empirical_retention=empirical, footage_retention=footage, two_half_geometry=two_halves,
                uncancelled_path=path * heading), dict(path_m=path, retained_fraction=ratio, k_per_m=k,
                formation_specific=use_layer, calibration_sections=[h["uid"] for h in pool],
                phase_sections=[h["uid"] for h in phases], phase_fit=phase_fit)


def source_bounds(rows, lengths, geometries):
    by_model = {}
    for row in rows:
        uid, model = row["interval"], row["model"]
        targets = geometries[uid]
        choices = []
        for s in [targets["primary"], *targets["alternatives"]]:
            actual = s["net_EN_m"]
            forecast = vector(row, "predicted")
            scored = record(model, dict(row, actual_E_m=actual[0], actual_N_m=actual[1]), forecast)
            a = scored["direction_abs_error_deg"]
            choices.append(a is not None and a <= 15. and scored["vector_squared_error_m2"] <= (0.005 * lengths[uid]) ** 2)
        assert choices[0] == row["joint_pass"]
        by_model.setdefault(model, {})[uid] = choices
    return {name: dict(min_joint=sum(all(z) for z in case.values()), max_joint=sum(any(z) for z in case.values()), rows=case)
            for name, case in by_model.items()}


def evaluate(stage, nested, length_labels, geom, natural, names, selected, rule):
    cases = by_interval(stage["rows"])
    predictions, audit = [], {}
    fits = nested["fits"]
    for uid, info in stage["inputs"].items():
        calibration = fits[info["fold"]]
        assert set(calibration["train"]) == set(info["train"])
        assert geom[uid]["well"] in calibration["test"] and geom[uid]["well"] not in info["train"]
        history = training_geometry(natural, set(info["train"]), calibration)
        models = cases[uid]
        ref = models["district_gao_exact"]
        heading = unit(vector(ref, "predicted"))
        raw = vector(models["project_region_exact"], "predicted")
        forecasts, measures = path_models(info["planned_length_m"], ref["layer"], heading, raw, history)
        for name, v in forecasts.items():
            predictions.append(record(name, ref, v))
        predictions.extend(models[name].copy() for name in CONTROLS)
        audit[uid] = measures
    # The held-out polyline is first read here, after each forecast vector is fixed.
    for uid, models in cases.items():
        ref = models["district_gao_exact"]
        actual = vector(ref, "actual")
        o = geom[uid]["primary"]
        np.testing.assert_allclose(actual, o["net_EN_m"], atol=1e-8)
        a = audit[uid]
        if "path_m" in a:
            a.update(actual_path_m=o["path_m"], actual_retained_fraction=o["retained_fraction"])
    metrics = scores(predictions, length_labels)
    labels = {uid: geom[uid] for uid in length_labels}
    geometry = {name: {"fixed_radius": 0, "fixed_bearing": 0} for name in (*names, "project_region_exact")}
    for row in predictions:
        name, uid = row["model"], row["interval"]
        if name not in geometry:
            continue
        y, v = vector(row, "actual"), vector(row, "predicted")
        actual, magnitude = np.linalg.norm(y), np.linalg.norm(v)
        geometry[name]["fixed_radius"] += int(min(actual, magnitude) >= 0.01 and abs(actual - magnitude) <= 0.005 * length_labels[uid])
        u = unit(v)
        if u is not None:
            diagnostic, _ = attainable(row, magnitude, u, 0., length_labels[uid])
            geometry[name]["fixed_bearing"] += int(diagnostic["allowed_amplitudes_m"] is not None)
    return dict(rows=predictions, audit=audit, metrics=metrics, choice=audit_choices(metrics, names, selected, rule),
                geometry=geometry, endpoint_source_bounds=source_bounds(predictions, length_labels, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--output", type=type(OUTPUT), default=OUTPUT)
    args = parser.parse_args()
    lock = read(LOCK)
    if args.select:
        select(lock)
        return
    paths = (CHOICE, PHYSICS, BASE, LABELS, NESTED)
    choice, physics, base, geom, nested = map(read, paths)
    assert choice["lock_sha256"] == digest(LOCK)
    assert len(geom["closed"]) == lock["target"]["closed"] and len(geom["natural"]) == lock["target"]["natural"]
    result = dict(scope=lock["scope"], sha256={p.name: digest(p) for p in (*paths, LOCK)}, cases={})
    configurations = [("complete_whole_well", "closed", physics["closed"], nested["closed"]),
                      ("complete_spatial", "closed", physics["closed_spatial"], nested["natural"]["spatial"])]
    configurations += [(name, "natural", cases, nested["natural"][name]) for name, cases in physics["natural"].items()]
    for name, cohort, predictions, cal in configurations:
        for key, stage in predictions.items():
            result["cases"][name + "/" + key] = evaluate(stage, cal[key], base[cohort]["lengths_m"], geom[cohort],
                geom["natural"], tuple(lock["menus"]), choice["selected"], lock["audit"]["engineer"])
    write_new(args.output, result)
    for name, case in result["cases"].items():
        print(name, {k: (v["joint_count"], round(v["vector_RMSE_m"], 3), v["bearing_count"]) for k, v in case["metrics"].items()})


if __name__ == "__main__":
    main()
