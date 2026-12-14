"""Transfer signed bearing residuals across physical wells at fixed exit amplitude."""

import argparse
from collections import Counter
import hashlib
import json
from urllib.request import Request, urlopen

import numpy as np

from paper2_exit_amplitude_replay_20261202 import (
    BASE, MODES, OUT, ROOT, attainable, by_interval, digest, paired_comparisons, projection, read, record, scores, vector,
)


LOCK = ROOT / "tools/paper2_exit_rotation_lock_20261202.json"
CHOICE = OUT / "blind_rotation_choice.json"
LOCKED_AMPLITUDE = OUT / "offset_log_amplitude_replay.json"
REPLAY = OUT / "exit_bearing_rotation.json"
LOCAL_API = "http://127.0.0.1:11434/api"
STAGES = ("design", "design_earlier")
CONTROLS = ("gao", "entry", "regional", "district_gao")


def select(lock):
    menu = lock["menus"]
    audit = lock["choice_audit"]
    prompt = (
        "For a near-vertical design, select one structure for transferring the signed bearing bias of "
        "a formation-force-plus-regional forecast across historical wells. Each option estimates one "
        "circular mean rotation from historical calibration endpoints, and keeps amplitude fixed. "
        "Predicting an undrilled target uses no target survey or field outcomes. Under a one-choice "
        "budget, reply with JSON containing graph (one exact candidate name) and a one-sentence reason. "
        "Candidate definitions: " + json.dumps(menu)
    )
    model = audit["model"]
    with urlopen(LOCAL_API + "/tags", timeout=10) as reply:
        model_digest = next(r["digest"] for r in json.load(reply)["models"] if r["name"] == model)
    body = dict(model=model, prompt=prompt, format="json", stream=False, think=False,
                options=dict(seed=audit["seed"], temperature=0, num_predict=320))
    request = Request(LOCAL_API + "/generate", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as reply:
        response = json.load(reply)
    try:
        answer = json.loads(response["response"])["graph"]
    except (KeyError, TypeError, ValueError):
        answer = None
    choice = answer if isinstance(answer, str) and answer in menu else None
    payload = dict(lock_sha256=digest(LOCK), model_digest=model_digest, request=body, response=response,
                   prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), selected=choice)
    with CHOICE.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(choice)


def clockwise(u):
    return np.asarray([u[1], -u[0]])


def residual_record(row, length):
    actual = vector(row, "actual")
    estimate = vector(row, "predicted")
    y, p = np.linalg.norm(actual), np.linalg.norm(estimate)
    if min(y, p) < 0.01 or length is None:
        return None
    u = estimate / p
    phasor = np.array([actual @ u, actual @ clockwise(u)]) / y
    return dict(uid=row["interval"], well=row["well"], layer=row["layer"], length=length, phasor=phasor.tolist(),
                residual_deg=float(np.rad2deg(np.arctan2(phasor[1], phasor[0]))))


def rotation(training, graph, layer, length):
    if not training or length is None:
        return np.array([1., 0.]), None
    counts = Counter(row["well"] for row in training)
    weights = []
    for row in training:
        match = 1.0
        if graph == "same_formation" and row["layer"] != layer:
            match = 0.25
        if graph == "similar_footage":
            match = min(row["length"], length) / max(row["length"], length)
        weights.append(match / counts[row["well"]])
    mean = np.average([row["phasor"] for row in training], axis=0, weights=weights)
    norm = float(np.linalg.norm(mean))
    phasor = mean / norm if norm > 1e-12 else np.array([1., 0.])
    return phasor, dict(resultant=norm, residual_count=len(training), well_count=len(counts),
                        weighted_match_count=sum(r["layer"] == layer for r in training),
                        rotation_deg=float(np.rad2deg(np.arctan2(phasor[1], phasor[0]))))


def audit_choices(metrics, graphs, chosen, rule):
    keys = ("joint_count", "vector_RMSE_m", "bearing_count")
    expectation = {key: float(np.mean([metrics[name][key] for name in graphs])) for key in keys}
    rankings = {name: (-metrics[name]["joint_count"], metrics[name]["vector_RMSE_m"]) for name in graphs}
    return dict(selected=chosen, engineering_rule=rule, uniform_one=expectation,
                rank=1 + sum(rank < rankings[chosen] for rank in rankings.values()) if chosen else None,
                ties=sum(rank == rankings[chosen] for rank in rankings.values()) if chosen else None)


def replay(case, lengths, previous, lock, choice):
    graphs = lock["menus"]
    chosen = choice["selected"]
    rule = lock["choice_audit"]["engineering_rule"]
    references = by_interval(case["rows"])
    alt_amplitudes = {r["interval"]: np.linalg.norm(vector(r, "predicted")) for r in previous["rows"]
                      if r["model"] == "cretaceous_structure"}
    assert set(lengths) == set(references) == set(alt_amplitudes)
    rows = [r.copy() for r in case["rows"] if r["model"] in CONTROLS]
    audit = {}
    for name, fold in case["folds"].items():
        candidates = [residual_record(r, fold["train_length_hats_m"][r["interval"]])
                      for r in fold["calibration_rows"] if r["model"] == "district_gao"]
        training = [r for r in candidates if r is not None]
        assert not set(fold["train"]) & set(fold["test"])
        assert all(row["uid"].split(":", 1)[0] in fold["train"] for row in training)
        fold_audit = dict(train=fold["train"], test=fold["test"], calibration=training, targets={})
        audit[name] = fold_audit
        for uid, target in fold["targets"].items():
            models = references[uid]
            ref = models["district_gao"]
            amplitude, u = projection(models)
            rows.append(record("unmodulated_projection", ref, amplitude * u))
            target_audit = dict(length_hat_m=target["length_hat_m"], amplitude_m=amplitude, rotations={})
            fold_audit["targets"][uid] = target_audit
            for graph in graphs:
                phasor, info = rotation(training, graph, ref["layer"], target["length_hat_m"])
                direction = phasor[0] * u + phasor[1] * clockwise(u)
                _, oracle = attainable(ref, amplitude, direction, 0., lengths[uid])
                target_audit["rotations"][graph] = info
                rows.append(record(graph, ref, amplitude * direction))
                rows.append(dict(oracle, model=graph + "_free_amplitude"))
                if graph == chosen:
                    rows.append(record("blind_rotation_and_frozen_structure_amplitude", ref, alt_amplitudes[uid] * direction))
    metrics = scores(rows, lengths)
    return dict(rows=rows, metrics=metrics, fits=audit, choice=audit_choices(metrics, graphs, chosen, rule),
                paired_comparisons=paired_comparisons(rows, chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true", help="Make the single blind choice and exit.")
    args = parser.parse_args()
    lock = read(LOCK)
    if args.select:
        select(lock)
        return
    choice, baseline, previous = map(read, (CHOICE, BASE, LOCKED_AMPLITUDE))
    assert choice["lock_sha256"] == digest(LOCK)
    assert len(baseline["closed"]["lengths_m"]) == lock["target"]["closed_intervals"]
    assert len(baseline["natural"]["lengths_m"]) == lock["target"]["natural_intervals"]
    result = dict(source_sha256={p.name: digest(p) for p in (LOCK, CHOICE, BASE, LOCKED_AMPLITUDE)}, closed={}, natural={})
    result["closed"] = {stage: replay(baseline["closed"][stage], baseline["closed"]["lengths_m"],
                                      previous["closed"][stage], lock, choice) for stage in STAGES}
    natural = baseline["natural"]
    result["natural"] = {mode: {stage: replay(natural[mode][stage], natural["lengths_m"], previous["natural"][mode][stage],
                                            lock, choice) for stage in STAGES} for mode in MODES}
    with REPLAY.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
    for label, group in (("closed", result["closed"]), *result["natural"].items()):
        for stage, case in group.items():
            print(label, stage, {name: (metric["joint_count"], round(metric["vector_RMSE_m"], 3), metric["bearing_count"])
                                 for name, metric in case["metrics"].items()})


if __name__ == "__main__":
    main()
